#include "core.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr double kMinDenom = 0.08;
constexpr double kMaxMu = 25.0;
constexpr double kMaxLam = 25.0;

// Online empirical CDF tracker of competition-to-value ratio R = d / v_hat for
// optimal First-Price Auction bid shading: maximizes (eff_mult - alpha) * F_R(alpha).
struct OnlineRatioCDF {
    static constexpr int kBins = 64;
    double max_r = 3.2;
    double counts[kBins];
    double total = 0.0;

    explicit OnlineRatioCDF(double max_ratio = 3.2) : max_r(max_ratio) {
        for (int i = 0; i < kBins; ++i) counts[i] = 0.25;
        total = 0.25 * kBins;
    }

    void update(double d, double v_hat) {
        if (d < 0.0 || v_hat <= 1e-6) return;
        const double r = d / v_hat;
        int b = static_cast<int>((r / max_r) * kBins);
        if (b >= kBins) b = kBins - 1;
        if (b < 0) b = 0;
        counts[b] += 1.0;
        total += 1.0;
    }

    double shade_bid(double eff_mult, double v_hat, double reserve) const {
        const double eff_val = eff_mult * v_hat;
        if (eff_val <= reserve || v_hat <= 1e-9) return 0.0;
        const double bw = max_r / static_cast<double>(kBins);
        const double r_min = reserve / v_hat;
        double best_a = r_min;
        double best_u = -1.0;
        double cum = 0.0;
        for (int i = 0; i < kBins; ++i) {
            cum += counts[i];
            const double a = (static_cast<double>(i) + 1.0) * bw;
            if (a < r_min) continue;
            if (a > eff_mult) break;
            const double u = (eff_mult - a) * (cum / total);
            if (u > best_u) {
                best_u = u;
                best_a = a;
            }
        }
        if (best_u <= 0.0) return std::min(eff_val, std::max(reserve, 0.55 * eff_val));
        return std::min(eff_val, std::max(reserve, best_a * v_hat));
    }
};

} // namespace

RTB_API int32_t rtb_run_single_agent(
    int32_t n_imp,
    const double* v_true,
    const double* v_hat,
    const double* comp_bid,
    double budget,
    double roas_target,
    double reserve_price,
    int32_t auction_type,
    int32_t algo_mode,
    double init_mu,
    double eta_mu,
    double eta_lam,
    double kp,
    double ki,
    double kd,
    double* out_total_val,
    double* out_total_spend,
    double* out_win_rate,
    double* out_roas_achieved,
    double* out_exhaust_frac,
    double* out_final_mu,
    double* out_final_lam,
    double* out_spend_trace,
    double* out_mu_trace,
    int32_t trace_stride
) {
    if (n_imp <= 0 || !v_true || !v_hat || !comp_bid || budget <= 0.0) return -1;

    const double target_rho = budget / static_cast<double>(n_imp);
    double mu = std::max(kMinDenom, init_mu);
    double lam = (algo_mode == 4 || algo_mode == 5) ? 0.5 : 0.0;

    // PID state
    double pid_int = 0.0;
    double pid_prev_err = 0.0;

    OnlineRatioCDF cdf(3.2);

    double rem_budget = budget;
    double tot_val = 0.0;
    double tot_spend = 0.0;
    int32_t wins = 0;
    int32_t exhaust_t = n_imp;
    int32_t trace_idx = 0;

    for (int32_t t = 0; t < n_imp; ++t) {
        const double vh = v_hat[t];
        const double vt = v_true[t];
        const double d = comp_bid[t];
        double bid = 0.0;

        if (rem_budget > 1e-9) {
            if (algo_mode == 0) {
                bid = vh;
            } else if (algo_mode == 1 || algo_mode == 2 || algo_mode == 3) {
                bid = vh / std::max(kMinDenom, mu);
            } else if (algo_mode == 4) {
                // Dual-Constraint (Budget + RoAS): bid = (1 + lam) / (mu + gamma * lam) * vh
                const double mult = (1.0 + lam) / std::max(kMinDenom, mu + roas_target * lam);
                bid = mult * vh;
            } else if (algo_mode == 5) {
                // FPA Ratio-CDF Bid-Shaded Dual-Constraint OMD
                const double eff_mult = (1.0 + lam) / std::max(kMinDenom, mu + roas_target * lam);
                bid = (auction_type == 1) ? cdf.shade_bid(eff_mult, vh, reserve_price) : (eff_mult * vh);
            }
            if (bid > rem_budget) bid = rem_budget;
        }

        const double win_thresh = std::max(reserve_price, d);
        double spend_t = 0.0;
        double val_t = 0.0;
        bool won = (rem_budget > 1e-9) && (bid >= win_thresh) && (bid > 0.0);
        if (won) {
            spend_t = (auction_type == 0) ? win_thresh : bid;
            if (spend_t > rem_budget) {
                won = false;
                spend_t = 0.0;
            } else {
                rem_budget -= spend_t;
                tot_spend += spend_t;
                tot_val += vt;
                val_t = vt;
                ++wins;
                if (rem_budget <= 1e-6 && exhaust_t == n_imp) {
                    exhaust_t = t + 1;
                }
            }
        }

        cdf.update(d, vh);

        // Online dual / controller update
        if (algo_mode == 2) {
            // PID tracking cumulative spend vs linear budget pacing target
            const double target_cum = target_rho * static_cast<double>(t + 1);
            const double err = (tot_spend - target_cum) / budget;
            pid_int = std::clamp(pid_int + err, -2.0, 2.0);
            const double deriv = err - pid_prev_err;
            pid_prev_err = err;
            mu = std::clamp(init_mu + kp * err + ki * pid_int + kd * deriv, kMinDenom, kMaxMu);
        } else if (algo_mode == 3) {
            // Primal-Dual OMD (Budget-only): exponential/additive mirror update on mu
            mu = std::clamp(mu + eta_mu * (spend_t - target_rho), kMinDenom, kMaxMu);
        } else if (algo_mode == 4 || algo_mode == 5) {
            // Simultaneous Budget + RoAS primal-dual update (using predicted value vh for online observability!)
            mu = std::clamp(mu + eta_mu * (spend_t - target_rho), 0.0, kMaxMu);
            const double roas_viol = won ? (roas_target * spend_t - vh) : 0.0;
            lam = std::clamp(lam + eta_lam * roas_viol, 0.0, kMaxLam);
        }

        if (trace_stride > 0 && out_spend_trace && out_mu_trace && ((t + 1) % trace_stride == 0)) {
            out_spend_trace[trace_idx] = tot_spend / budget;
            out_mu_trace[trace_idx] = mu;
            ++trace_idx;
        }
    }

    *out_total_val = tot_val;
    *out_total_spend = tot_spend;
    *out_win_rate = static_cast<double>(wins) / static_cast<double>(n_imp);
    *out_roas_achieved = (tot_spend > 1e-12) ? (tot_val / tot_spend) : 0.0;
    *out_exhaust_frac = static_cast<double>(exhaust_t) / static_cast<double>(n_imp);
    *out_final_mu = mu;
    *out_final_lam = lam;
    return 0;
}

RTB_API int32_t rtb_run_multiagent_exchange(
    int32_t n_imp,
    int32_t n_agents,
    const double* v_mat,
    const double* vhat_mat,
    const double* budgets,
    const double* roas_targets,
    const int32_t* algo_modes,
    double reserve_price,
    int32_t auction_type,
    double eta_mu,
    double eta_lam,
    double* out_agent_val,
    double* out_agent_spend,
    double* out_agent_wins,
    double* out_agent_final_mu,
    double* out_exchange_rev,
    double* out_liquid_welfare
) {
    if (n_imp <= 0 || n_agents <= 0 || !v_mat || !vhat_mat || !budgets || !roas_targets || !algo_modes) return -1;

    std::vector<double> rem(n_agents);
    std::vector<double> rho(n_agents);
    std::vector<double> mu(n_agents, 1.0);
    std::vector<double> lam(n_agents, 0.4);
    std::vector<double> val_acc(n_agents, 0.0);
    std::vector<double> spend_acc(n_agents, 0.0);
    std::vector<double> wins_acc(n_agents, 0.0);
    std::vector<OnlineRatioCDF> cdfs(n_agents, OnlineRatioCDF(3.2));
    std::vector<double> bids(n_agents, 0.0);

    for (int32_t i = 0; i < n_agents; ++i) {
        rem[i] = budgets[i];
        rho[i] = budgets[i] / static_cast<double>(n_imp);
        if (algo_modes[i] < 4) lam[i] = 0.0;
    }

    double rev = 0.0;
    for (int32_t t = 0; t < n_imp; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_agents);
        int32_t best_i = -1;
        double top1 = -1.0;
        double top2 = reserve_price;

        for (int32_t i = 0; i < n_agents; ++i) {
            double b = 0.0;
            if (rem[i] > 1e-9) {
                const double vh = vhat_mat[row + i];
                const int32_t mode = algo_modes[i];
                if (mode == 0) {
                    b = vh;
                } else if (mode <= 3) {
                    b = vh / std::max(kMinDenom, mu[i]);
                } else if (mode == 4) {
                    b = ((1.0 + lam[i]) / std::max(kMinDenom, mu[i] + roas_targets[i] * lam[i])) * vh;
                } else {
                    const double em = (1.0 + lam[i]) / std::max(kMinDenom, mu[i] + roas_targets[i] * lam[i]);
                    b = (auction_type == 1) ? cdfs[i].shade_bid(em, vh, reserve_price) : (em * vh);
                }
                if (b > rem[i]) b = rem[i];
            }
            bids[i] = b;
            if (b > top1) {
                top2 = std::max(reserve_price, top1);
                top1 = b;
                best_i = i;
            } else if (b > top2) {
                top2 = b;
            }
        }

        const bool sold = (best_i >= 0) && (top1 >= reserve_price) && (top1 > 0.0);
        const double price = sold ? ((auction_type == 0) ? top2 : top1) : 0.0;
        if (sold) {
            rem[best_i] -= price;
            spend_acc[best_i] += price;
            val_acc[best_i] += v_mat[row + best_i];
            wins_acc[best_i] += 1.0;
            rev += price;
        }

        for (int32_t i = 0; i < n_agents; ++i) {
            const double comp_i = (i == best_i) ? top2 : top1;
            if (comp_i > 0.0) cdfs[i].update(comp_i, vhat_mat[row + i]);
            const double sp_i = (sold && i == best_i) ? price : 0.0;
            const int32_t mode = algo_modes[i];
            if (mode == 3) {
                mu[i] = std::clamp(mu[i] + eta_mu * (sp_i - rho[i]), kMinDenom, kMaxMu);
            } else if (mode >= 4) {
                mu[i] = std::clamp(mu[i] + eta_mu * (sp_i - rho[i]), 0.0, kMaxMu);
                const double rv = (sold && i == best_i) ? (roas_targets[i] * sp_i - vhat_mat[row + i]) : 0.0;
                lam[i] = std::clamp(lam[i] + eta_lam * rv, 0.0, kMaxLam);
            }
        }
    }

    double lw = 0.0;
    for (int32_t i = 0; i < n_agents; ++i) {
        out_agent_val[i] = val_acc[i];
        out_agent_spend[i] = spend_acc[i];
        out_agent_wins[i] = wins_acc[i];
        out_agent_final_mu[i] = mu[i];
        // Liquid welfare for budget & RoAS constrained bidder: min(B_i, V_i / gamma_i)
        lw += std::min(budgets[i], val_acc[i] / std::max(1e-6, roas_targets[i]));
    }
    *out_exchange_rev = rev;
    *out_liquid_welfare = lw;
    return 0;
}

RTB_API int32_t rtb_tatonnement_equilibrium(
    int32_t n_imp,
    int32_t n_agents,
    const double* v_mat,
    const double* budgets,
    const double* roas_targets,
    double reserve_price,
    int32_t auction_type,
    double shade_factor,
    int32_t max_iters,
    double step_size,
    double* out_mu,
    double* out_agent_val,
    double* out_agent_spend,
    double* out_exchange_rev,
    double* out_liquid_welfare,
    double* out_max_excess_spend
) {
    if (n_imp <= 0 || n_agents <= 0 || !v_mat || !budgets || !roas_targets) return -1;

    std::vector<double> mu(n_agents, 1.0);
    std::vector<double> val(n_agents, 0.0);
    std::vector<double> spend(n_agents, 0.0);
    double rev = 0.0;
    double max_ex = 0.0;

    for (int32_t it = 0; it < max_iters; ++it) {
        std::fill(val.begin(), val.end(), 0.0);
        std::fill(spend.begin(), spend.end(), 0.0);
        rev = 0.0;

        for (int32_t t = 0; t < n_imp; ++t) {
            const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_agents);
            int32_t best_i = -1;
            double top1 = -1.0;
            double top2 = reserve_price;
            for (int32_t i = 0; i < n_agents; ++i) {
                // Static pacing multiplier alpha_i = 1 / mu_i, optional uniform shading in FPA
                double b = (v_mat[row + i] / std::max(kMinDenom, mu[i]));
                if (auction_type == 1) b *= shade_factor;
                if (b > top1) {
                    top2 = std::max(reserve_price, top1);
                    top1 = b;
                    best_i = i;
                } else if (b > top2) {
                    top2 = b;
                }
            }
            if (best_i >= 0 && top1 >= reserve_price && top1 > 0.0) {
                const double p = (auction_type == 0) ? top2 : top1;
                val[best_i] += v_mat[row + best_i];
                spend[best_i] += p;
                rev += p;
            }
        }

        max_ex = 0.0;
        const double lr = step_size / std::sqrt(1.0 + 0.05 * static_cast<double>(it));
        for (int32_t i = 0; i < n_agents; ++i) {
            const double ex = (spend[i] - budgets[i]) / budgets[i];
            if (std::fabs(ex) > max_ex) max_ex = std::fabs(ex);
            // Enforce RoAS lower bound: in SPA bid <= v / gamma if mu < gamma, else mu adapts to budget
            const double mu_min = (auction_type == 0) ? std::max(kMinDenom, 0.5 * roas_targets[i]) : kMinDenom;
            mu[i] = std::clamp(mu[i] * std::exp(lr * ex), mu_min, kMaxMu);
        }
        if (max_ex < 5e-3) break;
    }

    double lw = 0.0;
    for (int32_t i = 0; i < n_agents; ++i) {
        out_mu[i] = mu[i];
        out_agent_val[i] = val[i];
        out_agent_spend[i] = spend[i];
        lw += std::min(budgets[i], val[i] / std::max(1e-6, roas_targets[i]));
    }
    *out_exchange_rev = rev;
    *out_liquid_welfare = lw;
    *out_max_excess_spend = max_ex;
    return 0;
}
