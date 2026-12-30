"""Pure-Python exact mirror of the C++17 RTB engine for parity tests & speedup benchmarks."""

from __future__ import annotations

import math

import numpy as np

K_MIN_DENOM = 0.08
K_MAX_MU = 25.0
K_MAX_LAM = 25.0


class _OnlineRatioCDF:
    def __init__(self, max_ratio: float = 3.2, bins: int = 64):
        self.max_r = max_ratio
        self.bins = bins
        self.counts = [0.25] * bins
        self.total = 0.25 * bins

    def update(self, d: float, v_hat: float) -> None:
        if d < 0.0 or v_hat <= 1e-6:
            return
        r = d / v_hat
        b = min(self.bins - 1, max(0, int((r / self.max_r) * self.bins)))
        self.counts[b] += 1.0
        self.total += 1.0

    def shade_bid(self, eff_mult: float, v_hat: float, reserve: float) -> float:
        eff_val = eff_mult * v_hat
        if eff_val <= reserve or v_hat <= 1e-9:
            return 0.0
        bw = self.max_r / self.bins
        r_min = reserve / v_hat
        best_a = r_min
        best_u = -1.0
        cum = 0.0
        for i in range(self.bins):
            cum += self.counts[i]
            a = (i + 1) * bw
            if a < r_min:
                continue
            if a > eff_mult:
                break
            u = (eff_mult - a) * (cum / self.total)
            if u > best_u:
                best_u = u
                best_a = a
        if best_u <= 0.0:
            return min(eff_val, max(reserve, 0.55 * eff_val))
        return min(eff_val, max(reserve, best_a * v_hat))


def run_single_agent(
    v_true: np.ndarray,
    v_hat: np.ndarray,
    comp_bid: np.ndarray,
    budget: float,
    roas_target: float,
    reserve_price: float,
    auction_type: int,
    algo_mode: int,
    init_mu: float,
    eta_mu: float,
    eta_lam: float,
    kp: float,
    ki: float,
    kd: float,
    trace_stride: int,
) -> dict:
    n_imp = v_true.size
    rho = budget / n_imp
    mu = max(K_MIN_DENOM, init_mu)
    lam = 0.5 if algo_mode in (4, 5) else 0.0
    pid_int = 0.0
    pid_prev = 0.0
    cdf = _OnlineRatioCDF(3.2)

    rem = budget
    tot_val = tot_spend = 0.0
    wins = 0
    exhaust_t = n_imp
    s_tr, m_tr = [], []

    for t in range(n_imp):
        vh = float(v_hat[t])
        vt = float(v_true[t])
        d = float(comp_bid[t])
        bid = 0.0
        if rem > 1e-9:
            if algo_mode == 0:
                bid = vh
            elif algo_mode in (1, 2, 3):
                bid = vh / max(K_MIN_DENOM, mu)
            elif algo_mode == 4:
                bid = ((1.0 + lam) / max(K_MIN_DENOM, mu + roas_target * lam)) * vh
            else:
                em = (1.0 + lam) / max(K_MIN_DENOM, mu + roas_target * lam)
                bid = cdf.shade_bid(em, vh, reserve_price) if auction_type == 1 else (em * vh)
            if bid > rem:
                bid = rem
        wt = max(reserve_price, d)
        spend_t = 0.0
        won = (rem > 1e-9) and (bid >= wt) and (bid > 0.0)
        if won:
            spend_t = wt if auction_type == 0 else bid
            if spend_t > rem:
                won = False
                spend_t = 0.0
            else:
                rem -= spend_t
                tot_spend += spend_t
                tot_val += vt
                wins += 1
                if rem <= 1e-6 and exhaust_t == n_imp:
                    exhaust_t = t + 1
        cdf.update(d, vh)
        if algo_mode == 2:
            err = (tot_spend - rho * (t + 1)) / budget
            pid_int = min(2.0, max(-2.0, pid_int + err))
            deriv = err - pid_prev
            pid_prev = err
            mu = min(K_MAX_MU, max(K_MIN_DENOM, init_mu + kp * err + ki * pid_int + kd * deriv))
        elif algo_mode == 3:
            mu = min(K_MAX_MU, max(K_MIN_DENOM, mu + eta_mu * (spend_t - rho)))
        elif algo_mode in (4, 5):
            mu = min(K_MAX_MU, max(0.0, mu + eta_mu * (spend_t - rho)))
            rv = (roas_target * spend_t - vh) if won else 0.0
            lam = min(K_MAX_LAM, max(0.0, lam + eta_lam * rv))
        if trace_stride > 0 and ((t + 1) % trace_stride == 0):
            s_tr.append(tot_spend / budget)
            m_tr.append(mu)

    roas = (tot_val / tot_spend) if tot_spend > 1e-12 else 0.0
    return {
        "total_val": tot_val,
        "total_spend": tot_spend,
        "win_rate": wins / n_imp,
        "roas": roas,
        "exhaust_frac": exhaust_t / n_imp,
        "final_mu": mu,
        "final_lam": lam,
        "budget_util": tot_spend / budget,
        "roas_ok": roas >= roas_target - 1e-3,
        "spend_trace": np.asarray(s_tr, dtype=np.float64),
        "mu_trace": np.asarray(m_tr, dtype=np.float64),
    }


def run_multiagent_exchange(
    v_mat: np.ndarray,
    vhat_mat: np.ndarray,
    budgets: np.ndarray,
    roas_targets: np.ndarray,
    algo_modes: np.ndarray,
    reserve_price: float,
    auction_type: int,
    eta_mu: float,
    eta_lam: float,
) -> dict:
    n_imp, n_ag = v_mat.shape
    rem = budgets.astype(np.float64).copy()
    rho = budgets / n_imp
    mu = np.ones(n_ag, dtype=np.float64)
    lam = np.where(algo_modes >= 4, 0.4, 0.0)
    val_acc = np.zeros(n_ag, dtype=np.float64)
    sp_acc = np.zeros(n_ag, dtype=np.float64)
    w_acc = np.zeros(n_ag, dtype=np.float64)
    cdfs = [_OnlineRatioCDF(3.2) for _ in range(n_ag)]
    rev = 0.0
    for t in range(n_imp):
        best_i = -1
        top1 = -1.0
        top2 = reserve_price
        for i in range(n_ag):
            b = 0.0
            if rem[i] > 1e-9:
                vh = float(vhat_mat[t, i])
                m = int(algo_modes[i])
                if m == 0:
                    b = vh
                elif m <= 3:
                    b = vh / max(K_MIN_DENOM, mu[i])
                elif m == 4:
                    b = ((1.0 + lam[i]) / max(K_MIN_DENOM, mu[i] + roas_targets[i] * lam[i])) * vh
                else:
                    em = (1.0 + lam[i]) / max(K_MIN_DENOM, mu[i] + roas_targets[i] * lam[i])
                    b = cdfs[i].shade_bid(em, vh, reserve_price) if auction_type == 1 else (em * vh)
                b = min(b, rem[i])
            if b > top1:
                top2 = max(reserve_price, top1)
                top1 = b
                best_i = i
            elif b > top2:
                top2 = b
        sold = best_i >= 0 and top1 >= reserve_price and top1 > 0.0
        price = (top2 if auction_type == 0 else top1) if sold else 0.0
        if sold:
            rem[best_i] -= price
            sp_acc[best_i] += price
            val_acc[best_i] += float(v_mat[t, best_i])
            w_acc[best_i] += 1.0
            rev += price
        for i in range(n_ag):
            comp_i = top2 if i == best_i else top1
            if comp_i > 0.0:
                cdfs[i].update(comp_i, float(vhat_mat[t, i]))
            sp_i = price if (sold and i == best_i) else 0.0
            m = int(algo_modes[i])
            if m == 3:
                mu[i] = min(K_MAX_MU, max(K_MIN_DENOM, mu[i] + eta_mu * (sp_i - rho[i])))
            elif m >= 4:
                mu[i] = min(K_MAX_MU, max(0.0, mu[i] + eta_mu * (sp_i - rho[i])))
                rv = (roas_targets[i] * sp_i - float(vhat_mat[t, i])) if (sold and i == best_i) else 0.0
                lam[i] = min(K_MAX_LAM, max(0.0, lam[i] + eta_lam * rv))
    lw = float(np.sum(np.minimum(budgets, val_acc / np.maximum(1e-6, roas_targets))))
    return {
        "agent_val": val_acc,
        "agent_spend": sp_acc,
        "agent_wins": w_acc,
        "agent_final_mu": mu,
        "exchange_rev": rev,
        "liquid_welfare": lw,
    }


def tatonnement_equilibrium(
    v_mat: np.ndarray,
    budgets: np.ndarray,
    roas_targets: np.ndarray,
    reserve_price: float,
    auction_type: int,
    shade_factor: float,
    max_iters: int,
    step_size: float,
) -> dict:
    n_imp, n_ag = v_mat.shape
    mu = np.ones(n_ag, dtype=np.float64)
    val = np.zeros(n_ag, dtype=np.float64)
    spend = np.zeros(n_ag, dtype=np.float64)
    rev = 0.0
    max_ex = 0.0
    for it in range(max_iters):
        bids = v_mat / np.maximum(K_MIN_DENOM, mu)[None, :]
        if auction_type == 1:
            bids = bids * shade_factor
        order = np.argsort(-bids, axis=1)
        top1_i = order[:, 0]
        top1_b = bids[np.arange(n_imp), top1_i]
        top2_b = np.maximum(reserve_price, bids[np.arange(n_imp), order[:, 1]]) if n_ag > 1 else np.full(n_imp, reserve_price)
        sold = (top1_b >= reserve_price) & (top1_b > 0.0)
        prices = np.where(sold, top2_b if auction_type == 0 else top1_b, 0.0)
        val[:] = 0.0
        spend[:] = 0.0
        np.add.at(val, top1_i[sold], v_mat[np.arange(n_imp)[sold], top1_i[sold]])
        np.add.at(spend, top1_i[sold], prices[sold])
        rev = float(np.sum(prices))
        ex = (spend - budgets) / budgets
        max_ex = float(np.max(np.abs(ex)))
        lr = step_size / math.sqrt(1.0 + 0.05 * it)
        mu_min = np.maximum(K_MIN_DENOM, 0.5 * roas_targets) if auction_type == 0 else np.full(n_ag, K_MIN_DENOM)
        mu = np.clip(mu * np.exp(lr * ex), mu_min, K_MAX_MU)
        if max_ex < 5e-3:
            break
    lw = float(np.sum(np.minimum(budgets, val / np.maximum(1e-6, roas_targets))))
    return {
        "mu": mu, "agent_val": val, "agent_spend": spend,
        "exchange_rev": rev, "liquid_welfare": lw, "max_excess_spend": max_ex,
    }
