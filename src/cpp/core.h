#pragma once

#include <cstdint>

#if defined(_WIN32)
  #define RTB_API extern "C" __declspec(dllexport)
#else
  #define RTB_API extern "C" __attribute__((visibility("default")))
#endif

// Single-agent sequential RTB auto-bidding & pacing simulator over T impressions.
// auction_type: 0 = Second-Price (SPA), 1 = First-Price (FPA).
// algo_mode:
//   0 = Truthful / Unpaced (bid = v_hat until budget exhausted)
//   1 = Static Multiplier (bid = v_hat / max(eps, init_mu))
//   2 = PID Spend Controller (proportional-integral-derivative pacing)
//   3 = Primal-Dual OMD (Budget-only, Balseiro-Lu-Mirrokni)
//   4 = Dual-Constraint OMD (Budget + RoAS simultaneous primal-dual)
//   5 = FPA Bid-Shaded Dual-Constraint OMD (empirical competing-bid CDF shading)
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
);

// Multi-agent RTB exchange simulation with M competing auto-bidders over T impressions.
// v_mat: row-major (n_imp x n_agents) true values
// vhat_mat: row-major (n_imp x n_agents) predicted values
// algo_modes: length n_agents (same mode codes as above)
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
);

// Compute static pacing equilibrium (Conitzer et al. 2022) via damped tatonnement
// on a fixed impression matrix V (n_imp x n_agents) under SPA or FPA.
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
);
