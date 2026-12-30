"""Exact offline Fluid LP Oracle via SciPy HiGHS for budget + RoAS constrained SPA."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix


def solve_offline_fluid_lp(
    v_true: np.ndarray,
    comp_bid: np.ndarray,
    budget: float,
    roas_target: float = 1.25,
    reserve_price: float = 0.05,
) -> dict:
    """Exact offline fractional upper bound in SPA:
      max_{x in [0,1]^T}  sum_t v_t x_t
      s.t.  sum_t p_t x_t <= B
            sum_t (gamma * p_t - v_t) x_t <= 0
    where p_t = max(reserve_price, comp_bid_t).
    """
    vt = np.asarray(v_true, dtype=np.float64)
    pt = np.maximum(reserve_price, np.asarray(comp_bid, dtype=np.float64))
    n = vt.size

    # Compact 2-row dense/sparse LP solved cleanly by HiGHS dual simplex in milliseconds
    a_ub = csc_matrix(np.vstack([pt, roas_target * pt - vt]))
    b_ub = np.array([float(budget), 0.0], dtype=np.float64)
    res = linprog(c=-vt, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS Fluid LP failed: {res.message}")

    x = res.x
    tot_val = float(np.dot(vt, x))
    tot_spend = float(np.dot(pt, x))
    duals = -res.ineqlin.marginals  # nonnegative shadow prices (mu*, lam*)
    return {
        "total_val": tot_val,
        "total_spend": tot_spend,
        "roas": tot_val / max(1e-12, tot_spend),
        "win_rate": float(np.mean(x)),
        "mu_star": float(max(0.0, duals[0])),
        "lam_star": float(max(0.0, duals[1])),
    }
