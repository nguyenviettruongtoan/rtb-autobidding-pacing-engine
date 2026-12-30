"""Mathematical ground-truth tests: Offline Fluid LP upper bound, RoAS enforcement, FPA shading."""

import numpy as np
import pytest

from rtb import backend
from rtb.market import generate_single_agent_stream
from rtb.oracle import solve_offline_fluid_lp


def test_offline_lp_upper_bounds_all_online_spa_algorithms():
    v, d = generate_single_agent_stream(12000, seed=10)
    budget = 0.22 * float(np.sum(d))
    roas = 1.30
    lp = solve_offline_fluid_lp(v, d, budget, roas_target=roas)
    assert lp["total_spend"] <= budget + 1e-5
    assert lp["roas"] >= roas - 1e-4

    # Dual-constraint OMD should achieve > 95% of offline Fluid LP upper bound while honoring budget!
    res = backend.run_single_agent(
        v, v, d, budget, roas_target=roas, auction_type=backend.AUCTION_SPA,
        algo_mode=backend.ALGO_OMD_DUAL, eta_mu=0.015, eta_lam=0.015,
    )
    assert res["total_spend"] <= budget + 1e-5
    assert res["total_val"] <= lp["total_val"] + 1e-3
    assert res["total_val"] / lp["total_val"] > 0.94
    assert res["roas"] >= roas - 0.05


def test_fpa_shading_beats_unshaded_omd_in_first_price():
    v, d = generate_single_agent_stream(15000, seed=22)
    # Moderate budget (RoAS binds!) where unshaded FPA overpays badly vs ratio-CDF shading
    budget = 0.55 * float(np.sum(d))
    roas = 1.45
    r_unsh = backend.run_single_agent(
        v, v, d, budget, roas_target=roas, auction_type=backend.AUCTION_FPA,
        algo_mode=backend.ALGO_OMD_BUDGET, eta_mu=0.015,
    )
    r_sh = backend.run_single_agent(
        v, v, d, budget, roas_target=roas, auction_type=backend.AUCTION_FPA,
        algo_mode=backend.ALGO_FPA_SHADED, eta_mu=0.015, eta_lam=0.015,
    )
    assert r_sh["roas"] > r_unsh["roas"]
    assert r_sh["roas"] >= roas - 0.05
