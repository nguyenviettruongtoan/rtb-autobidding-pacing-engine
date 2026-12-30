"""Exact C++17 vs pure-Python parity tests across all RTB kernels."""

import numpy as np
import pytest

from rtb import backend
from rtb.market import generate_multiagent_values, generate_single_agent_stream


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
@pytest.mark.parametrize("auction_type", [backend.AUCTION_SPA, backend.AUCTION_FPA])
@pytest.mark.parametrize("mode", [0, 2, 3, 4, 5])
def test_single_agent_exact_parity(auction_type, mode):
    v, d = generate_single_agent_stream(2000, seed=7)
    budget = 0.25 * float(np.sum(d))
    rc = backend.run_single_agent(v, v, d, budget, auction_type=auction_type, algo_mode=mode, force_ref=False)
    rp = backend.run_single_agent(v, v, d, budget, auction_type=auction_type, algo_mode=mode, force_ref=True)
    assert rc["total_val"] == pytest.approx(rp["total_val"], rel=1e-10, abs=1e-10)
    assert rc["total_spend"] == pytest.approx(rp["total_spend"], rel=1e-10, abs=1e-10)
    assert rc["final_mu"] == pytest.approx(rp["final_mu"], rel=1e-10, abs=1e-10)


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_multiagent_and_tatonnement_parity():
    v_mat, budgets, roas = generate_multiagent_values(1500, n_agents=4, seed=11)
    modes = np.array([3, 4, 4, 5], dtype=np.int32)
    mc = backend.run_multiagent_exchange(v_mat, v_mat, budgets, roas, modes, auction_type=backend.AUCTION_FPA, force_ref=False)
    mp = backend.run_multiagent_exchange(v_mat, v_mat, budgets, roas, modes, auction_type=backend.AUCTION_FPA, force_ref=True)
    assert mc["exchange_rev"] == pytest.approx(mp["exchange_rev"], rel=1e-10)
    assert np.allclose(mc["agent_val"], mp["agent_val"], rtol=1e-10, atol=1e-10)

    ec = backend.tatonnement_equilibrium(v_mat, budgets, roas, auction_type=backend.AUCTION_SPA, max_iters=40, force_ref=False)
    ep = backend.tatonnement_equilibrium(v_mat, budgets, roas, auction_type=backend.AUCTION_SPA, max_iters=40, force_ref=True)
    assert ec["liquid_welfare"] == pytest.approx(ep["liquid_welfare"], rel=1e-8)
    assert np.allclose(ec["mu"], ep["mu"], rtol=1e-8, atol=1e-8)
