"""Tests for PyTorch CTR model, calibration, Winner's Curse & pacing equilibrium."""

import numpy as np
import pytest

from rtb import backend
from rtb.ctr_model import fit_torch_ctr_mlp, log_loss
from rtb.market import generate_contextual_ctr_dataset, generate_multiagent_values


def test_torch_ctr_mlp_beats_prior_logloss():
    pytest.importorskip("torch")
    X, p_true, y, _ = generate_contextual_ctr_dataset(3000, seed=19)
    res = fit_torch_ctr_mlp(X[:2000], y[:2000], epochs=50, seed=1)
    p_hat = res["predict"](X[2000:], calibrated=True)
    p_prior = np.full(1000, float(np.mean(y[:2000])))
    assert log_loss(p_hat, y[2000:]) < log_loss(p_prior, y[2000:])


def test_tatonnement_converges_to_low_excess_spend():
    v_mat, budgets, roas = generate_multiagent_values(3000, n_agents=5, seed=31)
    eq = backend.tatonnement_equilibrium(v_mat, budgets, roas, auction_type=backend.AUCTION_SPA, max_iters=100, step_size=0.30)
    assert eq["exchange_rev"] > 0.0
    assert eq["liquid_welfare"] > 0.0
    assert eq["max_excess_spend"] < 0.08
