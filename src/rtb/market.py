"""RTB ad-impression stream generators: stationary, diurnal flash-sale surge, contextual CTR/CVR."""

from __future__ import annotations

import numpy as np


def generate_single_agent_stream(
    n_imp: int,
    seed: int = 42,
    nonstationary: bool = False,
    surge_mult: float = 2.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated (v_true, comp_bid) lognormal ad impressions.
    If nonstationary=True, introduces diurnal traffic value/competition wave + sudden flash-sale surge.
    """
    rng = np.random.default_rng(seed)
    t_frac = np.linspace(0.0, 1.0, n_imp)

    # Correlated market quality latent factor z + idiosyncratic advertiser affinity
    z = rng.standard_normal(n_imp)
    eps_v = rng.standard_normal(n_imp)
    eps_d = rng.standard_normal(n_imp)

    v_true = np.exp(-0.15 + 0.55 * z + 0.45 * eps_v)
    comp_bid = np.exp(-0.45 + 0.50 * z + 0.42 * eps_d)

    if nonstationary:
        # Diurnal cosine wave + sharp flash-sale spike in middle of day [0.45, 0.65]
        wave = 1.0 + 0.35 * np.sin(2.0 * np.pi * t_frac - 0.5)
        surge = np.where((t_frac >= 0.45) & (t_frac <= 0.65), surge_mult, 1.0)
        v_true = v_true * wave * (0.65 + 0.35 * surge)
        comp_bid = comp_bid * wave * surge

    return np.ascontiguousarray(v_true, dtype=np.float64), np.ascontiguousarray(comp_bid, dtype=np.float64)


def generate_multiagent_values(
    n_imp: int,
    n_agents: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (v_mat, budgets, roas_targets) for M heterogeneous advertisers."""
    rng = np.random.default_rng(seed)
    z_imp = rng.standard_normal((n_imp, 1))
    # Heterogeneous advertiser value scales & budgets
    scales = np.linspace(0.80, 1.35, n_agents)
    v_mat = np.exp(-0.20 + 0.48 * z_imp + 0.52 * rng.standard_normal((n_imp, n_agents))) * scales[None, :]
    # Realistic constrained budgets (~25-35% of unconstrained share)
    budgets = np.linspace(0.10, 0.19, n_agents) * n_imp
    roas_targets = np.linspace(1.10, 1.45, n_agents)
    return (
        np.ascontiguousarray(v_mat, dtype=np.float64),
        np.ascontiguousarray(budgets, dtype=np.float64),
        np.ascontiguousarray(roas_targets, dtype=np.float64),
    )


def generate_contextual_ctr_dataset(
    n_samples: int,
    n_features: int = 10,
    conv_value: float = 20.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate contextual user x ad features X, true CTR p_true, binary clicks y, and competing bids d."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    w_lin = np.array([0.65, -0.55, 0.45, 0.35, -0.30, 0.25, -0.20, 0.15, 0.10, -0.10])[:n_features]
    # Nonlinear interaction (high-intent mobile x evening)
    logit = -2.45 + X @ w_lin + 0.45 * (X[:, 0] * X[:, 1]) - 0.30 * (X[:, 2] ** 2)
    p_true = 1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 6.0)))
    y_click = (rng.random(n_samples) < p_true).astype(np.float64)
    v_true = conv_value * p_true
    # Competing market bid correlated with true quality (realistic ad exchange!)
    comp_bid = np.maximum(0.05, 0.72 * v_true * np.exp(0.38 * rng.standard_normal(n_samples)))
    return X, p_true, y_click, comp_bid
