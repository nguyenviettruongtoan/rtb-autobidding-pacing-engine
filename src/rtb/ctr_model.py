"""PyTorch Contextual CTR predictor, calibration & Winner's-Curse Empirical-Bayes shrinkage."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def fit_logistic_ctr(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    n, d = x_tr.shape

    def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = params[:d], params[d]
        z = np.clip(x_tr @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12))) + 1e-3 * float(np.dot(w, w))
        diff = (p - y_tr) / n
        return loss, np.append(x_tr.T @ diff + 2e-3 * w, float(np.sum(diff)))

    res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def predict_logistic_ctr(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -20.0, 20.0)))


def fit_torch_ctr_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    hidden: int = 48,
    weight_decay: float = 1e-2,
    epochs: int = 70,
    lr: float = 1.5e-2,
    early_stop: bool = True,
    seed: int = 0,
) -> dict:
    """Train a PyTorch contextual CTR MLP with optional overfit (unregularized) vs calibrated mode."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, d = x_tr.shape
    perm = rng.permutation(n)
    n_val = max(100, int(0.2 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    x_t = torch.tensor(x_tr[tr_idx], dtype=torch.float32)
    y_t = torch.tensor(y_tr[tr_idx], dtype=torch.float32)
    x_v = torch.tensor(x_tr[val_idx], dtype=torch.float32)
    y_v = torch.tensor(y_tr[val_idx], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(d, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Linear(hidden // 2, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()

    best_v = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = bce(model(x_t).squeeze(-1), y_t)
        loss.backward()
        opt.step()
        if early_stop:
            model.eval()
            with torch.no_grad():
                vl = float(bce(model(x_v).squeeze(-1), y_v).item())
                if vl < best_v:
                    best_v = vl
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(x_v).squeeze(-1).numpy().astype(np.float64)

    yv = y_tr[val_idx].astype(np.float64)
    # Platt / Temperature calibration
    def nll_platt(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        p = 1.0 / (1.0 + np.exp(-np.clip(a * val_logits + b, -20.0, 20.0)))
        return log_loss(p, yv)

    res_p = minimize(nll_platt, np.array([1.0, 0.0]), method="Nelder-Mead")
    a_cal, b_cal = float(np.clip(res_p.x[0], 0.2, 4.0)), float(np.clip(res_p.x[1], -2.0, 2.0))

    # Empirical prediction residual variance on validation set for Winner's Curse shrinkage!
    p_val_cal = 1.0 / (1.0 + np.exp(-np.clip(a_cal * val_logits + b_cal, -20.0, 20.0)))
    base_rate = float(np.mean(yv))
    # Estimate dispersion ratio (excess variance in logits causes winner's curse!)
    logit_sd = float(np.std(a_cal * val_logits + b_cal))

    def predict(x_new: np.ndarray, calibrated: bool = True, wc_shrink: float = 0.0) -> np.ndarray:
        xt = torch.tensor(x_new, dtype=torch.float32)
        with torch.no_grad():
            raw = model(xt).squeeze(-1).numpy().astype(np.float64)
        z = (a_cal * raw + b_cal) if calibrated else raw
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        if wc_shrink > 0.0:
            # Winner's-Curse Empirical-Bayes shrinkage toward prior mean + conservative downward variance penalty
            p = (1.0 - wc_shrink) * p + wc_shrink * base_rate
            p = p * (1.0 - 0.12 * wc_shrink * np.minimum(1.5, logit_sd))
        return np.clip(p, 1e-4, 0.99)

    return {"predict": predict, "base_rate": base_rate, "platt": (a_cal, b_cal)}
