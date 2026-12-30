"""Full & --quick reproducible benchmark suite for rtb-autobidding-pacing-engine."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rtb import CPP_AVAILABLE, active_backend, backend
from rtb.ctr_model import fit_logistic_ctr, fit_torch_ctr_mlp, log_loss, predict_logistic_ctr
from rtb.market import (
    generate_contextual_ctr_dataset,
    generate_multiagent_values,
    generate_single_agent_stream,
)
from rtb.oracle import solve_offline_fluid_lp
from rtb.stats import mean_ci95


def run_exp1_spa_vs_fpa(out_dir: Path, n_seeds: int, n_imp: int) -> dict:
    print("[Exp 1] Single-agent SPA vs FPA benchmark against HiGHS Offline Fluid LP Oracle...")
    roas_target = 1.35
    rows = []
    for auction_type, a_lbl in [(backend.AUCTION_SPA, "SPA"), (backend.AUCTION_FPA, "FPA")]:
        algos = [
            ("Truthful / Unpaced", backend.ALGO_TRUTHFUL),
            ("PID Controller", backend.ALGO_PID),
            ("Primal-Dual OMD (Budget)", backend.ALGO_OMD_BUDGET),
            ("Dual-Constraint OMD (B+RoAS)", backend.ALGO_OMD_DUAL),
            ("FPA Shaded Dual-OMD", backend.ALGO_FPA_SHADED),
        ]
        buckets = {name: [] for name, _ in algos}
        oracles = []
        for s in range(n_seeds):
            v, d = generate_single_agent_stream(n_imp, seed=1000 + s, nonstationary=False)
            budget = 0.22 * float(np.sum(d))
            lp = solve_offline_fluid_lp(v, d, budget, roas_target=roas_target)
            oracles.append(lp["total_val"])
            for name, mode in algos:
                res = backend.run_single_agent(
                    v, v, d, budget, roas_target=roas_target, auction_type=auction_type,
                    algo_mode=mode, init_mu=1.0, eta_mu=0.015, eta_lam=0.015, kp=4.0, ki=0.05, kd=0.3,
                )
                buckets[name].append({
                    "total_val": res["total_val"],
                    "pct_lp": 100.0 * res["total_val"] / max(1e-6, lp["total_val"]),
                    "budget_util": res["budget_util"],
                    "roas": res["roas"],
                    "roas_viol": 1.0 if res["roas"] < roas_target - 0.01 else 0.0,
                    "exhaust_frac": res["exhaust_frac"],
                    "win_rate": res["win_rate"],
                })
        for name, _ in algos:
            rec = {"auction": a_lbl, "algorithm": name, "n_seeds": n_seeds, "n_imp": n_imp, "roas_target": roas_target}
            for col in ["total_val", "pct_lp", "budget_util", "roas", "roas_viol", "exhaust_frac", "win_rate"]:
                mu, hw, _ = mean_ci95([x[col] for x in buckets[name]])
                rec[f"{col}_mean"] = mu
                rec[f"{col}_ci95"] = hw
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "spa_vs_fpa_benchmark.csv", index=False)
    spa_best = df[df["auction"] == "SPA"].sort_values("pct_lp_mean", ascending=False).iloc[0]
    fpa_best = df[df["auction"] == "FPA"].sort_values("pct_lp_mean", ascending=False).iloc[0]
    return {
        "spa_best": str(spa_best["algorithm"]),
        "spa_best_pct_lp": float(spa_best["pct_lp_mean"]),
        "fpa_best": str(fpa_best["algorithm"]),
        "fpa_best_pct_lp": float(fpa_best["pct_lp_mean"]),
    }


def run_exp2_nonstationary_surge(out_dir: Path, n_seeds: int, n_imp: int) -> dict:
    print("[Exp 2] Non-stationary diurnal + 2.8x flash-sale surge stress test...")
    roas_target = 1.30
    configs = [
        ("Truthful / Unpaced", backend.ALGO_TRUTHFUL, 0.015, 0.015, 4.0, 0.05),
        ("PID (Aggressive Kp=12)", backend.ALGO_PID, 0.0, 0.0, 12.0, 0.25),
        ("PID (Damped Kp=3)", backend.ALGO_PID, 0.0, 0.0, 3.0, 0.04),
        ("Dual-OMD (Slow η=0.003)", backend.ALGO_OMD_DUAL, 0.003, 0.003, 0.0, 0.0),
        ("Dual-OMD (Fast η=0.04)", backend.ALGO_OMD_DUAL, 0.04, 0.04, 0.0, 0.0),
    ]
    buckets = {c[0]: [] for c in configs}
    trace_rows = []
    stride = max(1, n_imp // 100)

    for s in range(n_seeds):
        v, d = generate_single_agent_stream(n_imp, seed=2000 + s, nonstationary=True, surge_mult=2.8)
        budget = 0.22 * float(np.sum(d))
        lp = solve_offline_fluid_lp(v, d, budget, roas_target=roas_target)
        for name, mode, em, el, kp, ki in configs:
            res = backend.run_single_agent(
                v, v, d, budget, roas_target=roas_target, auction_type=backend.AUCTION_SPA,
                algo_mode=mode, init_mu=1.0, eta_mu=em, eta_lam=el, kp=kp, ki=ki, kd=0.5,
                trace_stride=stride if s == 0 else 0,
            )
            buckets[name].append({
                "pct_lp": 100.0 * res["total_val"] / max(1e-6, lp["total_val"]),
                "budget_util": res["budget_util"],
                "roas": res["roas"],
                "exhaust_frac": res["exhaust_frac"],
            })
            if s == 0:
                for idx, (sp, mu_v) in enumerate(zip(res["spend_trace"], res["mu_trace"])):
                    trace_rows.append({
                        "algorithm": name,
                        "progress": (idx + 1) / len(res["spend_trace"]),
                        "cum_spend_frac": float(sp),
                        "mu": float(mu_v),
                    })

    rows = []
    for name, *_ in configs:
        rec = {"algorithm": name, "n_seeds": n_seeds}
        for col in ["pct_lp", "budget_util", "roas", "exhaust_frac"]:
            mu, hw, _ = mean_ci95([x[col] for x in buckets[name]])
            rec[f"{col}_mean"] = mu
            rec[f"{col}_ci95"] = hw
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out_dir / "nonstationary_surge.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(out_dir / "surge_traces.csv", index=False)
    return {"surge_mult": 2.8}


def run_exp3_multiagent_equilibrium(out_dir: Path, n_seeds: int, n_imp: int) -> dict:
    print("[Exp 3] Multi-agent pacing equilibrium & online exchange: SPA vs FPA...")
    n_agents = 6
    configs = [
        ("SPA Equilibrium (Tâtonnement)", "eq", backend.AUCTION_SPA, 1.0, 4),
        ("FPA Equilibrium (Unshaded)", "eq", backend.AUCTION_FPA, 1.0, 4),
        ("FPA Equilibrium (Shade 0.80)", "eq", backend.AUCTION_FPA, 0.80, 4),
        ("SPA Online Dual-OMD (M=6)", "online", backend.AUCTION_SPA, 1.0, backend.ALGO_OMD_DUAL),
        ("FPA Online Unshaded OMD (M=6)", "online", backend.AUCTION_FPA, 1.0, backend.ALGO_OMD_DUAL),
        ("FPA Online Shaded OMD (M=6)", "online", backend.AUCTION_FPA, 1.0, backend.ALGO_FPA_SHADED),
    ]
    rows = []
    for label, kind, atype, shade, mode in configs:
        revs, lws, roass, utils = [], [], [], []
        for s in range(n_seeds):
            v_mat, budgets, roas_t = generate_multiagent_values(n_imp, n_agents=n_agents, seed=3000 + s)
            if kind == "eq":
                res = backend.tatonnement_equilibrium(
                    v_mat, budgets, roas_t, auction_type=atype, shade_factor=shade, max_iters=100, step_size=0.25
                )
            else:
                modes = np.full(n_agents, mode, dtype=np.int32)
                res = backend.run_multiagent_exchange(
                    v_mat, v_mat, budgets, roas_t, modes, auction_type=atype, eta_mu=0.015, eta_lam=0.015
                )
            revs.append(res["exchange_rev"])
            lws.append(res["liquid_welfare"])
            roass.append(float(np.mean(res["agent_val"] / np.maximum(1e-6, res["agent_spend"]))))
            utils.append(float(np.mean(res["agent_spend"] / budgets)))
        rows.append({
            "setting": label,
            "auction": "SPA" if atype == backend.AUCTION_SPA else "FPA",
            "exchange_rev_mean": mean_ci95(revs)[0],
            "exchange_rev_ci95": mean_ci95(revs)[1],
            "liquid_welfare_mean": mean_ci95(lws)[0],
            "liquid_welfare_ci95": mean_ci95(lws)[1],
            "avg_roas_mean": mean_ci95(roass)[0],
            "avg_budget_util_mean": mean_ci95(utils)[0],
        })
    pd.DataFrame(rows).to_csv(out_dir / "equilibrium_spa_fpa.csv", index=False)
    return {"n_agents": n_agents}


def run_exp4_winners_curse_ml(out_dir: Path, n_seeds: int, train_sizes: list[int], n_test: int) -> dict:
    print("[Exp 4] Contextual PyTorch CTR Winner's Curse & Empirical-Bayes debiasing...")
    conv_val = 20.0
    roas_target = 1.25
    rows = []
    for n_tr in train_sizes:
        buckets: dict[str, list[dict]] = {
            k: [] for k in [
                "Oracle True CTR",
                "Logistic Regression",
                "PyTorch MLP (Overfit/Uncal)",
                "PyTorch MLP (Platt Calibrated)",
                "PyTorch MLP (WC-Shrink 0.15)",
                "PyTorch MLP (WC-Shrink 0.30)",
            ]
        }
        for s in range(n_seeds):
            X_all, p_all, y_all, d_all = generate_contextual_ctr_dataset(n_tr + n_test, n_features=10, conv_value=conv_val, seed=4000 + n_tr + s * 29)
            X_tr, y_tr = X_all[:n_tr], y_all[:n_tr]
            X_te, p_te, y_te, d_te = X_all[n_tr:], p_all[n_tr:], y_all[n_tr:], d_all[n_tr:]
            v_true = conv_val * p_te
            budget = 0.25 * float(np.sum(d_te))

            w_l, b_l = fit_logistic_ctr(X_tr, y_tr)
            p_log = predict_logistic_ctr(X_te, w_l, b_l)

            # High-capacity unregularized MLP (exposes Winner's Curse!)
            mlp_over = fit_torch_ctr_mlp(X_tr, y_tr, hidden=96, weight_decay=0.0, epochs=110, lr=2e-2, early_stop=False, seed=s)
            p_over = mlp_over["predict"](X_te, calibrated=False, wc_shrink=0.0)

            # Regularized + Platt-calibrated MLP
            mlp_cal = fit_torch_ctr_mlp(X_tr, y_tr, hidden=48, weight_decay=1.5e-2, epochs=75, lr=1.5e-2, early_stop=True, seed=s)
            p_cal = mlp_cal["predict"](X_te, calibrated=True, wc_shrink=0.0)
            p_wc15 = mlp_cal["predict"](X_te, calibrated=True, wc_shrink=0.15)
            p_wc30 = mlp_cal["predict"](X_te, calibrated=True, wc_shrink=0.30)

            or_res = backend.run_single_agent(v_true, v_true, d_te, budget, roas_target=roas_target, auction_type=backend.AUCTION_SPA, algo_mode=backend.ALGO_OMD_DUAL, eta_mu=0.015, eta_lam=0.015)
            or_val = or_res["total_val"]

            for name, p_hat in [
                ("Oracle True CTR", p_te),
                ("Logistic Regression", p_log),
                ("PyTorch MLP (Overfit/Uncal)", p_over),
                ("PyTorch MLP (Platt Calibrated)", p_cal),
                ("PyTorch MLP (WC-Shrink 0.15)", p_wc15),
                ("PyTorch MLP (WC-Shrink 0.30)", p_wc30),
            ]:
                r = or_res if name == "Oracle True CTR" else backend.run_single_agent(
                    v_true, conv_val * p_hat, d_te, budget, roas_target=roas_target,
                    auction_type=backend.AUCTION_SPA, algo_mode=backend.ALGO_OMD_DUAL, eta_mu=0.015, eta_lam=0.015,
                )
                buckets[name].append({
                    "logloss": log_loss(p_hat, y_te),
                    "total_val": r["total_val"],
                    "pct_oracle": 100.0 * r["total_val"] / max(1e-6, or_val),
                    "roas": r["roas"],
                    "roas_viol": 1.0 if r["roas"] < roas_target - 0.01 else 0.0,
                    "budget_util": r["budget_util"],
                })

        for name, recs in buckets.items():
            rec = {"n_train": n_tr, "model": name, "roas_target": roas_target}
            for col in ["logloss", "total_val", "pct_oracle", "roas", "roas_viol", "budget_util"]:
                mu, hw, _ = mean_ci95([x[col] for x in recs])
                rec[f"{col}_mean"] = mu
                rec[f"{col}_ci95"] = hw
            rows.append(rec)

    pd.DataFrame(rows).to_csv(out_dir / "winners_curse_ml.csv", index=False)
    return {"train_sizes": train_sizes}


def run_exp5_ablation_and_cpp_benchmark(out_dir: Path, n_seeds: int, n_imp: int) -> dict:
    print("[Exp 5] OMD step-size ablation & native C++17 throughput benchmark...")
    # 5a. OMD step-size ablation
    roas_target = 1.35
    rows_ab = []
    for eta in [0.0005, 0.002, 0.01, 0.03, 0.10, 0.40]:
        pcts, roass, exhs = [], [], []
        for s in range(n_seeds):
            v, d = generate_single_agent_stream(n_imp, seed=5000 + s)
            budget = 0.22 * float(np.sum(d))
            lp = solve_offline_fluid_lp(v, d, budget, roas_target=roas_target)
            res = backend.run_single_agent(
                v, v, d, budget, roas_target=roas_target, auction_type=backend.AUCTION_SPA,
                algo_mode=backend.ALGO_OMD_DUAL, eta_mu=eta, eta_lam=eta,
            )
            pcts.append(100.0 * res["total_val"] / max(1e-6, lp["total_val"]))
            roass.append(res["roas"])
            exhs.append(res["exhaust_frac"])
        rows_ab.append({
            "eta": eta,
            "pct_lp_mean": mean_ci95(pcts)[0],
            "pct_lp_ci95": mean_ci95(pcts)[1],
            "roas_mean": mean_ci95(roass)[0],
            "exhaust_frac_mean": mean_ci95(exhs)[0],
        })
    pd.DataFrame(rows_ab).to_csv(out_dir / "step_size_ablation.csv", index=False)

    # 5b. C++17 vs pure-Python throughput benchmark
    rows_bm = []
    for n_t in [20000, 100000]:
        v, d = generate_single_agent_stream(n_t, seed=99)
        budget = 0.22 * float(np.sum(d))
        t0 = time.perf_counter()
        backend.run_single_agent(v, v, d, budget, auction_type=backend.AUCTION_SPA, algo_mode=backend.ALGO_OMD_DUAL, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.run_single_agent(v, v, d, budget, auction_type=backend.AUCTION_SPA, algo_mode=backend.ALGO_OMD_DUAL, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Single-Agent SPA Dual-OMD", "size": n_t, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6), "m_imp_per_s": (n_t / 1e6) / max(t_cpp / 1000.0, 1e-9)})

    for n_t in [20000, 100000]:
        v, d = generate_single_agent_stream(n_t, seed=100)
        budget = 0.22 * float(np.sum(d))
        t0 = time.perf_counter()
        backend.run_single_agent(v, v, d, budget, auction_type=backend.AUCTION_FPA, algo_mode=backend.ALGO_FPA_SHADED, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.run_single_agent(v, v, d, budget, auction_type=backend.AUCTION_FPA, algo_mode=backend.ALGO_FPA_SHADED, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Single-Agent FPA Shaded", "size": n_t, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6), "m_imp_per_s": (n_t / 1e6) / max(t_cpp / 1000.0, 1e-9)})

    v_m, b_m, r_m = generate_multiagent_values(25000, n_agents=6, seed=101)
    modes = np.full(6, backend.ALGO_FPA_SHADED, dtype=np.int32)
    t0 = time.perf_counter()
    backend.run_multiagent_exchange(v_m, v_m, b_m, r_m, modes, auction_type=backend.AUCTION_FPA, force_ref=True)
    t_py = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    backend.run_multiagent_exchange(v_m, v_m, b_m, r_m, modes, auction_type=backend.AUCTION_FPA, force_ref=False)
    t_cpp = (time.perf_counter() - t0) * 1000.0
    rows_bm.append({"kernel": "Multi-Agent Exchange (M=6)", "size": 25000, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6), "m_imp_per_s": (25000 / 1e6) / max(t_cpp / 1000.0, 1e-9)})

    t0 = time.perf_counter()
    backend.tatonnement_equilibrium(v_m, b_m, r_m, auction_type=backend.AUCTION_SPA, max_iters=60, force_ref=True)
    t_py = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    backend.tatonnement_equilibrium(v_m, b_m, r_m, auction_type=backend.AUCTION_SPA, max_iters=60, force_ref=False)
    t_cpp = (time.perf_counter() - t0) * 1000.0
    rows_bm.append({"kernel": "Tâtonnement Eq (60 iters)", "size": 25000, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6), "m_imp_per_s": (25000 * 60 / 1e6) / max(t_cpp / 1000.0, 1e-9)})

    pd.DataFrame(rows_bm).to_csv(out_dir / "cpp_benchmark.csv", index=False)
    return {
        "max_speedup": float(max(r["speedup"] for r in rows_bm)),
        "peak_m_imp_per_s": float(max(r["m_imp_per_s"] for r in rows_bm)),
        "backend": active_backend(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else (Path("reports/quick") if args.quick else Path("reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    if args.quick:
        n_seeds, n_imp, n_eq_imp, train_sizes, n_test = 3, 8000, 6000, [1000, 3000], 4000
    else:
        n_seeds, n_imp, n_eq_imp, train_sizes, n_test = 16, 40000, 25000, [1000, 3000, 10000], 15000

    print(f"=== rtb-autobidding-pacing-engine | mode={'quick' if args.quick else 'full'} | backend={active_backend()} (CPP={CPP_AVAILABLE}) ===")
    s1 = run_exp1_spa_vs_fpa(out_dir, n_seeds=n_seeds, n_imp=n_imp)
    s2 = run_exp2_nonstationary_surge(out_dir, n_seeds=min(n_seeds, 14), n_imp=n_imp)
    s3 = run_exp3_multiagent_equilibrium(out_dir, n_seeds=min(n_seeds, 14), n_imp=n_eq_imp)
    s4 = run_exp4_winners_curse_ml(out_dir, n_seeds=min(n_seeds, 10), train_sizes=train_sizes, n_test=n_test)
    s5 = run_exp5_ablation_and_cpp_benchmark(out_dir, n_seeds=min(n_seeds, 14), n_imp=n_imp)

    elapsed = time.perf_counter() - t_start
    meta = {
        "mode": "quick" if args.quick else "full",
        "backend": active_backend(),
        "cpp_available": CPP_AVAILABLE,
        "elapsed_seconds": round(elapsed, 2),
        "n_seeds": n_seeds,
        "n_imp": n_imp,
        "exp1": s1, "exp2": s2, "exp3": s3, "exp4": s4, "exp5": s5,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Done in {elapsed:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
