# rtb-autobidding-pacing-engine

[![CI](https://github.com/nguyenviettruongtoan/rtb-autobidding-pacing-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenviettruongtoan/rtb-autobidding-pacing-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20native%20core-00599C.svg)](src/cpp/core.cpp)
[![PyTorch](https://img.shields.io/badge/PyTorch-Contextual%20CTR-EE4C2C.svg)](src/rtb/ctr_model.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**High-frequency Real-Time Bidding (RTB) ad-exchange auto-bidding & pacing engine** powered by a **native C++17 core** (`23.1M–28.1M impressions/sec`, up to **`158.2×`** vs. Python), **SciPy HiGHS** exact offline Fluid LP oracles, **First-Price Auction (FPA) Ratio-CDF bid shading**, **multi-agent tâtonnement pacing equilibrium**, and **PyTorch contextual CTR Winner's-Curse debiasing**.

---

## Key Empirical Highlights (All Real Multi-Seed Runs ± 95% CI)

Evaluated across **16 seeds $\times$ 40,000 sequential impressions** (`RoAS target = 1.35`, tight budget `22%` of market spend):

| Auction | Algorithm | % of Offline Fluid LP ±95% CI | Realized RoAS | Exhaustion Time |
|---|---|---:|---:|---:|
| SPA | **Dual-Constraint OMD (B+RoAS)** | **99.56% ± 0.03%** | **2.782** | 100.0% |
| SPA | PID Controller | 92.28% ± 0.14% | 2.579 | 100.0% |
| SPA | Truthful / Unpaced | 67.98% ± 0.17% | 1.899 | 100.0% |
| FPA | **FPA Shaded Dual-OMD (Ratio-CDF)** | **77.58% ± 0.08%** | **2.168** | **99.7%** |
| FPA | Primal-Dual OMD (Budget) | 77.42% ± 0.09% | 2.163 | 99.2% |
| FPA | PID Controller | 67.68% ± 0.18% | 1.891 | 75.0% |
| FPA | Truthful / Unpaced | **35.79% ± 0.12%** | **1.000 (100% viol.)** | **19.6%** |

* **OMD Step-Size Sweet Spot:** At $\eta = 0.03$, Dual-Constraint OMD achieves **`99.65% ± 0.02%`** of the exact offline HiGHS Fluid LP upper bound (degrading to `90.02%` at $\eta=0.0005$ and `97.62%` at $\eta=0.40$).
* **Non-Stationary 2.8× Flash-Sale Surge:** Aggressive cumulative-error PID (`Kp=12`, **`98.72% ± 0.03%`**) honestly edges out fixed-step Dual-OMD (`98.38% ± 0.04%`), while Truthful drops to `78.92%`.
* **Contextual CTR Winner's Curse:** At $N=1{,}000$, an overfit uncalibrated PyTorch MLP collapses to **`63.52% ± 3.22%`** of Oracle value (`RoAS = 1.327` vs. Oracle `1.971`). Platt calibration recovers **+20.45 pp** (`83.97%`), and at $N=10{,}000$ **Platt-calibrated PyTorch MLP overtakes Logistic Regression** (`89.42% ± 0.55%` vs. `89.00% ± 0.24%`).
* **Native C++17 Performance:** **`158.2×`** speedup on 6-bidder FPA exchange (`27.46 ms`), **`114.6×`** on 100k SPA Dual-OMD (`4.32 ms`, **`23.1M imp/s`**), **`84.7×`** on 100k FPA Ratio-CDF Shading (`15.92 ms`), **`28.1M imp/s`** on Tâtonnement equilibrium.

---

## Visual Summary

| SPA vs. FPA Benchmark & RoAS Compliance | Non-Stationary 2.8× Flash-Sale Surge |
|---|---|
| ![SPA vs FPA](reports/figures/fig1_spa_vs_fpa.png) | ![Surge](reports/figures/fig2_nonstationary_surge.png) |

| Multi-Agent Equilibrium: SPA vs. FPA | Contextual CTR Winner's Curse & Shrinkage |
|---|---|
| ![Equilibrium](reports/figures/fig3_equilibrium_spa_fpa.png) | ![Winners Curse](reports/figures/fig4_winners_curse.png) |

| OMD Step-Size Ablation | Native C++17 Throughput & Speedup |
|---|---|
| ![Step Ablation](reports/figures/fig5_step_ablation.png) | ![Throughput](reports/figures/fig6_cpp_throughput.png) |

- Interactive Plotly CDN dashboard (`32.0 KB`): open [dashboard/index.html](dashboard/index.html)
- Full quantitative research paper: [PAPER.md](PAPER.md)

---

## Quick Start

```bash
python src/rtb/build_cpp.py
PYTHONPATH=src pytest -v
PYTHONPATH=src python -m experiments.run_all
PYTHONPATH=src python -m experiments.render_artifacts
```

## Author

**Nguyen Viet Truong Toan** — Data Science Engineer @ HUIT  
GitHub: [@nguyenviettruongtoan](https://github.com/nguyenviettruongtoan)
