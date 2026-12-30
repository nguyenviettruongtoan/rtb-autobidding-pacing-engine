"""Render 6 publication-quality PNG figures and lightweight Plotly CDN dashboard (< 300 KB)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = {
    "navy": "#0F172A", "blue": "#2563EB", "teal": "#0D9488",
    "amber": "#D97706", "red": "#DC2626", "purple": "#7C3AED", "gray": "#64748B",
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#F8FAFC", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7, "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": True,
    "legend.facecolor": "white", "legend.edgecolor": "#CBD5E1", "legend.fontsize": 8,
    "savefig.dpi": 220, "savefig.bbox": "tight",
})


def make_fig1(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "spa_vs_fpa_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    algos = df[df["auction"] == "SPA"]["algorithm"].tolist()
    y = np.arange(len(algos))
    spa = df[df["auction"] == "SPA"].set_index("algorithm").loc[algos]
    fpa = df[df["auction"] == "FPA"].set_index("algorithm").loc[algos]

    axes[0].barh(y - 0.18, spa["pct_lp_mean"], xerr=spa["pct_lp_ci95"], height=0.34, color=PAL["blue"], capsize=2, label="SPA")
    axes[0].barh(y + 0.18, fpa["pct_lp_mean"], xerr=fpa["pct_lp_ci95"], height=0.34, color=PAL["teal"], capsize=2, label="FPA")
    axes[0].axvline(100.0, color=PAL["navy"], ls=":", lw=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(algos)
    axes[0].set_xlabel("% of Offline HiGHS Fluid LP Upper Bound")
    axes[0].set_title("A. Value Efficiency: SPA vs FPA (±95% CI)")
    axes[0].legend(loc="lower right")

    axes[1].barh(y - 0.18, spa["roas_mean"], height=0.34, color=PAL["blue"], label="SPA")
    axes[1].barh(y + 0.18, fpa["roas_mean"], height=0.34, color=PAL["red"], alpha=0.85, label="FPA")
    axes[1].axvline(1.35, color=PAL["navy"], ls="--", lw=1.3, label="Target RoAS (1.35)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(algos))
    axes[1].set_xlabel("Realized Return on Ad Spend (RoAS)")
    axes[1].set_title("B. RoAS Compliance (Unshaded OMD Collapse in FPA)")
    axes[1].legend(loc="lower right")

    fig.suptitle("Single-Agent Auto-Bidding: Second-Price vs First-Price Auction", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig1_spa_vs_fpa.png")
    plt.close(fig)


def make_fig2(r: Path, out: Path) -> None:
    ns = pd.read_csv(r / "nonstationary_surge.csv")
    tr = pd.read_csv(r / "surge_traces.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    colors = {
        "Truthful / Unpaced": PAL["gray"],
        "PID (Aggressive Kp=12)": PAL["red"],
        "PID (Damped Kp=3)": PAL["amber"],
        "Dual-OMD (Slow η=0.003)": PAL["purple"],
        "Dual-OMD (Fast η=0.04)": PAL["teal"],
    }
    axes[0].axvspan(0.45, 0.65, color="#FEE2E2", alpha=0.55, label="2.8× Flash Surge")
    axes[0].plot([0, 1], [0, 1], color=PAL["navy"], ls=":", lw=1.1, label="Linear Ideal Pace")
    for name, col in colors.items():
        s = tr[tr["algorithm"] == name]
        axes[0].plot(s["progress"], s["cum_spend_frac"], color=col, lw=1.9, label=name)
    axes[0].set_xlabel("Day Progress (t / T)")
    axes[0].set_ylabel("Cumulative Budget Spent Fraction")
    axes[0].set_title("A. Spend Trajectory Under Diurnal + 2.8× Surge")
    axes[0].legend(loc="upper left", fontsize=7.2)

    ns_s = ns.sort_values("pct_lp_mean", ascending=True)
    y = np.arange(len(ns_s))
    axes[1].barh(y, ns_s["pct_lp_mean"], xerr=ns_s["pct_lp_ci95"], color=[colors[a] for a in ns_s["algorithm"]], height=0.58, capsize=3)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ns_s["algorithm"])
    axes[1].set_xlabel("% of Offline Fluid LP Value (±95% CI)")
    axes[1].set_title("B. Surge Performance & Exhaustion Trade-Off")

    fig.suptitle("Non-Stationary Traffic Surge: PID Oscillation & Slow-OMD Exhaustion", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig2_nonstationary_surge.png")
    plt.close(fig)


def make_fig3(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "equilibrium_spa_fpa.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    x = np.arange(len(df))
    cols = [PAL["blue"] if a == "SPA" else PAL["teal"] for a in df["auction"]]
    axes[0].bar(x - 0.18, df["exchange_rev_mean"], yerr=df["exchange_rev_ci95"], width=0.35, color=PAL["blue"], capsize=2, label="Exchange Revenue")
    axes[0].bar(x + 0.18, df["liquid_welfare_mean"], yerr=df["liquid_welfare_ci95"], width=0.35, color=PAL["teal"], capsize=2, label="Liquid Welfare")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace(" Equilibrium ", "\nEq ").replace(" Online ", "\nOnline ") for s in df["setting"]], rotation=15, ha="right", fontsize=7.8)
    axes[0].set_ylabel("Total Value / Revenue")
    axes[0].set_title("A. Exchange Revenue vs Liquid Welfare (M=6 Bidders)")
    axes[0].legend(loc="best")

    axes[1].barh(x, df["avg_roas_mean"], color=cols, height=0.58)
    axes[1].axvline(1.275, color=PAL["red"], ls="--", lw=1.2, label="Mean Target RoAS (1.275)")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(df["setting"], fontsize=8.2)
    axes[1].set_xlabel("Mean Advertiser Realized RoAS")
    axes[1].set_title("B. Multi-Agent Advertiser RoAS Across Formats")
    axes[1].legend(loc="lower right")

    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("Multi-Agent Pacing Equilibrium & Online Exchange: SPA vs FPA", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig3_equilibrium_spa_fpa.png")
    plt.close(fig)


def make_fig4(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "winners_curse_ml.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    ms = [
        ("Logistic Regression", PAL["gray"], "o", "--"),
        ("PyTorch MLP (Overfit/Uncal)", PAL["red"], "s", "-"),
        ("PyTorch MLP (Platt Calibrated)", PAL["blue"], "^", "-"),
        ("PyTorch MLP (WC-Shrink 0.15)", PAL["teal"], "D", "-"),
        ("PyTorch MLP (WC-Shrink 0.30)", PAL["purple"], "*", "-"),
    ]
    ns = sorted(df["n_train"].unique())
    for m, col, mk, ls in ms:
        s = df[df["model"] == m].sort_values("n_train")
        axes[0].errorbar(s["n_train"], s["roas_mean"], yerr=s["roas_ci95"], color=col, marker=mk, ls=ls, lw=1.9, capsize=3, label=m)
        axes[1].errorbar(s["n_train"], s["pct_oracle_mean"], yerr=s["pct_oracle_ci95"], color=col, marker=mk, ls=ls, lw=1.9, capsize=3, label=m)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([f"{int(v):,}" for v in ns])
        ax.minorticks_off()
        ax.set_xlabel("Historical Training Impressions N (log)")
    axes[0].axhline(1.25, color=PAL["navy"], ls="--", lw=1.2, label="Target RoAS (1.25)")
    axes[0].set_ylabel("Realized Out-of-Sample RoAS")
    axes[0].set_title("A. The Auction Winner's Curse (RoAS Erosion)")
    axes[0].legend(loc="best", fontsize=7.2)
    axes[1].axhline(100.0, color=PAL["navy"], ls=":", lw=1.0)
    axes[1].set_ylabel("% of Oracle Value Achieved")
    axes[1].set_title("B. Downstream Value Efficiency vs Debiasing")
    axes[1].legend(loc="lower right", fontsize=7.2)

    fig.suptitle("Estimate-then-Bid: Contextual CTR Winner's Curse & Empirical-Bayes Shrinkage", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig4_winners_curse.png")
    plt.close(fig)


def make_fig5(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "step_size_ablation.csv").sort_values("eta")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    axes[0].errorbar(df["eta"], df["pct_lp_mean"], yerr=df["pct_lp_ci95"], color=PAL["teal"], marker="o", lw=2.1, capsize=3)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("OMD Dual Step Size η (log scale)")
    axes[0].set_ylabel("% of Offline Fluid LP Value")
    axes[0].set_title("A. Regret Sweet-Spot vs Step Size η")

    axes[1].plot(df["eta"], df["exhaust_frac_mean"] * 100, color=PAL["blue"], marker="s", lw=2.0, label="Budget Exhaustion Time (%)")
    ax2 = axes[1].twinx()
    ax2.plot(df["eta"], df["roas_mean"], color=PAL["red"], marker="^", lw=2.0, label="Realized RoAS")
    ax2.axhline(1.35, color=PAL["red"], ls=":", lw=1.0)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("OMD Dual Step Size η (log scale)")
    axes[1].set_ylabel("Budget Exhaustion Time (% of day)", color=PAL["blue"])
    ax2.set_ylabel("Realized RoAS", color=PAL["red"])
    axes[1].set_title("B. Pacing Smoothness & RoAS Tracking vs η")
    fig.suptitle("Primal-Dual OMD Step-Size Ablation Study", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig5_step_ablation.png")
    plt.close(fig)


def make_fig6(r: Path, out: Path) -> None:
    bm = pd.read_csv(r / "cpp_benchmark.csv")
    peak = bm.sort_values("size").groupby("kernel", as_index=False).last()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    y = np.arange(len(peak))
    bars = axes[0].barh(y, peak["speedup"], color=PAL["blue"], height=0.56)
    for b, sp in zip(bars, peak["speedup"]):
        axes[0].text(sp * 1.05, b.get_y() + b.get_height() / 2.0, f"{sp:.1f}×", va="center", fontweight="bold", fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.kernel}\n(T={int(r.size):,})" for r in peak.itertuples()], fontsize=8.3)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1.0, max(peak["speedup"]) * 2.8)
    axes[0].set_xlabel("Speedup: Native C++17 vs Pure Python (×, log)")
    axes[0].set_title("A. Native C++17 Kernel Speedup")

    bars2 = axes[1].barh(y, peak["m_imp_per_s"], color=PAL["teal"], height=0.56)
    for b, tp in zip(bars2, peak["m_imp_per_s"]):
        axes[1].text(tp * 1.04, b.get_y() + b.get_height() / 2.0, f"{tp:.1f}M/s", va="center", fontweight="bold", fontsize=9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(peak))
    axes[1].set_xlim(0.0, max(peak["m_imp_per_s"]) * 1.28)
    axes[1].set_xlabel("C++17 Throughput (Million Impressions / sec)")
    axes[1].set_title("B. Sustained Real-Time Exchange Throughput")

    fig.subplots_adjust(wspace=0.18)
    fig.suptitle("High-Frequency RTB Systems Performance (Native C++17 Core)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig6_cpp_throughput.png")
    plt.close(fig)


def make_dashboard(r: Path, dash_path: Path) -> None:
    dash_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((r / "summary.json").read_text(encoding="utf-8"))
    s1 = pd.read_csv(r / "spa_vs_fpa_benchmark.csv")
    tr = pd.read_csv(r / "surge_traces.csv")
    eq = pd.read_csv(r / "equilibrium_spa_fpa.csv")
    wc = pd.read_csv(r / "winners_curse_ml.csv")
    ab = pd.read_csv(r / "step_size_ablation.csv")
    bm = pd.read_csv(r / "cpp_benchmark.csv").sort_values("size").groupby("kernel", as_index=False).last()

    payload = {
        "s1": s1[["auction", "algorithm", "pct_lp_mean", "roas_mean"]].round(3).to_dict(orient="records"),
        "tr": tr.iloc[::2].round(4).to_dict(orient="records"),
        "eq": eq[["setting", "exchange_rev_mean", "liquid_welfare_mean", "avg_roas_mean"]].round(2).to_dict(orient="records"),
        "wc": wc[["n_train", "model", "roas_mean", "pct_oracle_mean"]].round(4).to_dict(orient="records"),
        "ab": ab[["eta", "pct_lp_mean", "roas_mean"]].round(4).to_dict(orient="records"),
        "bm": bm[["kernel", "speedup", "m_imp_per_s"]].round(2).to_dict(orient="records"),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>rtb-autobidding-pacing-engine — Interactive Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#14b8a6; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ font-size:1.45rem; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:0.86rem; margin-top:4px; }}
  .badge {{ background:#0f2942; color:var(--blue); border:1px solid #1e3a5f; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.3rem; font-weight:700; color:#f8fafc; margin-top:3px; }}
  .kpi .hint {{ font-size:0.74rem; color:var(--accent); margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .plot {{ width:100%; height:335px; }}
  footer {{ margin-top:18px; color:var(--muted); font-size:0.78rem; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>rtb-autobidding-pacing-engine</h1>
      <div class="sub">High-Frequency C++17 RTB Auto-Bidding, Primal-Dual OMD, FPA Bid Shading &amp; CTR Winner's-Curse Debiasing | Nguyen Viet Truong Toan (HUIT)</div>
    </div>
    <span class="badge">Backend: {meta['backend'].upper()} &bull; {meta['n_seeds']} seeds &times; {meta['n_imp']:,} imp</span>
  </header>
  <section class="kpis">
    <div class="kpi"><div class="lbl">Best SPA % Fluid LP</div><div class="val">{meta['exp1']['spa_best_pct_lp']:.2f}%</div><div class="hint">{meta['exp1']['spa_best']}</div></div>
    <div class="kpi"><div class="lbl">Best FPA % Fluid LP</div><div class="val">{meta['exp1']['fpa_best_pct_lp']:.2f}%</div><div class="hint">{meta['exp1']['fpa_best']}</div></div>
    <div class="kpi"><div class="lbl">Peak C++17 Speedup</div><div class="val">{meta['exp5']['max_speedup']:.1f}&times;</div><div class="hint">vs Pure-Python mirror</div></div>
    <div class="kpi"><div class="lbl">Peak Throughput</div><div class="val">{meta['exp5']['peak_m_imp_per_s']:.1f}M/s</div><div class="hint">impressions / sec</div></div>
  </section>
  <section class="grid">
    <div class="card"><div id="p1" class="plot"></div></div>
    <div class="card"><div id="p2" class="plot"></div></div>
    <div class="card"><div id="p3" class="plot"></div></div>
    <div class="card"><div id="p4" class="plot"></div></div>
    <div class="card"><div id="p5" class="plot"></div></div>
    <div class="card"><div id="p6" class="plot"></div></div>
  </section>
  <footer>All metrics computed from live C++17/HiGHS/PyTorch experiment CSVs &bull; Plotly CDN (&lt; 300 KB).</footer>
</div>
<script>
const D = {json.dumps(payload, separators=(',', ':'))};
const L = (t, x, y) => ({{ title:{{text:t,font:{{color:'#f1f5f9',size:13}}}}, paper_bgcolor:'#111827', plot_bgcolor:'#0f172a', font:{{color:'#cbd5e1',size:11}}, margin:{{l:58,r:20,t:42,b:46}}, xaxis:{{title:x,gridcolor:'#1e293b'}}, yaxis:{{title:y,gridcolor:'#1e293b'}}, legend:{{bgcolor:'rgba(17,24,39,0.75)',font:{{size:10}}}} }});
const C = {{ responsive:true, displayModeBar:false }};

const spa = D.s1.filter(r=>r.auction==='SPA');
const fpa = D.s1.filter(r=>r.auction==='FPA');
Plotly.newPlot('p1', [
  {{type:'bar',name:'SPA %LP',x:spa.map(r=>r.algorithm),y:spa.map(r=>r.pct_lp_mean),marker:{{color:'#38bdf8'}}}},
  {{type:'bar',name:'FPA %LP',x:fpa.map(r=>r.algorithm),y:fpa.map(r=>r.pct_lp_mean),marker:{{color:'#14b8a6'}}}}
], Object.assign(L('Single-Agent Value Efficiency (% Fluid LP)','Algorithm','% Fluid LP'),{{barmode:'group'}}), C);

const algs = [...new Set(D.tr.map(r=>r.algorithm))];
Plotly.newPlot('p2', algs.map(a=>{{ const s=D.tr.filter(r=>r.algorithm===a); return {{type:'scatter',mode:'lines',name:a,x:s.map(r=>r.progress),y:s.map(r=>r.cum_spend_frac)}}; }}), L('Cumulative Spend Under 2.8× Flash Surge','Day Progress','Budget Spent Frac'), C);

Plotly.newPlot('p3', [
  {{type:'bar',name:'Exchange Rev',x:D.eq.map(r=>r.setting),y:D.eq.map(r=>r.exchange_rev_mean),marker:{{color:'#38bdf8'}}}},
  {{type:'bar',name:'Liquid Welfare',x:D.eq.map(r=>r.setting),y:D.eq.map(r=>r.liquid_welfare_mean),marker:{{color:'#14b8a6'}}}}
], Object.assign(L('Multi-Agent Exchange: SPA vs FPA','Setting','Value'),{{barmode:'group'}}), C);

const wms = ['Logistic Regression','PyTorch MLP (Overfit/Uncal)','PyTorch MLP (Platt Calibrated)','PyTorch MLP (WC-Shrink 0.15)','PyTorch MLP (WC-Shrink 0.30)'];
Plotly.newPlot('p4', wms.map(m=>{{ const s=D.wc.filter(r=>r.model===m); return {{type:'scatter',mode:'lines+markers',name:m,x:s.map(r=>r.n_train),y:s.map(r=>r.roas_mean)}}; }}), Object.assign(L('Contextual CTR Winner’s Curse (Realized RoAS)','Training N (log)','Realized RoAS'),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Training N'}}}}), C);

Plotly.newPlot('p5', [{{type:'scatter',mode:'lines+markers',x:D.ab.map(r=>r.eta),y:D.ab.map(r=>r.pct_lp_mean),line:{{color:'#14b8a6',width:2}}}}], Object.assign(L('OMD Step-Size η Ablation (% Fluid LP)','Step Size η (log)','% Fluid LP'),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Step Size η'}}}}), C);

Plotly.newPlot('p6', [{{type:'bar',orientation:'h',y:D.bm.map(r=>r.kernel),x:D.bm.map(r=>r.speedup),text:D.bm.map(r=>r.speedup.toFixed(1)+'×'),textposition:'outside',marker:{{color:'#38bdf8'}}}}], Object.assign(L('Native C++17 vs Python Speedup','Speedup (log)',''),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Speedup (×)'}},margin:{{l:165,r:45,t:42,b:44}}}}), C);
</script>
</body>
</html>
"""
    dash_path.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {dash_path} ({dash_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=str, default="reports")
    parser.add_argument("--dashboard", type=str, default="dashboard/index.html")
    args = parser.parse_args()
    rep = Path(args.reports)
    fdir = rep / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    make_fig1(rep, fdir)
    make_fig2(rep, fdir)
    make_fig3(rep, fdir)
    make_fig4(rep, fdir)
    make_fig5(rep, fdir)
    make_fig6(rep, fdir)
    if args.reports == "reports":
        make_dashboard(rep, Path(args.dashboard))
    print(f"Rendered 6 PNG figures to {fdir}")


if __name__ == "__main__":
    main()
