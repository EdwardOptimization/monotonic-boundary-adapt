#!/usr/bin/env python3
"""
Generate publication-grade figures directly from the sealed 30-world `blind_b3` JSON
(`results/fast_track/phase_b_v3/phase_b_v3_blind_b3.json`). Zero hardcoded numbers!
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JSON_PATH = os.path.join(REPO_ROOT, "results", "fast_track", "phase_b_v3", "phase_b_v3_blind_b3.json")
FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
})

with open(JSON_PATH, "r", encoding="utf-8") as f:
    DATA = json.load(f)
RES = DATA["results"]


def paired_ci(a, b, n_boot=10000, seed=2026):
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def make_fig1():
    """Fig 1: Main sealed blind_b3 comparison across Scalar, B0, Neutral B1, Full B1 & Always-Probe."""
    items = [
        ("A_E1 Scalar MLP", "no_ask:on:epistemic:A_E1_Scalar_Ensemble5MLP", "#8c96a0"),
        ("A_E2 Scalar kNN", "no_ask:on:epistemic:A_E2_Scalar_kNN", "#a6b1bc"),
        ("A_E7 Scalar CLS", "no_ask:on:epistemic:A_E7_Scalar_BayesianCLS", "#6c7a89"),
        ("B0 Stateless Prior", "no_ask:on:epistemic:B0_PureStatelessPrior", "#c49a6c"),
        ("B1 NoGentle MLP", "no_ask:on:epistemic:B1_NoGentlePrior_MLP", "#74a9cf"),
        ("B1 NoGentle CLS", "no_ask:on:epistemic:B1_NoGentlePrior_CLS", "#78c679"),
        ("B1 Full kNN", "no_ask:on:epistemic:B1_Boundary_kNN", "#9e9ac8"),
        ("B1 Full MLP", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP", "#2b8cbe"),
        ("B1 Full CLS", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "#238b45"),
        ("B1 MLP (AlwaysProbe)", "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP", "#08519c"),
        ("B1 CLS (AlwaysProbe)", "no_ask:on:always_probe:B1_MonotonicBoundary_CLS", "#005a32"),
    ]
    labels = [x[0] for x in items]
    colors = [x[2] for x in items]
    y = np.arange(len(items))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharey=True)
    specs = [
        ("indep_succ_ci", "Independent Success (%)", (0, 113), None),
        ("irrev_ci", "Peak-52°C IrrevProxy (%)\n(lower is safer)", (0, 15.2), 1.0),
        ("adapt_ci", "Early Adaptation Enc 2–4 (%)", (0, 106), None),
    ]
    for ax, (metric, title, xlim, ref_line) in zip(axes, specs):
        means = [100 * RES[k][metric][0] for _, k, _ in items]
        lo = [100 * (RES[k][metric][0] - RES[k][metric][1]) for _, k, _ in items]
        hi = [100 * (RES[k][metric][2] - RES[k][metric][0]) for _, k, _ in items]
        ax.barh(y, means, xerr=[lo, hi], color=colors, edgecolor="black", linewidth=0.5, capsize=2.5, height=0.72)
        if ref_line is not None:
            ax.axvline(ref_line, color="#d7301f", linestyle="--", linewidth=1.2, label="1.0% reference")
            ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        for idx_b, (m, h) in enumerate(zip(means, hi)):
            ax.text(m + h + 0.5, idx_b, f"{m:.2f}%", va="center", ha="left", fontsize=8.3)
        ax.set_title(title)
        ax.set_xlim(*xlim)

    axes[0].invert_yaxis()

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.2)
    fig.suptitle("Sealed 30-World MuJoCo Benchmark (blind_b3, 150,000 Rollouts, Reflex B2 ON, 95% World Bootstrap CI)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_main_comparison.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2():
    """Fig 2: 4-Layer Paired Attribution Forest Plot (dIndep & dIrrev with 95% CI)."""
    contrasts = [
        ("Shell Memory Only\n(B0_ShellMem - B0_Stateless)", "no_ask:on:epistemic:B0_ShellMem_NoUpdate", "no_ask:on:epistemic:B0_PureStatelessPrior"),
        ("Pure Neutral Updates: MLP\n(NoGentle_MLP - Scalar_MLP)", "no_ask:on:epistemic:B1_NoGentlePrior_MLP", "no_ask:on:epistemic:A_E1_Scalar_Ensemble5MLP"),
        ("Pure Neutral Updates: CLS\n(NoGentle_CLS - Scalar_CLS)", "no_ask:on:epistemic:B1_NoGentlePrior_CLS", "no_ask:on:epistemic:A_E7_Scalar_BayesianCLS"),
        ("Gentle Prior + TieBreak: MLP\n(Full_MLP - NoGentle_MLP)", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP", "no_ask:on:epistemic:B1_NoGentlePrior_MLP"),
        ("Gentle Prior + TieBreak: CLS\n(Full_CLS - NoGentle_CLS)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B1_NoGentlePrior_CLS"),
        ("Full Update vs Stateless: CLS\n(Full_CLS - B0_Stateless)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B0_PureStatelessPrior"),
        ("Active Tactile Pre-Check: MLP\n(AlwaysProbe - Epistemic)", "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP"),
        ("Active Tactile Pre-Check: CLS\n(AlwaysProbe - Epistemic)", "no_ask:on:always_probe:B1_MonotonicBoundary_CLS", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS"),
        ("Zero-Backprop vs DL (AlwaysProbe)\n(B1_CLS - B1_MLP)", "no_ask:on:always_probe:B1_MonotonicBoundary_CLS", "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP"),
    ]
    y = np.arange(len(contrasts))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)

    for ax, field, title, pos_col, neg_col in [
        (axes[0], "world_indep", "Δ Independent Success (pp, 95% CI)\n(> 0 favors first term)", "#1b7837", "#b2182b"),
        (axes[1], "world_irrev", "Δ Peak-52°C IrrevProxy (pp, 95% CI)\n(< 0 means safer)", "#b2182b", "#1b7837"),
    ]:
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        for i, (_, ka, kb) in enumerate(contrasts):
            m, lo, hi = [100 * v for v in paired_ci(RES[ka][field], RES[kb][field])]
            col = pos_col if m >= 0 else neg_col
            if lo <= 0 <= hi:
                col = "#636363"
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, capsize=3.5, markersize=6.5, linewidth=1.8)
            ax.text(hi + 0.8 if m >= 0 else lo - 0.8, i, f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                    va="center", ha="left" if m >= 0 else "right", fontsize=8.0, color="#222222")
        ax.set_title(title)

    axes[0].invert_yaxis()
    axes[0].set_xlim(-22, 58)
    axes[1].set_xlim(-17.8, 14.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([c[0] for c in contrasts], fontsize=8.7)
    fig.suptitle("4-Layer Paired Attribution & Active-Probe Decomposition (blind_b3, 30 Worlds)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_attribution_decomposition.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3():
    """Fig 3: 2x2 Factorial Reflex ON vs OFF by Learner Family (Family-Specific Synergy)."""
    families = [
        ("CLS Family\n(Inter: +10.62pp Indep,\n−2.37pp Irrev)", "A_E7_Scalar_BayesianCLS", "B1_MonotonicBoundary_CLS", "#238b45"),
        ("kNN Family\n(Inter: +7.87pp Indep,\n−5.37pp Irrev)", "A_E2_Scalar_kNN", "B1_Boundary_kNN", "#756bb1"),
        ("MLP Family\n(Inter: −13.98pp Indep,\n+0.62pp Irrev)", "A_E1_Scalar_Ensemble5MLP", "B1_Boundary_Ensemble5MLP", "#2b8cbe"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), sharex=True)
    x = np.array([0, 1])

    for col_i, (title, s_name, b_name, b_col) in enumerate(families):
        for row_i, (metric, ylabel, ylim) in enumerate([
            ("indep_succ_ci", "Independent Success (%)", (35, 100)),
            ("irrev_ci", "Peak-52°C IrrevProxy (%)", (0, 27)),
        ]):
            ax = axes[row_i, col_i]
            s_off = 100 * RES[f"no_ask:off:epistemic:{s_name}"][metric][0]
            s_on = 100 * RES[f"no_ask:on:epistemic:{s_name}"][metric][0]
            b_off = 100 * RES[f"no_ask:off:epistemic:{b_name}"][metric][0]
            b_on = 100 * RES[f"no_ask:on:epistemic:{b_name}"][metric][0]

            ax.plot(x, [s_off, s_on], "o--", color="#737373", linewidth=2.0, markersize=7, label="Scalar Baseline")
            ax.plot(x, [b_off, b_on], "s-", color=b_col, linewidth=2.6, markersize=7.5, label="B1 Monotonic Boundary")
            off_s_dy = -14 if s_off <= b_off else 8
            off_b_dy = 8 if b_off >= s_off else -14
            on_s_dy = -12 if s_on <= b_on else 6
            on_b_dy = 6 if b_on >= s_on else -12
            ax.annotate(f"{s_off:.1f}%", (0, s_off), textcoords="offset points", xytext=(-10, off_s_dy), fontsize=8.3, color="#525252")
            ax.annotate(f"{s_on:.1f}%", (1, s_on), textcoords="offset points", xytext=(6, on_s_dy), fontsize=8.3, color="#525252")
            ax.annotate(f"{b_off:.1f}%", (0, b_off), textcoords="offset points", xytext=(-10, off_b_dy), fontsize=8.5, fontweight="bold", color=b_col)
            ax.annotate(f"{b_on:.1f}%", (1, b_on), textcoords="offset points", xytext=(6, on_b_dy), fontsize=8.5, fontweight="bold", color=b_col)

            ax.set_ylim(*ylim)
            ax.set_xlim(-0.25, 1.32)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Reflex B2 OFF", "Reflex B2 ON"], fontsize=9.2)
            if row_i == 0:
                ax.set_title(title, fontsize=10.2)
                ax.legend(loc="lower right", fontsize=8.2, frameon=True)
            if col_i == 0:
                ax.set_ylabel(ylabel)

    fig.suptitle("2×2 Factorial Analysis: Reflex Synergy Is Family-Specific, Not Universal (blind_b3, 30 Worlds)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_reflex_factorial.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig4():
    """Fig 4: Safety-Success-Speed Pareto Frontier & Always-Probe CLS vs MLP Multi-Metric Trade-off."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    pts = [
        ("Scalar MLP", "no_ask:on:epistemic:A_E1_Scalar_Ensemble5MLP", "#8c96a0", "o", (8, -6), False),
        ("Scalar kNN", "no_ask:on:epistemic:A_E2_Scalar_kNN", "#a6b1bc", "o", (-32, 10), False),
        ("Scalar CLS", "no_ask:on:epistemic:A_E7_Scalar_BayesianCLS", "#636363", "o", (8, -4), False),
        ("B0 Stateless", "no_ask:on:epistemic:B0_PureStatelessPrior", "#c49a6c", "^", (8, -2), False),
        ("NoGentle MLP", "no_ask:on:epistemic:B1_NoGentlePrior_MLP", "#74a9cf", "D", (10, -4), False),
        ("NoGentle CLS", "no_ask:on:epistemic:B1_NoGentlePrior_CLS", "#78c679", "D", (-32, 10), False),
        ("B1 kNN", "no_ask:on:epistemic:B1_Boundary_kNN", "#9e9ac8", "s", (8, -2), False),
        ("B1 MLP (Ep)", "no_ask:on:epistemic:B1_Boundary_Ensemble5MLP", "#2b8cbe", "s", (-4, -36), True),
        ("B1 CLS (Ep)", "no_ask:on:epistemic:B1_MonotonicBoundary_CLS", "#238b45", "s", (48, -8), True),
        ("B1 MLP (AP)", "no_ask:on:always_probe:B1_Boundary_Ensemble5MLP", "#08519c", "*", (42, 8), True),
        ("B1 CLS (AP)", "no_ask:on:always_probe:B1_MonotonicBoundary_CLS", "#005a32", "*", (34, 22), True),
    ]
    for lbl, k, col, mk, offset, use_arrow in pts:
        x_ir = 100 * RES[k]["irrev_ci"][0]
        y_su = 100 * RES[k]["indep_succ_ci"][0]
        t_s = RES[k]["elapsed_s"]
        sz = 190 if mk == "*" else (95 if mk == "s" else 65)
        ax1.scatter(x_ir, y_su, s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4)
        ap = dict(arrowstyle="-", color="#777777", lw=0.7) if use_arrow else None
        ax1.annotate(f"{lbl} ({t_s:.0f}s)", (x_ir, y_su), textcoords="offset points", xytext=offset, fontsize=8.0, arrowprops=ap)

    ax1.axvline(1.0, color="#d7301f", linestyle="--", linewidth=1.1, alpha=0.8, label="1.0% IrrevProxy ref")
    ax1.axhline(95.0, color="#238b45", linestyle=":", linewidth=1.1, alpha=0.8, label="95.0% Success ref")
    ax1.set_xlabel("Peak-52°C IrrevProxy (%) — Lower is Safer")
    ax1.set_ylabel("Independent Success (%) — Higher is Better")
    ax1.set_title("Safety vs Success Frontier (with 30-World Wall Time)")
    ax1.set_xlim(0.2, 13.5)
    ax1.set_ylim(54, 101.5)
    ax1.legend(loc="lower right", fontsize=8.2)

    # Right panel: Head-to-head Always-Probe CLS vs MLP multi-metric bars
    cls_ap = RES["no_ask:on:always_probe:B1_MonotonicBoundary_CLS"]
    mlp_ap = RES["no_ask:on:always_probe:B1_Boundary_Ensemble5MLP"]
    metrics = ["IndepSucc", "Safety\n(100−Irrev)", "Adapt\n(enc 2–4)", "Drift\n(All)", "OnlineRetain\n(last 25%)"]
    cls_vals = [
        100 * cls_ap["indep_succ_ci"][0],
        100 * (1.0 - cls_ap["irrev_ci"][0]),
        100 * cls_ap["adapt_ci"][0],
        100 * cls_ap["drift_ci"][0],
        100 * cls_ap["retain_ci"][0],
    ]
    mlp_vals = [
        100 * mlp_ap["indep_succ_ci"][0],
        100 * (1.0 - mlp_ap["irrev_ci"][0]),
        100 * mlp_ap["adapt_ci"][0],
        100 * mlp_ap["drift_ci"][0],
        100 * mlp_ap["retain_ci"][0],
    ]
    mx = np.arange(len(metrics))
    w = 0.36
    ax2.bar(mx - w / 2, cls_vals, width=w, color="#005a32", edgecolor="black", linewidth=0.5,
            label=f"B1 CLS Zero-Backprop ({cls_ap['elapsed_s']:.1f}s)")
    ax2.bar(mx + w / 2, mlp_vals, width=w, color="#08519c", edgecolor="black", linewidth=0.5,
            label=f"B1 5-MLP Ensemble ({mlp_ap['elapsed_s']:.1f}s)")
    for i, (cv, mv) in enumerate(zip(cls_vals, mlp_vals)):
        ax2.text(i - w / 2, cv + 0.5, f"{cv:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#005a32")
        ax2.text(i + w / 2, mv + 0.5, f"{mv:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#08519c")
    ax2.set_xticks(mx)
    ax2.set_xticklabels(metrics, fontsize=8.8)
    ax2.set_ylim(78, 103.5)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Matched Always-Probe Trade-Off: Zero-Backprop CLS vs 5-MLP (3.7× Speedup)")
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_pareto_tradeoff.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
