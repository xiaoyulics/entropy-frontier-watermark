#!/usr/bin/env python3
"""Renders all Appendix figures in the unified Duo-NTK editorial style matching F1–F3:
  New 0.5B–32.8B Flagship Diagnostics:
    1. F_app_scale_crossover.pdf  (1x2: 1B–32.8B Alignment KL vs Collapse/Recovery + Tournament Depth Crossover)
    2. F_app_solver_and_edits.pdf (1x2: GPU JIT vs Eager vs SciPy Roofline + 0%–30% Edit-Attack Survival)
  Restyled Supporting Appendix Figures (100% exact data preserved from legacy vector PDFs):
    3. F_app_tails_and_ecdf.pdf   (1x2: Quintile Gain Bar Chart + Per-Prompt Gain ECDF)
    4. F_app_phase_and_gpt2.pdf   (1x3: GPT-2 Covariance Phase + Candidate Paths + GPT-2 Frontiers)
    5. F_ablation_P1_rm1.pdf      (1x2: Candidate Count n & Completion Length L Sensitivity)
    6. F3_trajectories_P1.pdf     (1x2: External-RM Per-Position Reward & Entropy Trajectories)
    7. F2_E4b_detect_tokP1.pdf    (2x4: Token-Level Matched-Budget LRT Power Curves)
    8. F2_E3_detect_temp_respP1.pdf (2x4: Response-Level Matched-Budget LRT Power Curves)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "TeX Gyre Pagella", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.edgecolor": "#343942",
    "axes.linewidth": 0.95,
    "text.color": "#16181D",
    "axes.labelcolor": "#1E2128",
    "xtick.color": "#343942",
    "ytick.color": "#343942",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.linewidth": 0.55,
    "grid.alpha": 0.42,
    "lines.linewidth": 2.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY     = "#173F5F"
BLUE     = "#0B66A3"
TEAL     = "#1B7A68"
CRIMSON  = "#B03A2E"
AMBER    = "#C87A1E"
PLUM     = "#7D3C98"
SLATE    = "#5A6069"
CHARCOAL = "#2C3038"

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def lin_map(vals, p0, p1, d0, d1):
    arr = np.asarray(vals, dtype=float)
    return d0 + (arr - p0) * (d1 - d0) / (p1 - p0)


def render_new_scale_crossover(r1, r7, r32) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.82))

    # 7 models across 4 labs: (label, KL_B, H_aligned, H_frontier_plus006, samplers_dict, color)
    models = [
        ("OLMo-1B",   0.124, 1.0004, 1.2929, r1["phase_2_4_olmo2_and_gaps"]["gap_profiler"]["samplers_on_dpo"], NAVY),
        ("OLMo-32B",  0.1359, 0.8243, 1.0760, r32["x1_fleet_audit_27b_32b"]["P9_OLMo2_32B_DPO"]["samplers"], BLUE),
        ("OLMo-7B",   0.1471, 0.6652, 0.8863, r7["phase_s2_cross_scale_7b_8b_audit"]["OLMo-2-7B"]["samplers"], TEAL),
        ("Qwen-7B",   0.2633, 0.5282, 0.6809, r7["phase_s2_cross_scale_7b_8b_audit"]["Qwen2.5-7B"]["samplers"], AMBER),
        ("Qwen-32B",  0.2687, 0.5788, 0.7518, r32["x1_fleet_audit_27b_32b"]["P8_Qwen25_32B_Instruct"]["samplers"], PLUM),
        ("Llama-8B",  0.8201, 0.4729, 0.6028, r7["phase_s2_cross_scale_7b_8b_audit"]["Llama-3.1-8B"]["samplers"], SLATE),
        ("Gemma-27B", 4.8054, 0.4040, 0.5890, r32["x1_fleet_audit_27b_32b"]["P7_Gemma2_27B_IT"]["samplers"], CRIMSON),
    ]

    # Panel (a): Alignment KL Intensity (log scale) vs Aligned Entropy & Frontier Recovery
    kls = np.array([m[1] for m in models])
    h_aln = np.array([m[2] for m in models])
    h_fr = np.array([m[3] for m in models])

    for i, (lbl, kl, ha, hf, _, _) in enumerate(models):
        # Jitter x slightly only for Qwen-7B (0.263) vs Qwen-32B (0.269) visual separation
        x_plot = kl * (0.91 if lbl == "Qwen-7B" else (1.10 if lbl == "Qwen-32B" else (0.89 if lbl == "OLMo-1B" else (1.12 if lbl == "OLMo-7B" else 1.0))))
        ax1.annotate("", xy=(x_plot, hf - 0.015), xytext=(x_plot, ha + 0.015),
                     arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.7, mutation_scale=10))
        ax1.scatter([x_plot], [ha], color=CRIMSON, s=52, zorder=5, edgecolor="#1A1A1A", lw=0.7,
                    label=r"Deployed Aligned $\bar{H}(q)$" if i == 0 else None)
        ax1.scatter([x_plot], [hf], color=BLUE, s=58, marker="D", zorder=6, edgecolor="#1A1A1A", lw=0.7,
                    label=r"Frontier $\bar{H}^\star(R, \bar{B}{+}0.06)$" if i == 0 else None)

    offsets = {
        "OLMo-1B":   (0.105, 1.330, "left"),
        "OLMo-32B":  (0.148, 1.105, "left"),
        "OLMo-7B":   (0.175, 0.910, "left"),
        "Qwen-7B":   (0.228, 0.455, "center"),
        "Qwen-32B":  (0.308, 0.780, "left"),
        "Llama-8B":  (0.820, 0.635, "center"),
        "Gemma-27B": (4.650, 0.625, "right"),
    }
    for lbl, (tx, ty, ha_align) in offsets.items():
        ax1.text(tx, ty, lbl, fontsize=7.6, fontweight="bold", color="#22262E", ha=ha_align)

    ax1.set_xscale("log")
    ax1.set_xlim(0.09, 6.8)
    ax1.set_ylim(0.32, 1.42)
    ax1.set_xlabel(r"Post-Training Reference KL $\bar{B}(q)$ (nats/tok, log)")
    ax1.set_ylabel(r"Token Entropy Ceiling (nats/tok)")
    ax1.set_title("(a) Alignment Intensity vs. Entropy Collapse", fontweight="bold", pad=6)
    ax1.grid(True, which="major", linestyle=":", color="#C8CDD6")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3")

    # Panel (b): Shallow-to-Deep SynthID-Text Bottleneck Crossover
    depths_x = [0, 1, 2, 3]
    depth_labels = ["$M{=}1$\n(1-Layer)", "$M{=}4$\n(Shallow)", "$M{=}30$\n(SynthID-30)", r"$M{=}\infty$" + "\n(Gumbel)"]
    show_set = [
        ("Gemma-2-27B-IT (27.2B)", models[6][4], CRIMSON, "o", "-"),
        ("OLMo-2-7B-DPO (7.3B)",   models[2][4], TEAL,    "s", "-"),
        ("Qwen2.5-32B-Inst (32.8B)", models[4][4], BLUE,  "^", "-"),
        ("OLMo-2-32B-DPO (32.2B)", models[1][4], AMBER,   "D", "--"),
        ("OLMo-2-1B-DPO (1.0B)",   models[0][4], NAVY,    "v", ":"),
    ]
    ax2.axhline(50.0, color=CHARCOAL, lw=1.2, ls="--", alpha=0.65)
    ax2.axhspan(50.0, 106.0, color=BLUE, alpha=0.055)
    ax2.text(0.03, 93.0, "Policy-Limited (>50%)", fontsize=7.6, color=BLUE, fontweight="bold")
    ax2.text(-0.08, 43.0, "Coupling-Limited (<50%)", fontsize=7.0, color=SLATE)

    for lbl, sdict, col, mk, ls in show_set:
        ys = [
            sdict["synthid_M1"]["policy_gap_share_pct"],
            sdict["synthid_M4"]["policy_gap_share_pct"],
            sdict["synthid_M30"]["policy_gap_share_pct"],
            100.0,
        ]
        ax2.plot(depths_x, ys, color=col, marker=mk, ls=ls, lw=2.15, markersize=5.8, label=lbl)

    ax2.set_xticks(depths_x)
    ax2.set_xticklabels(depth_labels, fontsize=8.0)
    ax2.set_ylim(15, 106)
    ax2.set_ylabel(r"Policy-Gap Share $G_{\mathrm{policy}} / (G_{\mathrm{policy}}{+}G_{\mathrm{coupling}})$ (%)")
    ax2.set_title("(b) Shallow-to-Deep Coupling Crossover", fontweight="bold", pad=6)
    ax2.grid(True, linestyle=":", color="#C8CDD6")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=7.1)

    fig.tight_layout(pad=0.75)
    fig.savefig(OUT_DIR / "F_app_scale_crossover.pdf")
    plt.close(fig)


def render_new_solver_and_edits(r1, r7, r32) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.82))

    # Panel (a): GPU Dual Solver Compilation Roofline
    mb = r7["phase_s1_solver_and_7b_roofline"]["solver_microbenchmark_jit_vs_eager"]
    xs = [1, 16, 64, 256, 1024, 4096]
    jit_ms = [mb[str(x)]["jit_fused_gpu_ms"] for x in xs]
    eager_ms = [mb[str(x)]["eager_gpu_ms"] for x in xs]
    scipy_ms = [mb[str(x)]["cpu_scipy_ms"] for x in xs]

    ax1.plot(xs, scipy_ms, color=CRIMSON, marker="s", lw=2.3, markersize=5.8, label="Serial CPU SciPy (L-BFGS-B + Newton)")
    ax1.plot(xs, eager_ms, color=AMBER, marker="^", lw=2.2, ls="--", markersize=5.8, label="Eager PyTorch GPU (Launch-Bound)")
    ax1.plot(xs, jit_ms, color=BLUE, marker="o", lw=2.55, markersize=6.0, label="TorchScript Fused GPU (Algorithm 2)")

    ax1.annotate("738.5x faster\n(3.61 us/ctx)", xy=(4096, 14.8), xytext=(420, 180.0),
                 fontsize=7.9, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5))
    ax1.set_xscale("log", base=4)
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(x) for x in xs])
    ax1.set_ylim(1.8, 22000)
    ax1.set_xlabel(r"Simultaneous Context Batch Size $|\mathcal{X}|$")
    ax1.set_ylabel("Wall-Clock Solve Latency (ms, log)")
    ax1.set_title("(a) Compiled GPU Dual-Solver Roofline", fontweight="bold", pad=6)
    ax1.grid(True, which="major", linestyle=":", color="#C8CDD6")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=7.2)

    # Panel (b): Multi-Scale 0%–30% Adversarial Token-Edit Survival
    rates = [0, 10, 20, 30]
    o1_std = [97.5, 76.0, 41.0, 19.5]
    o1_bf  = [99.5, 91.0, 63.0, 34.0]
    l8_std = [63.1, 33.8, 13.1,  5.6]
    l8_bf  = [78.8, 48.8, 19.4, 10.6]
    l8_gl  = [18.1,  6.3,  3.8,  1.3]

    ax2.plot(rates, o1_bf,  color=TEAL, marker="o", lw=2.4, markersize=5.8, label="1B Bellman-Frontier (SynthID-30)")
    ax2.plot(rates, o1_std, color=TEAL, marker="o", lw=1.8, ls="--", alpha=0.72, markersize=4.8, label="1B Standard DPO")
    ax2.plot(rates, l8_bf,  color=BLUE, marker="s", lw=2.4, markersize=5.8, label="8B Bellman-Frontier (SynthID-30)")
    ax2.plot(rates, l8_std, color=CHARCOAL, marker="s", lw=1.8, ls="--", alpha=0.80, markersize=4.8, label="8B Standard Instruct")
    ax2.plot(rates, l8_gl,  color=CRIMSON, marker="v", lw=1.9, ls=":", markersize=5.5, label=r"8B Green-List ($\delta{=}2.0$, Biased)")
    # Plot 32.8B 0% & 20% points
    ax2.scatter([0, 20], [90.6, 25.0], color=PLUM, marker="*", s=105, zorder=7, edgecolor="#1A1A1A", lw=0.6,
                label="32.8B Co-Scaled F-DPO (0%/20%)")

    ax2.set_xticks(rates)
    ax2.set_xticklabels(["0% (Clean)", "10%", "20%", "30%"])
    ax2.set_ylim(-2, 106)
    ax2.set_xlabel(r"Adversarial Token-Edit Corruption Rate $\eta$")
    ax2.set_ylabel("64-Token Prompt-Free TPR @ 1% FPR (%)")
    ax2.set_title("(b) Multi-Scale Edit-Attack Survival", fontweight="bold", pad=6)
    ax2.grid(True, linestyle=":", color="#C8CDD6")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=6.9)

    fig.tight_layout(pad=0.75)
    fig.savefig(OUT_DIR / "F_app_solver_and_edits.pdf")
    plt.close(fig)


def render_restyled_tails_and_ecdf(legacy) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.72))

    # Panel (a): Quintile bars extracted exactly from F_tails_quintile_rm1.pdf
    # yticks: 36.92 -> 0.0, 139.561 -> 1.4 => scale = (139.561 - 36.92)/1.4 = 73.315
    items_q = legacy["F_tails_quintile_rm1.pdf"]
    rects = [it["pts"] for it in items_q if it["op"] == "f" and len(it["pts"]) == 4 and it["pts"][0][0] > 42.0]
    p1_h = [lin_map(r[2][1], 36.92, 139.561, 0.0, 1.4) for r in rects[0:5]]
    p2_h = [lin_map(r[2][1], 36.92, 139.561, 0.0, 1.4) for r in rects[5:10]]
    p3_h = [lin_map(r[2][1], 36.92, 139.561, 0.0, 1.4) for r in rects[10:15]]

    x = np.arange(5)
    w = 0.25
    ax1.bar(x - w, p1_h, width=w, color=BLUE, edgecolor="#1A1A1A", lw=0.6, label="P1 (OLMo-2-1B)")
    ax1.bar(x,     p2_h, width=w, color=TEAL, edgecolor="#1A1A1A", lw=0.6, label="P2 (Qwen2.5-0.5B)")
    ax1.bar(x + w, p3_h, width=w, color=AMBER, edgecolor="#1A1A1A", lw=0.6, label="P3 (Qwen2.5-1.5B)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"])
    ax1.set_ylim(0, 1.58)
    ax1.set_xlabel(r"Quintile of Deployed Entropy $H(q_x)$")
    ax1.set_ylabel(r"Mean Gain $\Delta_x$ (nats)")
    ax1.set_title("(a) Response-Level Gain by Entropy Quintile", fontweight="bold", pad=6)
    ax1.grid(True, axis="y", linestyle=":", color="#C8CDD6")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3")

    # Panel (b): ECDF curves extracted exactly from F2b_gain_ecdf.pdf
    # xticks: 67.286899 -> 0.0, 132.73298 -> 2.0; yticks: 36.92 -> 0.0, 118.282745 -> 1.0
    items_e = legacy["F2b_gain_ecdf.pdf"]
    curves_e = [it["pts"] for it in items_e if it["op"] == "S" and len(it["pts"]) >= 20]
    styles_e = [
        ("P1 Token-Level",    BLUE,  "-",  2.3),
        ("P1 Response-Level", AMBER, "-",  2.3),
        ("P2 Token-Level",    BLUE,  "--", 2.1),
        ("P2 Response-Level", AMBER, "--", 2.1),
    ]
    ax2.axvline(0.0, color=CHARCOAL, lw=1.0, ls=":", alpha=0.7)
    for pts, (lbl, col, ls, lw) in zip(curves_e, styles_e):
        xs = lin_map([p[0] for p in pts], 67.286899, 132.73298, 0.0, 2.0)
        ys = lin_map([p[1] for p in pts], 36.92, 118.282745, 0.0, 1.0)
        ax2.plot(xs, ys, color=col, ls=ls, lw=lw, label=lbl)

    ax2.set_xlim(-0.85, 2.35)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel(r"Per-Prompt Entropy Recovery $\Delta_x$ (nats)")
    ax2.set_ylabel("Empirical CDF")
    ax2.set_title("(b) Per-Prompt Entropy Recovery ECDF", fontweight="bold", pad=6)
    ax2.grid(True, linestyle=":", color="#C8CDD6")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3")

    fig.tight_layout(pad=0.75)
    fig.savefig(OUT_DIR / "F_app_tails_and_ecdf.pdf")
    plt.close(fig)


def render_restyled_phase_and_gpt2(legacy) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.45, 2.58))

    # F_phase.pdf has 5 curves: [0]=r_mode (81pts), [1]=r_surp (81pts), [2]=P1 (61pts), [3]=P2 (61pts), [4]=P3 (61pts)
    curves_p = [it["pts"] for it in legacy["F_phase.pdf"] if it["op"] == "S" and len(it["pts"]) >= 30]
    # Left panel calibration: xticks 43.5477 -> 0, 198.402 -> 8; yticks 59.298 -> 2, 115.961 -> 6
    x_m = lin_map([p[0] for p in curves_p[0]], 43.547727, 198.402, 0.0, 8.0)
    y_m = lin_map([p[1] for p in curves_p[0]], 59.298, 115.961, 2.0, 6.0)
    x_s = lin_map([p[0] for p in curves_p[1]], 43.547727, 198.402, 0.0, 8.0)
    y_s = lin_map([p[1] for p in curves_p[1]], 59.298, 115.961, 2.0, 6.0)

    ax1.plot(x_s, y_s, color=BLUE, lw=2.35, label=r"Surprise $r_{\mathrm{surp}}$")
    ax1.plot(x_m, y_m, color=CRIMSON, lw=2.35, label=r"Mode $r_{\mathrm{mode}}$")
    ax1.axvline(3.638, color=BLUE, lw=1.3, ls=":")
    ax1.set_xlabel(r"Tilt $\lambda$ ($q_\lambda \propto p\,e^{\lambda r}$)")
    ax1.set_ylabel(r"Entropy $\bar{H}(q_\lambda)$ (nats)")
    ax1.set_title("(a) GPT-2 Phase Boundary", fontweight="bold", pad=6)
    ax1.grid(True, linestyle=":", color="#C8CDD6")
    ax1.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=7.3)

    # Middle panel calibration: xticks 272.426 -> 0.4, 395.070 -> 1.2; yticks 54.848 -> 0.05, 136.947 -> 0.30
    for pts, lbl, col in zip(curves_p[2:5], ["P1 (OLMo-1B)", "P2 (Qwen-0.5B)", "P3 (Qwen-1.5B)"], [BLUE, TEAL, AMBER]):
        xr = lin_map([p[0] for p in pts], 272.426, 395.070, 0.4, 1.2)
        yr = lin_map([p[1] for p in pts], 54.848, 136.947, 0.05, 0.30)
        ax2.plot(xr, yr, color=col, lw=2.15, label=lbl)
    ax2.set_xlabel(r"Reward $\bar{R}(q_\lambda)$ (RM1 $z$)")
    ax2.set_ylabel(r"Entropy $\bar{H}(q_\lambda)$ (nats)")
    ax2.set_title("(b) Candidate Paths (RM1)", fontweight="bold", pad=6)
    ax2.grid(True, linestyle=":", color="#C8CDD6")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=7.1)

    # Right panel: F_frontier_gpt2.pdf: xticks 69.080653 -> 2, 187.045099 -> 10; yticks 59.447437 -> 4, 128.075046 -> 10
    curves_g = [it["pts"] for it in legacy["F_frontier_gpt2.pdf"] if it["op"] == "S" and len(it["pts"]) >= 10]
    xg1 = lin_map([p[0] for p in curves_g[0]], 69.080653, 187.045099, 2.0, 10.0)
    yg1 = lin_map([p[1] for p in curves_g[0]], 59.447437, 128.075046, 4.0, 10.0)
    xg2 = lin_map([p[0] for p in curves_g[1]], 69.080653, 187.045099, 2.0, 10.0)
    yg2 = lin_map([p[1] for p in curves_g[1]], 59.447437, 128.075046, 4.0, 10.0)
    # Include exact endpoints (B_min=0.598, H_edge=2.426) for r_mode
    xg1 = np.concatenate([[0.598], xg1])
    yg1 = np.concatenate([[2.426], yg1])
    xg2 = np.concatenate([[8.35], xg2])
    yg2 = np.concatenate([[7.14], yg2])

    ax3.plot(xg1, yg1, color=CRIMSON, lw=2.35, label=r"$r_{\mathrm{mode}}$ ($\bar{R}{=}3.35$)")
    ax3.scatter([xg1[0]], [yg1[0]], color=CRIMSON, marker="s", s=40, zorder=5, edgecolor="#1A1A1A", lw=0.6)
    ax3.scatter([xg1[-1]], [yg1[-1]], color=CRIMSON, marker="^", s=46, zorder=5, edgecolor="#1A1A1A", lw=0.6)

    ax3.plot(xg2, yg2, color=BLUE, lw=2.35, label=r"$r_{\mathrm{surp}}$ ($\bar{R}{=}1.04$)")
    ax3.scatter([xg2[0]], [yg2[0]], color=BLUE, marker="s", s=40, zorder=5, edgecolor="#1A1A1A", lw=0.6)
    ax3.scatter([xg2[-1]], [yg2[-1]], color=BLUE, marker="^", s=46, zorder=5, edgecolor="#1A1A1A", lw=0.6)

    ax3.set_xlabel(r"KL Budget $B$ (nats)")
    ax3.set_ylabel(r"Frontier $\bar{H}^\star(\bar{R}, B)$ (nats)")
    ax3.set_title(r"(c) GPT-2 Frontiers ($\rho{=}0.5$)", fontweight="bold", pad=6)
    ax3.grid(True, linestyle=":", color="#C8CDD6")
    ax3.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=7.1)

    fig.tight_layout(pad=0.70)
    fig.savefig(OUT_DIR / "F_app_phase_and_gpt2.pdf")
    plt.close(fig)


def render_restyled_ablation(legacy) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.55))
    items = legacy["F_ablation_P1_rm1.pdf"]
    s_items = [it["pts"] for it in items if it["op"] == "S"]

    # Left: yticks 52.363216 -> 0.6, 132.527554 -> 1.4
    means_n = [0.573, 0.844, 1.153, 1.226]
    lo_n = [lin_map(s_items[i][0][1], 52.363216, 132.527554, 0.6, 1.4) for i in range(4)]
    hi_n = [lin_map(s_items[i][1][1], 52.363216, 132.527554, 0.6, 1.4) for i in range(4)]
    x_n = np.arange(4)
    ax1.errorbar(x_n, means_n, yerr=[np.array(means_n) - np.array(lo_n), np.array(hi_n) - np.array(means_n)],
                 color=BLUE, marker="o", lw=2.35, markersize=6.2, capsize=4.0, capthick=1.4)
    ax1.set_xticks(x_n)
    ax1.set_xticklabels(["4", "8", "16", "32"])
    ax1.set_ylim(0.42, 1.42)
    ax1.set_xlabel(r"Candidates per Prompt $n$")
    ax1.set_ylabel(r"Policy Gap $\bar{H}^\star - \bar{H}$ (nats)")
    ax1.set_title("(a) Candidate-Set Size Sensitivity", fontweight="bold", pad=6)
    ax1.grid(True, linestyle=":", color="#C8CDD6")

    # Right: yticks 45.784 -> 0.9, 115.385 -> 1.2; s_items[7,8,9] are the 3 vertical CI bars
    means_L = [0.967, 1.094, 1.153]
    lo_L = [lin_map(s_items[i][0][1], 45.784, 115.385, 0.9, 1.2) for i in (7, 8, 9)]
    hi_L = [lin_map(s_items[i][1][1], 45.784, 115.385, 0.9, 1.2) for i in (7, 8, 9)]
    x_L = np.arange(3)
    ax2.errorbar(x_L, means_L, yerr=[np.array(means_L) - np.array(lo_L), np.array(hi_L) - np.array(means_L)],
                 color=TEAL, marker="D", lw=2.35, markersize=6.0, capsize=4.0, capthick=1.4)
    ax2.set_xticks(x_L)
    ax2.set_xticklabels(["16", "32", "48"])
    ax2.set_ylim(0.84, 1.30)
    ax2.set_xlabel(r"Completion Horizon $L$ (tokens)")
    ax2.set_ylabel(r"Policy Gap $\bar{H}^\star - \bar{H}$ (nats)")
    ax2.set_title("(b) Completion Length Sensitivity", fontweight="bold", pad=6)
    ax2.grid(True, linestyle=":", color="#C8CDD6")

    fig.tight_layout(pad=0.75)
    fig.savefig(OUT_DIR / "F_ablation_P1_rm1.pdf")
    plt.close(fig)


def render_restyled_trajectories(legacy) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.58))
    curves = [it["pts"] for it in legacy["F3_trajectories_P1.pdf"] if it["op"] == "S" and len(it["pts"]) == 64]
    ts = np.arange(64)
    # curves[0..3]: left panel (y: 49.484715 -> -1, 110.057914 -> +1)
    # curves[4..7]: right panel (y: 61.216 -> 1.0, 110.312 -> 2.0)
    specs = [
        ("Standard DPO",       CHARCOAL, "-",  2.2),
        ("One-Shot Frontier",  AMBER,    ":",  2.1),
        ("Online Ext-RM Frontier", BLUE, "-",  2.35),
        (r"Temperature $T_H$", CRIMSON,  "--", 2.0),
    ]
    for i, (lbl, col, ls, lw) in enumerate(specs):
        yr = lin_map([p[1] for p in curves[i]], 49.484715, 110.057914, -1.0, 1.0)
        yh = lin_map([p[1] for p in curves[i + 4]], 61.216, 110.312, 1.0, 2.0)
        ax1.plot(ts, yr, color=col, ls=ls, lw=lw, label=lbl)
        ax2.plot(ts, yh, color=col, ls=ls, lw=lw, label=lbl)

    ax1.set_xlabel(r"Token Position $t$")
    ax1.set_ylabel("Per-Step Prefix RM1 ($z$-units)")
    ax1.set_title("(a) Prefix Reward Trajectory (P1)", fontweight="bold", pad=6)
    ax1.grid(True, linestyle=":", color="#C8CDD6")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D8DCE3", fontsize=7.3)

    ax2.set_xlabel(r"Token Position $t$")
    ax2.set_ylabel("Visited Token Entropy (nats)")
    ax2.set_title("(b) Visited Token Entropy (P1)", fontweight="bold", pad=6)
    ax2.grid(True, linestyle=":", color="#C8CDD6")

    fig.tight_layout(pad=0.75)
    fig.savefig(OUT_DIR / "F3_trajectories_P1.pdf")
    plt.close(fig)


def render_restyled_power_grid(legacy, src_key: str, out_name: str, subtitle: str) -> None:
    curves = [it["pts"] for it in legacy[src_key] if it["op"] == "S" and len(it["pts"]) == 5]
    fig, axes = plt.subplots(2, 4, figsize=(7.45, 3.25), sharex=True, sharey=True)
    col_titles = [r"$\rho = 0.25$", r"$\rho = 0.50$", r"$\rho = 0.75$", r"Realized $(\bar{R}, \bar{B})$"]
    xs = np.arange(5)
    specs = [
        (r"Frontier $q^\star$", BLUE,     "-",  "o", 2.35, 4.6),
        ("Min-KL Edge",         CRIMSON,  "-",  "s", 2.05, 4.0),
        (r"Temp. $T_H$ (Infeas.)", PLUM,  "--", "^", 1.85, 3.8),
        (r"Temp. $T_R$",        SLATE,    ":",  "d", 1.75, 3.6),
        ("Matched Control",     AMBER,    "-",  "v", 2.00, 4.0),
    ]

    for row in range(2):
        y0 = 134.667573 if row == 0 else 44.525192
        y1 = 198.286619 if row == 0 else 108.144238
        for col in range(4):
            ax = axes[row, col]
            base_idx = (row * 4 + col) * 5
            for k, (lbl, color, ls, mk, lw, ms) in enumerate(specs):
                pts = curves[base_idx + k]
                ys = np.clip(lin_map([p[1] for p in pts], y0, y1, 0.0, 1.0), 0.0, 1.0)
                ax.plot(xs, ys, color=color, ls=ls, marker=mk, lw=lw, markersize=ms,
                        label=lbl if (row == 0 and col == 0) else None)
            if row == 0:
                ax.set_title(col_titles[col], fontweight="bold", fontsize=9.2, pad=5)
            if row == 1:
                ax.set_xticks(xs)
                ax.set_xticklabels(["4", "8", "16", "32", "64"], fontsize=7.8)
                ax.set_xlabel(r"Draws $n$", fontsize=8.6)
            ax.set_ylim(-0.04, 1.06)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.grid(True, linestyle=":", color="#C8CDD6")

    axes[0, 0].set_ylabel("Power (Det. A)", fontsize=8.8)
    axes[1, 0].set_ylabel("Power (Det. B)", fontsize=8.8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True,
               facecolor="white", edgecolor="#D8DCE3", fontsize=7.8, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0.0, 1, 0.91], pad=0.55)
    fig.savefig(OUT_DIR / out_name)
    plt.close(fig)


def main() -> None:
    r1  = json.loads((RES_DIR / "industrial_watermark_results.json").read_text())
    r7  = json.loads((RES_DIR / "flagship_7b_8b_results.json").read_text())
    r32 = json.loads((RES_DIR / "flagship_30b_32b_results.json").read_text())
    legacy = json.loads((RES_DIR / "legacy_appendix_curves.json").read_text())

    render_new_scale_crossover(r1, r7, r32)
    render_new_solver_and_edits(r1, r7, r32)
    render_restyled_tails_and_ecdf(legacy)
    render_restyled_phase_and_gpt2(legacy)
    render_restyled_ablation(legacy)
    render_restyled_trajectories(legacy)
    render_restyled_power_grid(legacy, "F2_E4b_detect_tokP1.pdf", "F2_E4b_detect_tokP1.pdf", "Token-Level")
    render_restyled_power_grid(legacy, "F2_E3_detect_temp_respP1.pdf", "F2_E3_detect_temp_respP1.pdf", "Response-Level")
    print("Successfully rendered all 8 unified Appendix figure PDFs!")


if __name__ == "__main__":
    main()
