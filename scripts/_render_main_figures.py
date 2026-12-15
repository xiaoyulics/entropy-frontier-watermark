#!/usr/bin/env python3
"""Renders high-readability 1x2 Duo-NTK-grade vector PDF figures integrating 0.5B–32.8B GPU results:
  1. F1_industrial_overview.pdf     (1x2: Frontier Geometry & Steep Start + 1.5B/7.6B/32.8B Quality-Detection Pareto)
  2. F2_audit_and_gaps.pdf          (1x2: 1B->32.8B Multi-Lab Entropy Collapse & G_pol Dominance + 1.5B-32.8B Native Serving Speed)
  3. F3_deployed_and_robustness.pdf (1x2: 1B/8B/32.8B Edit-Attack Survival + 7.6B & 32.8B Selective Reasoning Microscope)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Duo-NTK native-print-scale high-comfort editorial styling (thick strokes, open spines, large serif fonts)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "TeX Gyre Pagella", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.6,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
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
    "lines.linewidth": 2.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY    = "#173F5F"   # Deep Oxford Petrol
BLUE    = "#0B66A3"   # Frontier Blue
TEAL    = "#1B7A68"   # Mineral Verdigris
CRIMSON = "#B03A2E"   # Venetian Terracotta
AMBER   = "#C87A1E"   # Warm Mineral Ochre
PLUM    = "#8E44AD"   # Muted Plum
SLATE   = "#5A6069"   # Editorial Slate
CHARCOAL = "#2C3038"  # Baseline Charcoal


def compute_exact_3action_frontier():
    thetas = np.linspace(1.0, 0.0, 220)
    p = np.array([0.80, 0.15, 0.05])
    bs, hs = [], []
    for th in thetas:
        w = (3.0 ** th) / (1.0 + 3.0 ** th)
        q = np.array([0.20, 0.80 * w, 0.80 * (1.0 - w)])
        bs.append(float(np.sum(q * np.log(q / p))))
        hs.append(float(-np.sum(q * np.log(q))))
    return np.array(bs), np.array(hs)


def render_f1_overview(d15: Dict[str, Any], d78: Dict[str, Any], d32: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.82))

    # --- Panel (a): Frontier Geometry & Square-Root Steep Start ---
    bs, hs = compute_exact_3action_frontier()
    b_min, h_edge = bs[0], hs[0]
    b_sat, h_sat = bs[-1], hs[-1]
    b_ext = np.concatenate([bs, [1.015]])
    h_ext = np.concatenate([hs, [h_sat]])

    ax1.fill_between(b_ext, h_edge - 0.05, h_ext, color=BLUE, alpha=0.10)
    ax1.plot(b_ext, h_ext, color=BLUE, lw=2.65, label=r"Entropy Frontier $\bar{H}^\star(R, B)$")
    ax1.scatter([b_min], [h_edge], color=AMBER, s=72, zorder=6, edgecolor="#1a1a1a", linewidth=0.8,
                label=r"Alignment Edge ($\theta{=}1$: DPO/RLHF)")
    ax1.scatter([b_sat], [h_sat], color=TEAL, s=66, marker="D", zorder=6, edgecolor="#1a1a1a", linewidth=0.8,
                label=r"Max-Ent Saturation ($\theta{=}0$)")
    ax1.scatter([0.865], [0.922], color=CRIMSON, s=62, marker="s", zorder=6, edgecolor="#1a1a1a", linewidth=0.7,
                label=r"Best-of-$k$ ($G_{\mathrm{policy}}{>}0$)")

    # Exact frontier height at B = 0.865
    h_at_865 = float(np.interp(0.865, bs, hs))
    ax1.annotate("", xy=(0.865, h_at_865 - 0.002), xytext=(0.865, 0.928),
                 arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.75))
    ax1.text(0.868, 0.974, r"$G_{\mathrm{policy}}$", color=BLUE, fontsize=9.0, fontweight="bold")
    ax1.text(0.813, 1.053, "Infinite initial slope\n" + r"$\Delta H = \Theta(\sqrt{B - B_{\min}})$",
             fontsize=8.0, color="#151515", fontweight="bold")
    ax1.annotate("",
                 xy=(b_min - 0.0012, h_edge + 0.004), xytext=(0.820, 1.047),
                 arrowprops=dict(arrowstyle="->", color="#222222", lw=1.35, connectionstyle="arc3,rad=0.20"))

    ax1.set_xlim(0.806, 1.012)
    ax1.set_ylim(0.896, 1.098)
    ax1.set_xlabel(r"KL Budget from Reference $\bar{B}(q)$ (nats)")
    ax1.set_ylabel(r"Watermark Ceiling $\bar{H}(q)$ (nats)")
    ax1.set_title("(a) Frontier Geometry & Steep Start", fontweight="bold", pad=7)
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95,
               fontsize=7.1, borderpad=0.30, labelspacing=0.24, handlelength=1.35)

    # --- Panel (b): Multi-Scale 1.5B, 7.6B & 32.8B Quality–Detection Pareto ---
    q15 = d15["phase_3_qwen_frontier_dpo"]["qwen25_1.5b_evaluation"]
    q7 = d78["phase_s4_qwen25_7b_frontier_dpo"]["qwen25_7b_evaluation"]
    q32 = d32.get("x3_qwen25_32b_frontier_dpo", {}).get("qwen25_32b_evaluation", {})

    def plot_tier(q_dict: Dict[str, Any], gsm_key: str, prefix: str, y_jit: float = 0.0, is_32b: bool = False):
        cfg = [
            ("standard_dpo_theta1.0", CHARCOAL, "o", f"{prefix} Std. DPO"),
            ("frontier_dpo_theta0.65", BLUE, "*", f"{prefix} F-DPO"),
            ("frontier_dpo_coscaled_theta0.55" if "frontier_dpo_coscaled_theta0.55" in q_dict else "frontier_dpo_coscaled_theta0.60",
             TEAL, "P", f"{prefix} Co-Scaled"),
            ("naive_temp_1.40_on_dpo", CRIMSON, "v", f"{prefix} Temp 1.4"),
            ("greenlist_delta2.0_on_dpo", PLUM, "^", f"{prefix} Green-List"),
        ]
        xs_line, ys_line = [], []
        for k, col, mk, short_lbl in cfg:
            if k not in q_dict:
                continue
            it = q_dict[k]
            cw = it["chat_watermark"]
            sk = "synthid30" if "synthid30" in cw else "greenlist"
            xv = 100.0 * cw[sk]["h32"]["tpr_at_1pct_fpr"]
            yv = it[gsm_key]["exact_match_acc_pct"] + y_jit
            sz = 135 if mk == "*" else (76 if is_32b else 64)
            ax2.scatter([xv], [yv], color=col, marker=mk, s=sz, zorder=6, edgecolor="#141414", linewidth=0.75)
            if k in ("standard_dpo_theta1.0", "frontier_dpo_theta0.65") or "coscaled" in k:
                xs_line.append(xv)
                ys_line.append(yv)
        if len(xs_line) >= 2:
            order = np.argsort(xs_line)
            ax2.plot(np.array(xs_line)[order], np.array(ys_line)[order], "-", color=BLUE, lw=1.7, alpha=0.55, zorder=3)

    plot_tier(q15, "gsm8k_reasoning", "1.5B")
    plot_tier(q7, "gsm8k_7b_reasoning", "7.6B")
    if q32:
        plot_tier(q32, "gsm8k_32b_reasoning", "32.8B", is_32b=True)

    # Clean tier band labels + shared marker legend in open middle-left whitespace (zero overlap!)
    ax2.text(62.0, 53.5, "Qwen2.5-1.5B", fontsize=8.1, fontweight="bold", color=NAVY)
    ax2.text(64.0, 86.2, "Qwen2.5-7B (7.6B)", fontsize=8.1, fontweight="bold", color=NAVY)
    if q32:
        ax2.text(8.5, 96.0, "Qwen2.5-32B (32.8B)", fontsize=8.2, fontweight="bold", color=BLUE)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CHARCOAL, markeredgecolor="#141414", markersize=7.0, label=r"Std. DPO ($\theta{=}1$)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=BLUE, markeredgecolor="#141414", markersize=10.2, label=r"Frontier-DPO ($\theta{=}0.65$)"),
        plt.Line2D([0], [0], marker="P", color="w", markerfacecolor=TEAL, markeredgecolor="#141414", markersize=7.8, label="Co-Scaled F-DPO (Iso-KL)"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=CRIMSON, markeredgecolor="#141414", markersize=7.0, label=r"Temperature ($T{=}1.40$)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=PLUM, markeredgecolor="#141414", markersize=7.0, label=r"Green-List ($\delta{=}2.0$)"),
    ]
    ax2.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(0.015, 0.44),
               frameon=True, facecolor="white", framealpha=0.95,
               fontsize=7.0, borderpad=0.28, labelspacing=0.22, handletextpad=0.32)

    ax2.set_xlabel("32-Token SynthID-Text TPR @ 1% FPR (%)")
    ax2.set_ylabel("GSM8K Math Exact-Match (%)")
    ax2.set_title("(b) 1.5B–32.8B Quality–Detection Pareto", fontweight="bold", pad=7)
    ax2.set_xlim(-3, 103)
    ax2.set_ylim(24, 101)
    ax2.grid(True, linestyle=":")

    plt.tight_layout(w_pad=1.8)
    fig.savefig(out_dir / "F1_industrial_overview.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def render_f2_audit_and_gaps(d15: Dict[str, Any], d78: Dict[str, Any], d32: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.85))

    # --- Panel (a): 1B -> 32.8B Multi-Lab Entropy Collapse & Policy Gap Dominance ---
    gp1 = d15["phase_2_4_olmo2_and_gaps"]["gap_profiler"]
    s2 = d78["phase_s2_cross_scale_7b_8b_audit"]
    x1 = d32["x1_fleet_audit_27b_32b"]

    entries = [
        ("OLMo\n1B", gp1["samplers_on_dpo"]["synthid_M30"]["evidence_W_nats"],
         gp1["samplers_on_dpo"]["synthid_M30"]["coupling_gap_nats"], gp1["policy_gap_nats"],
         gp1["samplers_on_dpo"]["synthid_M30"]["policy_gap_share_pct"]),
        ("OLMo\n32B", x1["P9_OLMo2_32B_DPO"]["samplers"]["synthid_M30"]["evidence_W_aligned_nats"],
         x1["P9_OLMo2_32B_DPO"]["samplers"]["synthid_M30"]["coupling_gap_nats"],
         x1["P9_OLMo2_32B_DPO"]["policy_gap_plus006_nats"],
         x1["P9_OLMo2_32B_DPO"]["samplers"]["synthid_M30"]["policy_gap_share_pct"]),
        ("OLMo\n7B", s2["OLMo-2-7B"]["samplers"]["synthid_M30"]["evidence_W_aligned_nats"],
         s2["OLMo-2-7B"]["samplers"]["synthid_M30"]["coupling_gap_nats"],
         s2["OLMo-2-7B"]["policy_gap_plus006_nats"],
         s2["OLMo-2-7B"]["samplers"]["synthid_M30"]["policy_gap_share_pct"]),
        ("Qwen\n32B", x1["P8_Qwen25_32B_Instruct"]["samplers"]["synthid_M30"]["evidence_W_aligned_nats"],
         x1["P8_Qwen25_32B_Instruct"]["samplers"]["synthid_M30"]["coupling_gap_nats"],
         x1["P8_Qwen25_32B_Instruct"]["policy_gap_plus006_nats"],
         x1["P8_Qwen25_32B_Instruct"]["samplers"]["synthid_M30"]["policy_gap_share_pct"]),
        ("Qwen\n7B", s2["Qwen2.5-7B"]["samplers"]["synthid_M30"]["evidence_W_aligned_nats"],
         s2["Qwen2.5-7B"]["samplers"]["synthid_M30"]["coupling_gap_nats"],
         s2["Qwen2.5-7B"]["policy_gap_plus006_nats"],
         s2["Qwen2.5-7B"]["samplers"]["synthid_M30"]["policy_gap_share_pct"]),
        ("Llama\n8B", s2["Llama-3.1-8B"]["samplers"]["synthid_M30"]["evidence_W_aligned_nats"],
         s2["Llama-3.1-8B"]["samplers"]["synthid_M30"]["coupling_gap_nats"],
         s2["Llama-3.1-8B"]["policy_gap_plus006_nats"],
         s2["Llama-3.1-8B"]["samplers"]["synthid_M30"]["policy_gap_share_pct"]),
        ("Gemma\n27B", x1["P7_Gemma2_27B_IT"]["samplers"]["synthid_M30"]["evidence_W_aligned_nats"],
         x1["P7_Gemma2_27B_IT"]["samplers"]["synthid_M30"]["coupling_gap_nats"],
         x1["P7_Gemma2_27B_IT"]["policy_gap_plus006_nats"],
         x1["P7_Gemma2_27B_IT"]["samplers"]["synthid_M30"]["policy_gap_share_pct"]),
    ]

    lbls = [e[0] for e in entries]
    w_v = np.array([e[1] for e in entries])
    gc_v = np.array([e[2] for e in entries])
    gp_v = np.array([e[3] for e in entries])
    sh_v = [e[4] for e in entries]

    x = np.arange(len(entries))
    ax1.bar(x, w_v, width=0.58, color=CHARCOAL, edgecolor="#111111", linewidth=0.5, label=r"SynthID-30 Evidence $W(\kappa)$")
    ax1.bar(x, gc_v, width=0.58, bottom=w_v, color=AMBER, edgecolor="#111111", linewidth=0.5, label=r"Coupling Gap $G_{\mathrm{coupling}}$")
    ax1.bar(x, gp_v, width=0.58, bottom=w_v + gc_v, color=BLUE, edgecolor="#111111", linewidth=0.5, label=r"Policy Gap $G_{\mathrm{policy}}$ (+0.06 KL)")

    for xi, tot, sh in zip(x, w_v + gc_v + gp_v, sh_v):
        ax1.text(xi, tot + 0.028, f"{sh:.0f}%", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylabel("Evidence & Gap (nats/tok)")
    ax1.set_title("(a) 1B–32.8B Collapse & Policy-Gap Share", fontweight="bold", pad=7)
    ax1.set_ylim(0, 1.50)
    ax1.grid(True, axis="y", linestyle=":")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2, borderpad=0.3)

    # --- Panel (b): Native Decode Speed Ratio Across 1.5B, 7.6B, 32.8B (B=16) ---
    s15 = d15["phase_1_roofline"]["serving_throughput_roofline"]
    s7 = d78["phase_s1_solver_and_7b_roofline"]["qwen25_7b_serving_roofline"]
    s32 = d32["x2_qwen25_32b_serving_roofline"]

    scales = ["Qwen2.5-1.5B\n(1.5B BF16)", "Qwen2.5-7B\n(7.6B BF16)", "Qwen2.5-32B\n(32.8B NF4)"]
    nat_r = [100.0, 100.0, 100.0]
    fdpo_r = [
        100.0 * s15["B16_frontier_dpo_single_ckpt_synthid30"]["tok_per_sec"] / s15["B16_single_ckpt_unwatermarked"]["tok_per_sec"],
        100.0 * s7["B16_frontier_dpo_single_7b_synthid30"]["tok_per_sec"] / s7["B16_single_7b_unwatermarked"]["tok_per_sec"],
        100.0 * s32["B16_frontier_dpo_single_32b_synthid30"]["throughput_ratio_vs_native"],
    ]
    bell_r = [
        100.0 * s15["B16_bellman_lora_gpu_newton_synthid30"]["tok_per_sec"] / s15["B16_single_ckpt_unwatermarked"]["tok_per_sec"],
        100.0 * s7["B16_bellman_7b_lora_jit_synthid30"]["tok_per_sec"] / s7["B16_single_7b_unwatermarked"]["tok_per_sec"],
        100.0 * s32["B16_bellman_32b_lora_jit_synthid30"]["tok_per_sec"] / s32["B16_native_32b_unwatermarked"]["tok_per_sec"],
    ]
    leg_r = [
        100.0 * s15["B16_legacy_prefix_rm_cpu_scipy"]["tok_per_sec"] / s15["B16_single_ckpt_unwatermarked"]["tok_per_sec"],
        100.0 * s7["B16_legacy_7b_prefix_rm_cpu_scipy"]["tok_per_sec"] / s7["B16_single_7b_unwatermarked"]["tok_per_sec"],
        100.0 * s32["B16_legacy_32b_prefix_rm_cpu_scipy"]["tok_per_sec"] / s32["B16_native_32b_unwatermarked"]["tok_per_sec"],
    ]

    xs = np.arange(len(scales))
    w_b = 0.23
    ax2.axhline(100.0, color=CHARCOAL, lw=1.2, ls="--", zorder=1, label="Unwatermarked Native (100%)")
    b_fd = ax2.bar(xs - w_b, fdpo_r, width=w_b, color=BLUE, edgecolor="#111111", linewidth=0.6, zorder=3,
                   label="Frontier-DPO + SynthID-30")
    b_bl = ax2.bar(xs, bell_r, width=w_b, color=TEAL, edgecolor="#111111", linewidth=0.6, zorder=3,
                   label="Bellman-Frontier (JIT GPU)")
    b_lg = ax2.bar(xs + w_b, leg_r, width=w_b, color=CRIMSON, edgecolor="#111111", linewidth=0.6, zorder=3,
                   label="Legacy Prefix-RM + CPU")

    for rect, v in zip(b_fd, fdpo_r):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 2.4, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=BLUE, zorder=5,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
    for rect, v in zip(b_lg, leg_r):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=7.3, color=CRIMSON)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(scales, fontsize=8.0)
    ax2.set_ylabel("Relative Decode Speed (% Native)")
    ax2.set_title("(b) 1.5B–32.8B Serving Throughput (B=16)", fontweight="bold", pad=7)
    ax2.set_ylim(0, 148)
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white",
               framealpha=0.95, fontsize=6.7, borderpad=0.26, columnspacing=0.8, handlelength=1.3)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(out_dir / "F2_audit_and_gaps.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def render_f3_deployed_and_robustness(d15: Dict[str, Any], d78: Dict[str, Any], d32: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.82))

    olmo1 = d15["phase_2_4_olmo2_and_gaps"]["olmo2_rules"]
    llama8 = d78["phase_s3_llama31_8b_bellman"]["llama31_8b_rules"]
    q7 = d78["phase_s4_qwen25_7b_frontier_dpo"]["qwen25_7b_evaluation"]
    q32 = d32.get("x3_qwen25_32b_frontier_dpo", {}).get("qwen25_32b_evaluation", {})

    # --- Panel (a): Short-Text SynthID-Text Detection Across 1B, 8B, and 32.8B ---
    horizons = np.array([16, 32, 64])
    ax1.plot(horizons, [100 * olmo1["bellman_frontier_gpu_online"]["synthid30"]["detection"][f"h{h}"]["tpr_at_1pct_fpr"] for h in horizons],
             "-o", color=TEAL, lw=2.3, markersize=5.8, label="1B Bellman-Frontier")
    ax1.plot(horizons, [100 * olmo1["dpo_std"]["synthid30"]["detection"][f"h{h}"]["tpr_at_1pct_fpr"] for h in horizons],
             "--o", color=TEAL, lw=1.6, markersize=4.8, alpha=0.65, label="1B Standard DPO")

    ax1.plot(horizons, [100 * llama8["bellman_frontier_jit_online"]["synthid30"]["detection"][f"h{h}"]["tpr_at_1pct_fpr"] for h in horizons],
             "-s", color=AMBER, lw=2.3, markersize=5.8, label="8B Bellman-Frontier")
    ax1.plot(horizons, [100 * llama8["instruct_std"]["synthid30"]["detection"][f"h{h}"]["tpr_at_1pct_fpr"] for h in horizons],
             "--s", color=AMBER, lw=1.6, markersize=4.8, alpha=0.65, label="8B Standard Instruct")

    if q32 and "frontier_dpo_coscaled_theta0.55" in q32:
        ax1.plot(horizons, [100 * q32["frontier_dpo_coscaled_theta0.55"]["chat_watermark"]["synthid30"][f"h{h}"]["tpr_at_1pct_fpr"] for h in horizons],
                 "-*", color=BLUE, lw=2.6, markersize=8.5, label="32.8B Co-Scaled F-DPO")
        ax1.plot(horizons, [100 * q32["standard_dpo_theta1.0"]["chat_watermark"]["synthid30"][f"h{h}"]["tpr_at_1pct_fpr"] for h in horizons],
                 "--D", color=CHARCOAL, lw=1.8, markersize=5.0, label="32.8B Standard DPO")

    ax1.set_xticks(horizons)
    ax1.set_xlabel("Observed Text Length (tokens, prompt-free)")
    ax1.set_ylabel("SynthID-Text TPR @ 1% FPR (%)")
    ax1.set_title("(a) 1B–32.8B Short-Text Detection", fontweight="bold", pad=7)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94,
               fontsize=7.1, borderpad=0.3, labelspacing=0.24)

    # --- Panel (b): Selective Reasoning-Token Entropy Microscope Across 7.6B & 32.8B GSM8K ---
    groups = [
        ("7.6B\nStd. DPO", q7["standard_dpo_theta1.0"]["gsm8k_7b_reasoning"]),
        ("7.6B\nCo-Scaled", q7["frontier_dpo_coscaled_theta0.55"]["gsm8k_7b_reasoning"]),
    ]
    if q32 and "standard_dpo_theta1.0" in q32 and "frontier_dpo_coscaled_theta0.55" in q32:
        groups.extend([
            ("32.8B\nStd. DPO", q32["standard_dpo_theta1.0"]["gsm8k_32b_reasoning"]),
            ("32.8B\nCo-Scaled", q32["frontier_dpo_coscaled_theta0.55"]["gsm8k_32b_reasoning"]),
        ])
    else:
        groups.extend([
            ("7.6B\nF-DPO 0.65", q7["frontier_dpo_theta0.65"]["gsm8k_7b_reasoning"]),
            ("7.6B\nw/o Norm.", q7["ablation_unnorm_theta0.55"]["gsm8k_7b_reasoning"]),
        ])

    h_dig = [g[1]["H_digit_math_tokens_nats"] for g in groups]
    h_phr = [g[1]["H_phrasing_tokens_nats"] for g in groups]
    g_acc = [g[1]["exact_match_acc_pct"] for g in groups]
    xlbls = [f"{g[0]}\n({acc:.0f}% GSM)" for g, acc in zip(groups, g_acc)]

    xp = np.arange(len(groups))
    w_b = 0.34
    b1 = ax2.bar(xp - w_b / 2, h_dig, width=w_b, color=AMBER, edgecolor="#111111", linewidth=0.6,
                 label=r"Digits / Equations ($j{=}1$)")
    b2 = ax2.bar(xp + w_b / 2, h_phr, width=w_b, color=BLUE, edgecolor="#111111", linewidth=0.6,
                 label=r"Phrasing Steps ($m_\tau \geq 2$)")

    for rect, v in zip(b1, h_dig):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.007, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.6, color="#6E420A", fontweight="bold")
    for rect, v in zip(b2, h_phr):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.007, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.8, color=BLUE, fontweight="bold")

    ax2.set_xticks(xp)
    ax2.set_xticklabels(xlbls, fontsize=7.5)
    ax2.set_ylabel("GSM8K Token Entropy (nats)")
    ax2.set_title("(b) 7.6B & 32.8B Selective Math Microscope", fontweight="bold", pad=7)
    ax2.set_ylim(0, max(h_phr) * 1.30)
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.4, borderpad=0.3)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(out_dir / "F3_deployed_and_robustness.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-1b", type=Path, default=Path("results/industrial_watermark_results.json"))
    ap.add_argument("--json-7b", type=Path, default=Path("results/flagship_7b_8b_results.json"))
    ap.add_argument("--json-32b", type=Path, default=Path("results/flagship_30b_32b_results.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = ap.parse_args()

    d15 = json.loads(args.json_1b.read_text(encoding="utf-8"))
    d78 = json.loads(args.json_7b.read_text(encoding="utf-8"))
    d32 = json.loads(args.json_32b.read_text(encoding="utf-8")) if args.json_32b.exists() else {}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    render_f1_overview(d15, d78, d32, args.out_dir)
    render_f2_audit_and_gaps(d15, d78, d32, args.out_dir)
    render_f3_deployed_and_robustness(d15, d78, d32, args.out_dir)
    print(f"Rendered high-readability 1x2 vector PDF figures in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
