#!/usr/bin/env python3
"""5-Second End-to-End Quickstart Demo of Entropy Frontier Watermarking.

Demonstrates:
  1. The 3-Action Analytical Walkthrough (Section 2 & Appendix A.4): why standard DPO (theta=1)
     preserves pretraining skew, and how a tiny +0.04 nat KL allowance yields a steep square-root
     entropy surge while Best-of-k wastes entropy via rank bias.
  2. Policy Gap vs. Coupling Gap Profiler & Theorem 3.8 ((2+sqrt(3))/4)^M Depth Crossover.
  3. Selective Phrasing-Over-Digit Preservation (Theorem 3.5): keeping arithmetic digits (j=1)
     razor-sharp while expanding open-ended phrasing entropy (m_tau >= 2).
  4. Live Bellman-Frontier Decoding + 30-Layer SynthID-Text Generation & Prompt-Free 4-Gram Detection.
  5. Single-Checkpoint Frontier-DPO & Online RLVR/GRPO k_3 Step-Normalized Loss.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from entropy_frontier import (
    TOURNAMENT_CONTRACTION_RATE,
    bellman_frontier_step,
    detect_watermarks_prompt_free,
    frontier_dpo_loss,
    online_rlvr_k3_penalty,
    profile_policy_and_coupling_gaps,
    solve_global_frontier_dual,
    tempered_markov_logprobs_from_logits,
)


def main() -> None:
    torch.manual_seed(42)
    print("=" * 78)
    print(" Watermarking Post-Trained LMs on the Entropy Frontier — End-to-End Demo")
    print("=" * 78)

    # 1. Three-Action Analytical Frontier Walkthrough (Bad, Good A, Good B)
    p = torch.tensor([[0.80, 0.15, 0.05]], dtype=torch.float64)
    log_p = torch.log(p)
    r = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float64)
    edge = solve_global_frontier_dual(log_p, r, target_r=0.80, target_b=0.0)
    b_min = edge["B_min"]
    interior = solve_global_frontier_dual(log_p, r, target_r=0.80, target_b=b_min + 0.04)
    print("\n[1] Three-Action Frontier Walkthrough (p = [0.80, 0.15, 0.05], r = [0, 1, 1], R = 0.80)")
    print(f"    Standard DPO Edge (theta=1.00) : KL B_min = {b_min:.4f} nats | H_edge = {edge['H_star']:.4f} nats | q = {[round(x, 3) for x in edge['q'][0].tolist()]}")
    print(f"    Frontier (+0.04 nat KL budget) : theta*   = {interior['theta']:.4f}      | H*     = {interior['H_star']:.4f} nats | q* = {[round(x, 3) for x in interior['q'][0].tolist()]}")
    print(f"    Pinsker Primal TV Certificate  : <= {interior['pinsker_tv_certificate']:.2e} (converged in {interior['iterations']} Newton steps)")

    # 2. Policy Gap vs. Coupling Gap Profiler & Depth Crossover
    n_ctx, k_slice = 256, 32
    lp_batch = torch.log_softmax(torch.randn(n_ctx, k_slice, dtype=torch.float64) * 1.6, dim=-1)
    # Simulate an aligned policy concentrating on several high-reward phrasing options
    r_batch = (torch.randn(n_ctx, k_slice, dtype=torch.float64) > 0.3).to(torch.float64)
    lq_align = torch.log_softmax(lp_batch + 2.4 * r_batch, dim=-1)
    prof = profile_policy_and_coupling_gaps(lp_batch, lq_align, delta_b=0.06, depths=(1, 4, 30))
    print(f"\n[2] Fleet Bottleneck Profiler ({n_ctx} contexts, K={k_slice}, tight contraction rate = {TOURNAMENT_CONTRACTION_RATE:.4f}/layer)")
    print(f"    Deployed Entropy H(q_align) = {prof['H_deployed_nats']:.3f} nats | Frontier H* = {prof['H_frontier_star_nats']:.3f} nats | G_policy = {prof['G_policy_nats']:.3f} nats")
    for m_key, info in prof["synthid_profiles"].items():
        print(
            f"    SynthID-Text ({m_key:<4}) : W = {info['evidence_W_nats']:.3f} nats | "
            f"G_coupling = {info['G_coupling_nats']:.3f} nats | "
            f"Outer Policy Share = {info['G_policy_share_pct']:5.1f}%"
        )

    # 3. Selective Phrasing-Over-Digit Preservation (Theorem 3.5)
    lp_two = torch.log(torch.tensor([[0.45, 0.55, 1e-6], [0.80, 0.15, 0.05]], dtype=torch.float64))
    r_two = torch.tensor([[0.0, 4.5, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float64)  # ctx 0: unique digit; ctx 1: tied phrasings
    q_std = torch.softmax(lp_two + 1.8 * r_two, dim=-1)
    q_temp = torch.softmax((lp_two + 1.8 * r_two) / 1.6, dim=-1)
    q_front = torch.softmax(0.45 * lp_two + 1.8 * r_two, dim=-1)
    print("\n[3] Selective Phrasing-Over-Digit Preservation (30-Step Arithmetic Chain vs. Phrasing Skew)")
    print(f"    Std. Aligned (theta=1.0, mu=1.8) : 30-step math acc = {float(q_std[0,1]**30)*100:5.1f}% | phrasing odds = {float(q_std[1,1]/q_std[1,2]):.2f}:1")
    print(f"    Naive Temp T=1.60                : 30-step math acc = {float(q_temp[0,1]**30)*100:5.1f}% | phrasing odds = {float(q_temp[1,1]/q_temp[1,2]):.2f}:1  [math blunted]")
    print(f"    Frontier   (theta=0.45, mu=1.8)  : 30-step math acc = {float(q_front[0,1]**30)*100:5.1f}% | phrasing odds = {float(q_front[1,1]/q_front[1,2]):.2f}:1  [math intact]")

    # 4. Live Bellman-Frontier + 30-Layer SynthID-Text Generation & Prompt-Free Detection
    secret_key = 20261215
    seq = [101, 2054, 2003]  # initial 3-gram prefix
    for step in range(28):
        g = torch.Generator().manual_seed(1000 + step)
        ref_logits = torch.randn(1, 256, generator=g) * 1.5
        rew_step = (torch.randn(1, 256, generator=g) > 0.4).to(torch.float32)
        align_logits = ref_logits + 2.2 * rew_step
        ctx3 = torch.tensor([seq[-3:]], dtype=torch.int64)
        tok, _ = bellman_frontier_step(ref_logits, align_logits, ctx3, secret=secret_key, delta_b=0.08, top_k=32, sampler="synthid")
        seq.append(int(tok.item()))

    det_true = detect_watermarks_prompt_free(seq, secret=secret_key)
    det_wrong = detect_watermarks_prompt_free(seq, secret=99999999)
    print(f"\n[4] Prompt-Free 4-Gram SynthID-Text Verification (31-token reply, {det_true['n_unique']} unique 4-grams)")
    print(f"    True Secret Key  : WeightedMean = {det_true['synthid_wm_score']:.3f} | exact p-value = {det_true['synthid_pval']:.2e}")
    print(f"    Wrong Secret Key : WeightedMean = {det_wrong['synthid_wm_score']:.3f} | exact p-value = {det_wrong['synthid_pval']:.3f}")

    # 5. Single-Checkpoint Frontier-DPO & Online RLVR k_3 Loss Step
    ref_seq_logits = torch.randn(4, 16, 128)
    policy_seq_logits = torch.randn(4, 16, 128, requires_grad=True)
    chosen_ids = torch.randint(0, 128, (4, 16))
    rejected_ids = torch.randint(0, 128, (4, 16))

    ref_ch_tilde, _ = tempered_markov_logprobs_from_logits(ref_seq_logits, chosen_ids, theta=0.55)
    ref_rj_tilde, _ = tempered_markov_logprobs_from_logits(ref_seq_logits, rejected_ids, theta=0.55)
    pol_lp = torch.log_softmax(policy_seq_logits, dim=-1)
    pol_ch = pol_lp.gather(-1, chosen_ids.unsqueeze(-1)).squeeze(-1)
    pol_rj = pol_lp.gather(-1, rejected_ids.unsqueeze(-1)).squeeze(-1)

    dpo_loss, dpo_stats = frontier_dpo_loss(pol_ch.sum(-1), pol_rj.sum(-1), ref_ch_tilde.sum(-1), ref_rj_tilde.sum(-1), beta=0.10)
    k3_pen = online_rlvr_k3_penalty(pol_ch, ref_ch_tilde)
    (dpo_loss + 0.02 * k3_pen).backward()
    print(f"\n[5] Step-Normalized Frontier-DPO & Online RLVR k_3 Backward Pass")
    print(f"    Frontier-DPO loss = {dpo_stats['loss']:.4f} | Online RLVR k_3 (>=0) = {float(k3_pen.item()):.4f} | grad norm = {float(policy_seq_logits.grad.norm().item()):.4f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
