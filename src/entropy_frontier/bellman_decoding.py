"""Training-Free Bellman-Frontier Decoding Step & Autoregressive Generator (Theorem 3.3(iii) & Alg. 4).

Combines frozen aligned and reference logits via implicit Bellman advantages
    A_hat_t(v) = l_{align, t}(v) - l_{ref, t}(v),
solves the 2x2 Cramér–Newton dual on the active top-K candidate slice in ~3.6 us/context on GPU,
and samples distortion-free watermarked tokens via 30-layer SynthID-Text or Gumbel-max.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .solver import fused_newton_frontier_jit
from .watermark import sample_gumbel_max_topk, sample_synthid_tournament_topk


def bellman_frontier_step(
    ref_logits: torch.Tensor,    # [B, V] next-token logits from frozen pi_ref
    align_logits: torch.Tensor,  # [B, V] next-token logits from frozen pi_align
    ctx_3gram: torch.Tensor,     # [B, 3] int64 preceding 3 tokens for prompt-free 4-gram PRF
    secret: int,
    delta_b: float = 0.06,
    top_k: int = 32,
    sampler: str = "synthid",
    n_layers: int = 30,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Execute one training-free Bellman-Frontier decoding + distortion-free watermarking step.

    Returns:
        next_tokens: [B] int64 sampled watermarked token IDs
        diagnostics: dict with q_star [B, K], theta_star [B], mu_star [B], H_align [B], H_star [B]
    """
    # Active union / aligned top-K candidate slice
    _, cand_ids = torch.topk(align_logits, k=min(top_k, align_logits.shape[-1]), dim=-1)
    ref_sub = ref_logits.gather(-1, cand_ids).to(torch.float64)
    aln_sub = align_logits.gather(-1, cand_ids).to(torch.float64)

    log_p = F.log_softmax(ref_sub, dim=-1)
    log_q_aln = F.log_softmax(aln_sub, dim=-1)
    q_aln = torch.exp(log_q_aln)

    # Implicit token-level Bellman advantage (zero external reward-model calls!)
    a_hat = log_q_aln - log_p
    target_r = (q_aln * a_hat).sum(dim=-1)
    b_aln = (q_aln * (log_q_aln - log_p)).sum(dim=-1)
    target_b = b_aln + float(delta_b)

    q_star, theta_star, mu_star = fused_newton_frontier_jit(log_p, a_hat, target_r, target_b)

    if sampler == "synthid":
        next_tok = sample_synthid_tournament_topk(q_star, cand_ids, ctx_3gram, secret=secret, n_layers=n_layers)
    elif sampler == "gumbel":
        next_tok = sample_gumbel_max_topk(q_star, cand_ids, ctx_3gram, secret=secret)
    elif sampler == "unwatermarked":
        idx = torch.multinomial(q_star.to(torch.float32), num_samples=1)
        next_tok = cand_ids.gather(-1, idx).squeeze(-1)
    else:
        raise ValueError(f"Unsupported sampler '{sampler}'. Expected 'synthid', 'gumbel', or 'unwatermarked'.")

    h_aln = -(q_aln * log_q_aln).sum(dim=-1)
    h_star = -(q_star * torch.log(q_star.clamp_min(1e-30))).sum(dim=-1)
    return next_tok, {
        "cand_ids": cand_ids,
        "q_star": q_star,
        "theta_star": theta_star,
        "mu_star": mu_star,
        "H_align": h_aln,
        "H_star": h_star,
    }
