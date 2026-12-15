"""Step-Normalized Tempered Markov Reference, Frontier-DPO & Online RLVR k_3 (Theorem 3.3 & Prop. C.1).

Replaces untempered pi_ref by the locally normalized Markov prior:
    pi_tilde_{ref, theta}(v | h_t) = pi_ref(v | h_t)^theta / z_{theta, t}(h_t),
    log z_{theta, t}(h_t) = log sum_{v in V} exp(theta * log pi_ref(v | h_t))
preserving exact unit probability mass across variable-length autoregressive trees, canceling sequence
partition functions into a single merged DPO checkpoint, and providing an unbiased nonnegative k_3
regularizer for online RLVR / GRPO.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


def tempered_markov_logprobs_from_logits(
    ref_logits: torch.Tensor,   # [B, T, V]
    target_ids: torch.Tensor,   # [B, T] int64
    theta: float,
    active_topk: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-token log pi_tilde_{ref, theta}(y_t | h_t) and log z_{theta, t}(h_t).

    Args:
        ref_logits: [B, T, V] reference next-token logits aligned with target_ids.
        target_ids: [B, T] ground-truth response token IDs.
        theta: Prior-tempering exponent in (0, 1]. At theta=1, recovers exact standard log pi_ref.
        active_topk: Optional active top-K normalization slice (e.g., K=32 in co-scaled 7B-32.8B runs).

    Returns:
        log_pi_tilde_tok: [B, T] locally normalized tempered reference log-probabilities.
        log_z_theta_tok: [B, T] per-step normalization potential log z_{theta, t}(h_t) >= 0.
    """
    log_p_ref = F.log_softmax(ref_logits.to(torch.float32), dim=-1)
    gathered_log_p = log_p_ref.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    if abs(theta - 1.0) <= 1e-8:
        return gathered_log_p, torch.zeros_like(gathered_log_p)

    if active_topk is not None and active_topk < log_p_ref.shape[-1]:
        top_lp, _ = torch.topk(log_p_ref, k=active_topk, dim=-1)
        top_lp_norm = top_lp - torch.logsumexp(top_lp, dim=-1, keepdim=True)
        log_z_theta = torch.logsumexp(float(theta) * top_lp_norm, dim=-1)
    else:
        log_z_theta = torch.logsumexp(float(theta) * log_p_ref, dim=-1)

    log_pi_tilde = float(theta) * gathered_log_p - log_z_theta
    return log_pi_tilde, log_z_theta


def checkpointed_chunk_logprobs(
    hidden_states: torch.Tensor,  # [B, T, D]
    lm_head: torch.nn.Module,
    target_ids: torch.Tensor,     # [B, T]
    chunk_size: int = 32,
) -> torch.Tensor:
    """Memory-checkpointed 32-token lm_head projection for single-24GB-GPU 32.8B QLoRA training.

    Avoids materializing full [B, T, 152064] vocabulary FP32 logits in VRAM simultaneously,
    keeping Qwen2.5-32B QLoRA Frontier-DPO peak memory inside ~19.1-21.1 GiB on a single L4 GPU.
    """
    seq_len = hidden_states.shape[1]
    chunks = []

    def _proj_slice(h_slice: torch.Tensor, ids_slice: torch.Tensor) -> torch.Tensor:
        logits = lm_head(h_slice).to(torch.float32)
        lp = F.log_softmax(logits, dim=-1)
        return lp.gather(-1, ids_slice.unsqueeze(-1)).squeeze(-1)

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        h_sub = hidden_states[:, start:end, :]
        id_sub = target_ids[:, start:end]
        if hidden_states.requires_grad:
            chunks.append(grad_ckpt(_proj_slice, h_sub, id_sub, use_reentrant=False))
        else:
            chunks.append(_proj_slice(h_sub, id_sub))
    return torch.cat(chunks, dim=1)


def frontier_dpo_loss(
    policy_chosen_logps: torch.Tensor,    # [B] sum_t log pi_phi(y^+_t | h^+_t)
    policy_rejected_logps: torch.Tensor,  # [B] sum_t log pi_phi(y^-_t | h^-_t)
    ref_chosen_tilde_logps: torch.Tensor,   # [B] sum_t log pi_tilde_{ref, theta}(y^+_t | h^+_t)
    ref_rejected_tilde_logps: torch.Tensor, # [B] sum_t log pi_tilde_{ref, theta}(y^-_t | h^-_t)
    beta: float = 0.10,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Partition-canceling Frontier-DPO objective (Eq. 7 & Theorem 3.3(ii)).

    At theta = 1 (so pi_tilde == pi_ref), degenerates term-by-term to standard DPO (Rafailov et al., 2023).
    """
    chosen_rewards = float(beta) * (policy_chosen_logps - ref_chosen_tilde_logps)
    rejected_rewards = float(beta) * (policy_rejected_logps - ref_rejected_tilde_logps)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    metrics = {
        "loss": float(loss.detach().item()),
        "reward_margin": float(logits.detach().mean().item()),
        "preference_acc": float((logits.detach() > 0).to(torch.float32).mean().item()),
    }
    return loss, metrics


def online_rlvr_k3_penalty(
    policy_token_logps: torch.Tensor,     # [B, T] log pi_phi(y_t | h_t) on sampled rollout tokens y_t ~ pi_phi
    ref_tilde_token_logps: torch.Tensor,  # [B, T] log pi_tilde_{ref, theta}(y_t | h_t)
    mask: Optional[torch.Tensor] = None,  # [B, T] binary response mask
) -> torch.Tensor:
    """Unbiased, pointwise-nonnegative online RLVR / GRPO k_3 regularizer (Proposition C.1).

    Computes psi(rho_tilde_t) = rho_tilde_t - 1 - log(rho_tilde_t) >= 0 where
    rho_tilde_t = pi_tilde_{ref, theta}(y_t | h_t) / pi_phi(y_t | h_t).
    """
    log_ratio = ref_tilde_token_logps - policy_token_logps
    rho_tilde = torch.exp(log_ratio)
    k3 = rho_tilde - 1.0 - log_ratio  # >= 0 pointwise, unbiased estimator of D(pi_phi || pi_tilde)
    if mask is None:
        return k3.mean()
    m = mask.to(k3.dtype)
    return (k3 * m).sum() / m.sum().clamp_min(1.0)
