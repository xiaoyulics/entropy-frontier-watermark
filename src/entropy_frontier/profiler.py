"""Policy Gap vs. Coupling Gap Profiler & Tournament Contraction Bounds (Theorems 3.1(iv) & 3.8).

Decomposes watermark evidence shortfall from the contextual entropy frontier H*(R, B) into:
    H*(R, B) - W(kappa) = G_policy(q) + G_coupling(kappa)
and evaluates the tight ((2 + sqrt(3)) / 4)^M pairwise Bhattacharyya contraction bound.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

import torch

from .solver import solve_global_frontier_dual

TOURNAMENT_CONTRACTION_RATE = (2.0 + math.sqrt(3.0)) / 4.0  # 0.9330127018922193


def pairwise_bhattacharyya_impurity(q: torch.Tensor) -> torch.Tensor:
    """Compute B_pair(q) = 0.5 * sum_{y != z} sqrt(q(y) q(z)) across last dimension (Definition B.2)."""
    p = q.to(torch.float64).clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    sum_sqrt = torch.sqrt(p).sum(dim=-1)
    # 0.5 * ((sum_y sqrt(q_y))^2 - sum_y q_y) = 0.5 * ((sum sqrt(q))^2 - 1)
    return 0.5 * (sum_sqrt * sum_sqrt - 1.0).clamp_min(0.0)


def estimate_synthid_evidence_nats(
    probs: torch.Tensor,  # [N, K]
    n_layers: int = 30,
    n_mc_keys: int = 64,
    seed: int = 42,
) -> float:
    """Monte-Carlo estimate of per-token keyed evidence W(kappa_{SynthID, M}) = H(q) - E_Xi[H(q^{(M)})]."""
    q0 = probs.to(torch.float64).clamp_min(1e-30)
    q0 = q0 / q0.sum(dim=-1, keepdim=True)
    h_base = float((-(q0 * torch.log(q0)).sum(dim=-1)).mean().item())

    gen = torch.Generator(device=q0.device)
    gen.manual_seed(seed)
    n_ctx, k = q0.shape
    q = q0.unsqueeze(1).expand(n_ctx, n_mc_keys, k).clone()

    for _ in range(n_layers):
        g = torch.randint(0, 2, (n_ctx, n_mc_keys, k), generator=gen, device=q0.device).to(torch.float64)
        mean_g = (q * g).sum(dim=-1, keepdim=True)
        q = (q * (1.0 + g - mean_g)).clamp_min(0.0)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    q_clamped = q.clamp_min(1e-30)
    h_residual = float((-(q * torch.log(q_clamped)).sum(dim=-1)).mean().item())
    return max(0.0, h_base - h_residual)


def profile_policy_and_coupling_gaps(
    log_p_ref: torch.Tensor,    # [N, K] reference log-probs
    log_q_align: torch.Tensor,  # [N, K] deployed aligned policy log-probs
    delta_b: float = 0.06,
    depths: Iterable[int] = (1, 4, 30),
    n_mc_keys: int = 64,
) -> Dict[str, Any]:
    """Run Algorithm 1 (Part A): Policy Gap vs. Coupling Gap Fleet Profiler.

    Uses implicit Bellman advantages A_hat = log_q_align - log_p_ref to evaluate the exact
    contextual entropy frontier H*(R(q_align), B(q_align) + delta_b) and attribute shortfall.
    """
    lp = log_p_ref.to(torch.float64)
    lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
    lq = log_q_align.to(torch.float64)
    lq = lq - torch.logsumexp(lq, dim=-1, keepdim=True)
    q_aln = torch.exp(lq)

    # Implicit Bellman advantage (Definition 3.2)
    a_hat = lq - lp
    r_deployed = float((q_aln * a_hat).sum(dim=-1).mean().item())
    b_deployed = float((q_aln * (lq - lp)).sum(dim=-1).mean().item())
    h_deployed = float((-(q_aln * lq).sum(dim=-1)).mean().item())

    dual_res = solve_global_frontier_dual(lp, a_hat, target_r=r_deployed, target_b=b_deployed + delta_b)
    h_star = dual_res["H_star"]
    g_policy = max(0.0, h_star - h_deployed)
    b_pair_mean = float(pairwise_bhattacharyya_impurity(q_aln).mean().item())

    depth_profiles: Dict[str, Dict[str, float]] = {}
    for m in depths:
        w_m = estimate_synthid_evidence_nats(q_aln, n_layers=m, n_mc_keys=n_mc_keys)
        g_coupling = max(0.0, h_deployed - w_m)
        tot_gap = max(1e-12, g_policy + g_coupling)
        theo_upper = 2.0 * (TOURNAMENT_CONTRACTION_RATE ** m) * b_pair_mean
        depth_profiles[f"M={m}"] = {
            "evidence_W_nats": w_m,
            "G_coupling_nats": g_coupling,
            "G_policy_share_pct": 100.0 * g_policy / tot_gap,
            "extraction_efficiency_pct": 100.0 * w_m / max(1e-12, h_deployed),
            "theorem_3_8_upper_bound_nats": theo_upper,
        }

    return {
        "n_contexts": int(lp.shape[0]),
        "top_k": int(lp.shape[1]),
        "R_deployed": r_deployed,
        "B_deployed_nats": b_deployed,
        "B_budget_nats": b_deployed + delta_b,
        "H_deployed_nats": h_deployed,
        "H_frontier_star_nats": h_star,
        "G_policy_nats": g_policy,
        "theta_star": dual_res["theta"],
        "mu_star": dual_res["mu"],
        "gumbel_max_W_nats": h_deployed,
        "synthid_profiles": depth_profiles,
    }
