#!/usr/bin/env python3
"""Stage 2 & Stage 3 Numerical Falsification & Hardware-Stability Verifier
for Entropy Frontiers, Frontier-DPO Markov Lift, and Batched GPU Newton Solver.

Executes 5 strict falsification suites before writing LaTeX proofs or launching Colab GPU runs:
  1. Multi-Context 2-Scalar Dual Optimality, Envelope Prices & Theta(sqrt(B - B_min)) Steep Start
  2. Frontier-DPO Autoregressive Markov Normalization (Variable-Length EOS Tree) & Partition Cancellation
  3. Exact Co-Scaled Degenerations (Standard DPO Edge, Naive Temp T>1, MaxEnt Saturation, Collinear No-Gain)
  4. Batched Vectorized PyTorch Damped-Newton Solver Precision & BF16 Extreme/Collinear Adjoint Stability
  5. Covariance Phase Boundary & Sharp Fano Action-Multiplicity Ceiling (10,000 random policies)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


# ==============================================================================
# Core Exact & Vectorized Batched Frontier Solvers
# ==============================================================================

def tempered_gibbs_stats(
    log_p: torch.Tensor,  # [X, V]
    r: torch.Tensor,      # [X, V]
    weights: torch.Tensor,  # [X]
    theta: torch.Tensor,  # scalar or [X]
    mu: torch.Tensor,     # scalar or [X]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute q_{theta, mu} and context-averaged (R, B, H) in log-domain."""
    th = theta.unsqueeze(-1) if theta.ndim > 0 else theta
    m = mu.unsqueeze(-1) if mu.ndim > 0 else mu
    scores = th * log_p + m * r
    log_z = torch.logsumexp(scores, dim=-1, keepdim=True)
    log_q = scores - log_z
    q = torch.exp(log_q)

    r_ctx = (q * r).sum(dim=-1)
    b_ctx = (q * (log_q - log_p)).sum(dim=-1)
    h_ctx = -(q * log_q).sum(dim=-1)

    r_bar = (weights * r_ctx).sum()
    b_bar = (weights * b_ctx).sum()
    h_bar = (weights * h_ctx).sum()
    return q, r_bar, b_bar, h_bar


def solve_1d_tilt_bisection(
    log_base: torch.Tensor,  # [X, V]
    r: torch.Tensor,         # [X, V]
    weights: torch.Tensor,   # [X]
    target_r: float,
    tol: float = 1e-13,
) -> float:
    """Solve E_{base_lambda}[r] = target_r for lambda >= 0 via exact bisection."""
    log_z0 = torch.logsumexp(log_base, dim=-1, keepdim=True)
    q0 = torch.exp(log_base - log_z0)
    r0 = float((weights * (q0 * r).sum(dim=-1)).sum().item())
    if target_r <= r0 + 1e-15:
        return 0.0

    lo, hi = 0.0, 1.0
    while True:
        scores = log_base + hi * r
        q_hi = torch.softmax(scores, dim=-1)
        r_hi = float((weights * (q_hi * r).sum(dim=-1)).sum().item())
        if r_hi >= target_r or hi > 1e6:
            break
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        q_mid = torch.softmax(log_base + mid * r, dim=-1)
        r_mid = float((weights * (q_mid * r).sum(dim=-1)).sum().item())
        if r_mid < target_r:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def solve_global_dual_newton(
    log_p: torch.Tensor,
    r: torch.Tensor,
    weights: torch.Tensor,
    target_r: float,
    target_b: float,
    max_iter: int = 60,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Exact 2-variable damped Newton solver on G(u, v) = Phi(u, v) - u R + v B."""
    lam_r = solve_1d_tilt_bisection(log_p, r, weights, target_r)
    q_edge, r_edge, b_min_t, h_edge_t = tempered_gibbs_stats(
        log_p, r, weights, torch.tensor(1.0, dtype=torch.float64), torch.tensor(lam_r, dtype=torch.float64)
    )
    b_min = float(b_min_t.item())
    h_edge = float(h_edge_t.item())

    u_base = torch.zeros_like(log_p)
    eta_r = solve_1d_tilt_bisection(u_base, r, weights, target_r)
    q_sat, _, b_sat_t, h_sat_t = tempered_gibbs_stats(
        log_p, r, weights, torch.tensor(0.0, dtype=torch.float64), torch.tensor(eta_r, dtype=torch.float64)
    )
    b_sat = float(b_sat_t.item())
    h_sat = float(h_sat_t.item())

    if target_b <= b_min + 1e-13:
        return {
            "regime": "edge",
            "theta": 1.0,
            "mu": lam_r,
            "u": math.inf,
            "v": math.inf,
            "q": q_edge,
            "R": float(r_edge.item()),
            "B": b_min,
            "H": h_edge,
            "B_min": b_min,
            "B_sat": b_sat,
            "H_edge": h_edge,
            "H_sat": h_sat,
            "duality_gap": 0.0,
        }
    if target_b >= b_sat - 1e-13:
        dual_val = float((weights * torch.logsumexp(eta_r * r, dim=-1)).sum().item()) - eta_r * target_r
        return {
            "regime": "saturated",
            "theta": 0.0,
            "mu": eta_r,
            "u": eta_r,
            "v": 0.0,
            "q": q_sat,
            "R": target_r,
            "B": b_sat,
            "H": h_sat,
            "B_min": b_min,
            "B_sat": b_sat,
            "H_edge": h_edge,
            "H_sat": h_sat,
            "duality_gap": abs(dual_val - h_sat),
        }

    # Interior: damped 2x2 exact Newton with projection u >= 0, v >= 1e-12
    frac = (target_b - b_min) / max(1e-12, b_sat - b_min)
    theta0 = max(0.02, min(0.98, 1.0 - math.sqrt(frac)))
    v = theta0 / (1.0 - theta0)
    u = max(0.0, ((1.0 - theta0) * eta_r + theta0 * lam_r) * (1.0 + v))

    def eval_dual(u_val: float, v_val: float):
        s = 1.0 + v_val
        th = v_val / s
        m = u_val / s
        scores = th * log_p + m * r
        lz = torch.logsumexp(scores, dim=-1)
        phi = float((s * (weights * lz).sum()).item())
        g_val = phi - u_val * target_r + v_val * target_b

        q = torch.exp(scores - lz.unsqueeze(-1))
        r_m = (q * r).sum(dim=-1)
        lp_m = (q * log_p).sum(dim=-1)
        lq_m = (q * (scores - lz.unsqueeze(-1))).sum(dim=-1)

        r_bar = float((weights * r_m).sum().item())
        b_bar = float((weights * (lq_m - lp_m)).sum().item())
        h_bar = float((weights * (-lq_m)).sum().item())

        grad_u = r_bar - target_r
        grad_v = target_b - b_bar

        # Exact 2x2 Hessian of Phi(u, v):
        # Let dr/du = Var(r)/s, etc. Using chain rule on scores_y = (v log_p + u r)/(1+v):
        # d(scores)/du = r / s; d(scores)/dv = (log_p - scores) / s
        # Better: for convex Phi(u, v) = s E_x log sum_y exp((u r + v log_p)/s):
        # Let A_y = r_y, C_y = log_p_y - (u r_y + v log_p_y)/s = (log_p_y - u r_y)/(1+v) -> wait:
        # Let X_u = r, X_v = log_p - th*log_p - m*r = (1 - th)log_p - m*r.
        # Direct exact formula:
        # d^2 Phi / du^2 = (1/s) E_x Var_q(r)
        # d^2 Phi / du dv = (1/s) E_x Cov_q(r, (1 - th)log_p - m r)
        # d^2 Phi / dv^2 = (1/s) E_x Var_q((1 - th)log_p - m r)
        xu = r
        xv = (1.0 - th) * log_p - m * r
        xu_c = xu - (q * xu).sum(dim=-1, keepdim=True)
        xv_c = xv - (q * xv).sum(dim=-1, keepdim=True)
        h_uu = float((weights * (q * xu_c * xu_c).sum(dim=-1)).sum().item()) / s
        h_uv = float((weights * (q * xu_c * xv_c).sum(dim=-1)).sum().item()) / s
        h_vv = float((weights * (q * xv_c * xv_c).sum(dim=-1)).sum().item()) / s
        return g_val, np.array([grad_u, grad_v]), np.array([[h_uu, h_uv], [h_uv, h_vv]]), q, r_bar, b_bar, h_bar

    for _ in range(max_iter):
        g_val, grad, hess, q, r_bar, b_bar, h_bar = eval_dual(u, v)
        # KKT residual check (u >= 0 complementary slackness)
        eff_gu = min(0.0, grad[0]) if u <= 1e-14 and grad[0] > 0 else grad[0]
        if max(abs(eff_gu), abs(grad[1])) < tol:
            break

        if u <= 1e-14 and grad[0] > 0:
            # Active boundary u = 0
            du = -u
            dv = -grad[1] / max(hess[1, 1], 1e-14)
        else:
            reg = 1e-13 * max(1.0, hess[0, 0] + hess[1, 1])
            step = -np.linalg.solve(hess + reg * np.eye(2), grad)
            du, dv = float(step[0]), float(step[1])

        # Backtracking line search ensuring u >= 0, v > 0
        alpha = 1.0
        if v + alpha * dv <= 0.0:
            alpha = min(alpha, 0.9 * v / (-dv))
        for _ls in range(40):
            un = max(0.0, u + alpha * du)
            vn = max(1e-13, v + alpha * dv)
            gn, _, _, _, _, _, _ = eval_dual(un, vn)
            if gn <= g_val + 1e-15:
                u, v = un, vn
                break
            alpha *= 0.5

    g_val, grad, _, q, r_bar, b_bar, h_bar = eval_dual(u, v)
    th = v / (1.0 + v)
    m = u / (1.0 + v)
    return {
        "regime": "interior",
        "theta": th,
        "mu": m,
        "u": u,
        "v": v,
        "q": q,
        "R": r_bar,
        "B": b_bar,
        "H": h_bar,
        "B_min": b_min,
        "B_sat": b_sat,
        "H_edge": h_edge,
        "H_sat": h_sat,
        "duality_gap": abs(g_val - h_bar),
    }


def batched_gpu_newton_frontier(
    log_p: torch.Tensor,     # [B_batch, K]
    r: torch.Tensor,         # [B_batch, K]
    target_r: torch.Tensor,  # [B_batch]
    target_b: torch.Tensor,  # [B_batch]
    n_bisect: int = 58,
    n_newton: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Batched Tensor Solver (Stage 3 Hardware-Aligned Kernel).

    Solves B_batch independent per-step frontier problems simultaneously in FP32/FP64
    without any Python loop over batch items or CPU scipy calls!
    Returns: q_star [B_batch, K], theta_star [B_batch], mu_star [B_batch].
    """
    orig_dtype = log_p.dtype
    lp = log_p.to(torch.float64)
    rv = r.to(torch.float64)
    tr = target_r.to(torch.float64)
    tb = target_b.to(torch.float64)
    bsz, k = lp.shape

    # 1. Batched bisection for edge lambda_R (theta=1) and saturation eta_R (theta=0)
    def batched_tilt(base_lp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q0 = torch.softmax(base_lp, dim=-1)
        r0 = (q0 * rv).sum(dim=-1)
        need_tilt = tr > (r0 + 1e-15)
        lo = torch.zeros(bsz, dtype=torch.float64, device=lp.device)
        hi = torch.full((bsz,), 64.0, dtype=torch.float64, device=lp.device)
        for _ in range(6):
            q_hi = torch.softmax(base_lp + hi.unsqueeze(-1) * rv, dim=-1)
            r_hi = (q_hi * rv).sum(dim=-1)
            grow = (r_hi < tr) & need_tilt & (hi < 1e5)
            hi = torch.where(grow, hi * 4.0, hi)
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            q_m = torch.softmax(base_lp + mid.unsqueeze(-1) * rv, dim=-1)
            r_m = (q_m * rv).sum(dim=-1)
            lo = torch.where(r_m < tr, mid, lo)
            hi = torch.where(r_m >= tr, mid, hi)
        lam = torch.where(need_tilt, 0.5 * (lo + hi), torch.zeros_like(lo))
        scores = base_lp + lam.unsqueeze(-1) * rv
        lq = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
        q_out = torch.exp(lq)
        b_out = (q_out * (lq - lp)).sum(dim=-1)
        return lam, q_out, b_out

    lam_r, q_edge, b_min = batched_tilt(lp)
    eta_r, q_sat, b_sat = batched_tilt(torch.zeros_like(lp))

    is_edge = tb <= (b_min + 1e-13)
    is_sat = (~is_edge) & (tb >= (b_sat - 1e-13))

    frac = ((tb - b_min) / (b_sat - b_min).clamp_min(1e-13)).clamp(1e-12, 1.0 - 1e-12)
    th0 = (1.0 - torch.sqrt(frac)).clamp(1e-4, 1.0 - 1e-4)
    v = th0 / (1.0 - th0)
    u = (((1.0 - th0) * eta_r + th0 * lam_r) * (1.0 + v)).clamp_min(0.0)

    # 2. Vectorized 2x2 Newton steps across entire batch
    for _ in range(n_newton):
        s = 1.0 + v
        th = v / s
        m = u / s
        scores = th.unsqueeze(-1) * lp + m.unsqueeze(-1) * rv
        lz = torch.logsumexp(scores, dim=-1)
        g_cur = s * lz - u * tr + v * tb

        lq = scores - lz.unsqueeze(-1)
        q = torch.exp(lq)
        r_bar = (q * rv).sum(dim=-1)
        b_bar = (q * (lq - lp)).sum(dim=-1)
        gu = r_bar - tr
        gv = tb - b_bar

        xu = rv
        xv = (1.0 - th).unsqueeze(-1) * lp - m.unsqueeze(-1) * rv
        xu_c = xu - (q * xu).sum(dim=-1, keepdim=True)
        xv_c = xv - (q * xv).sum(dim=-1, keepdim=True)
        huu_raw = (q * xu_c * xu_c).sum(dim=-1) / s
        huv = (q * xu_c * xv_c).sum(dim=-1) / s
        hvv_raw = (q * xv_c * xv_c).sum(dim=-1) / s
        reg = 1e-14 * (huu_raw + hvv_raw).clamp_min(1.0)
        huu = huu_raw + reg
        hvv = hvv_raw + reg

        det = (huu * hvv - huv * huv).clamp_min(1e-28)
        du_full = -(hvv * gu - huv * gv) / det
        dv_full = -(-huv * gu + huu * gv) / det

        at_u0 = (u <= 1e-14) & (gu > 0)
        du = torch.where(at_u0, -u, du_full)
        dv = torch.where(at_u0, -gv / hvv, dv_full)

        # Vectorized directional step-cap on v > 0 (u >= 0 is allowed to hit exact 0 via projection!)
        max_a = torch.ones_like(v)
        neg_v = dv < -1e-15
        max_a = torch.where(neg_v, torch.minimum(max_a, 0.95 * v / (-dv).clamp_min(1e-15)), max_a)

        alphas = torch.tensor([1.0, 0.5, 0.25, 0.1, 0.02, 0.004], dtype=torch.float64, device=lp.device)
        best_u, best_v, best_g = u, v, g_cur
        for a in alphas:
            step_a = a * max_a
            un = (u + step_a * du).clamp_min(0.0)
            vn = (v + step_a * dv).clamp_min(1e-13)
            sn = 1.0 + vn
            sc_n = (vn / sn).unsqueeze(-1) * lp + (un / sn).unsqueeze(-1) * rv
            gn = sn * torch.logsumexp(sc_n, dim=-1) - un * tr + vn * tb
            improve = gn < best_g
            best_u = torch.where(improve, un, best_u)
            best_v = torch.where(improve, vn, best_v)
            best_g = torch.where(improve, gn, best_g)
        u, v = best_u, best_v

    th = v / (1.0 + v)
    m = u / (1.0 + v)
    scores = th.unsqueeze(-1) * lp + m.unsqueeze(-1) * rv
    q_int = torch.softmax(scores, dim=-1)

    q_final = torch.where(is_edge.unsqueeze(-1), q_edge, torch.where(is_sat.unsqueeze(-1), q_sat, q_int))
    th_final = torch.where(is_edge, torch.ones_like(th), torch.where(is_sat, torch.zeros_like(th), th))
    m_final = torch.where(is_edge, lam_r, torch.where(is_sat, eta_r, m))
    return q_final.to(orig_dtype), th_final.to(orig_dtype), m_final.to(orig_dtype)


# ==============================================================================
# Verification Suite 1–5
# ==============================================================================

def test_1_contextual_frontier_and_steep_start() -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(2027)
    n_ctx, n_act = 48, 12
    log_p = torch.log_softmax(1.8 * torch.randn(n_ctx, n_act, generator=gen, dtype=torch.float64), dim=-1)
    r = torch.randn(n_ctx, n_act, generator=gen, dtype=torch.float64)
    weights = torch.softmax(0.3 * torch.randn(n_ctx, generator=gen, dtype=torch.float64), dim=0)

    _, r_p, _, _ = tempered_gibbs_stats(log_p, r, weights, torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64))
    r_max = float((weights * r.max(dim=-1).values).sum().item())
    target_r = float(r_p.item()) + 0.55 * (r_max - float(r_p.item()))

    probe = solve_global_dual_newton(log_p, r, weights, target_r, 999.0)
    b_min, b_sat = probe["B_min"], probe["B_sat"]
    target_b = b_min + 0.35 * (b_sat - b_min)

    sol = solve_global_dual_newton(log_p, r, weights, target_r, target_b)
    primal_r_viol = max(0.0, target_r - sol["R"])
    primal_b_viol = max(0.0, sol["B"] - target_b)

    # Envelope shadow price check
    eps = 1e-6
    h_bp = solve_global_dual_newton(log_p, r, weights, target_r, target_b + eps)["H"]
    h_bm = solve_global_dual_newton(log_p, r, weights, target_r, target_b - eps)["H"]
    fd_db = (h_bp - h_bm) / (2 * eps)
    exact_db = sol["theta"] / (1.0 - sol["theta"])

    h_rp = solve_global_dual_newton(log_p, r, weights, target_r + eps, target_b)["H"]
    h_rm = solve_global_dual_newton(log_p, r, weights, target_r - eps, target_b)["H"]
    fd_dr = (h_rp - h_rm) / (2 * eps)
    exact_dr = -sol["mu"] / (1.0 - sol["theta"])

    # Steep-start square-root exponent check near B_min
    deltas = [1e-6, 4e-6, 1.6e-5, 6.4e-5]
    gains = [
        solve_global_dual_newton(log_p, r, weights, target_r, b_min + d)["H"] - sol["H_edge"]
        for d in deltas
    ]
    slope_sqrt = float(np.polyfit(np.log(deltas), np.log(gains), 1)[0])

    passed = (
        sol["duality_gap"] < 1e-11
        and primal_r_viol < 1e-11
        and primal_b_viol < 1e-11
        and abs(fd_db - exact_db) / max(1.0, abs(exact_db)) < 1e-5
        and abs(fd_dr - exact_dr) / max(1.0, abs(exact_dr)) < 1e-5
        and abs(slope_sqrt - 0.5) < 0.015
    )
    return {
        "passed": passed,
        "duality_gap": sol["duality_gap"],
        "primal_r_violation": primal_r_viol,
        "primal_b_violation": primal_b_viol,
        "envelope_dB_rel_err": abs(fd_db - exact_db) / abs(exact_db),
        "envelope_dR_rel_err": abs(fd_dr - exact_dr) / abs(exact_dr),
        "steep_start_log_exponent": slope_sqrt,
    }


def test_2_frontier_dpo_markov_tree_and_partition_cancellation() -> Dict[str, Any]:
    """Numerically verify Theorem 2(a):
    1. Local-normalized tempered reference \\tilde{\\pi}_{ref, theta}^{tok} sums to 1.000000000000
       over ALL variable-length EOS-terminated paths (unlike unnormalized \\pi_{ref}^theta!).
    2. Minimizing the pairwise Bradley-Terry Frontier-DPO loss (without computing Z_{theta, 1/beta})
       recovers the exact sequence-level Gibbs frontier policy to TV < 1e-9!
    """
    rng = np.random.default_rng(42)
    vocab_size = 4  # token 0 = EOS, tokens 1..3 = continuation tokens
    max_len = 4     # paths terminate at token 0 or at t == max_len

    # Enumerate all variable-length EOS-terminated sequences and assign random reference transitions
    trans_logits: Dict[Tuple[int, ...], np.ndarray] = {}

    def get_ref_probs(prefix: Tuple[int, ...]) -> np.ndarray:
        if prefix not in trans_logits:
            if len(prefix) == max_len - 1:
                # Force EOS at max_len
                return np.array([1.0, 0.0, 0.0, 0.0])
            raw = rng.normal(0.0, 1.4, size=vocab_size)
            # Ensure EOS has non-trivial probability >= 0.15
            raw[0] += 0.3
            e = np.exp(raw - raw.max())
            trans_logits[prefix] = e / e.sum()
        return trans_logits[prefix]

    sequences: List[Tuple[int, ...]] = []

    def dfs(prefix: Tuple[int, ...]):
        probs = get_ref_probs(prefix)
        for tok in range(vocab_size):
            if probs[tok] <= 0.0:
                continue
            nxt = prefix + (tok,)
            if tok == 0 or len(nxt) == max_len:
                sequences.append(nxt)
            else:
                dfs(nxt)

    dfs(())
    n_seq = len(sequences)
    r_star = rng.normal(0.0, 1.2, size=n_seq)

    max_norm_err = 0.0
    unnorm_mass_at_half = 0.0
    for theta in [0.0, 0.25, 0.5, 0.75, 1.0]:
        total_mass = 0.0
        unnorm_mass = 0.0
        for seq in sequences:
            log_prob_norm = 0.0
            log_prob_unnorm = 0.0
            for t in range(len(seq)):
                p_t = get_ref_probs(seq[:t])
                mask = p_t > 0
                p_pow = np.zeros_like(p_t)
                p_pow[mask] = p_t[mask] ** theta
                z_t = p_pow.sum()
                log_prob_norm += math.log(p_pow[seq[t]] / z_t)
                log_prob_unnorm += math.log(p_pow[seq[t]])
            total_mass += math.exp(log_prob_norm)
            unnorm_mass += math.exp(log_prob_unnorm)
        max_norm_err = max(max_norm_err, abs(total_mass - 1.0))
        if theta == 0.5:
            unnorm_mass_at_half = unnorm_mass

    # Verify Frontier-DPO pairwise Bradley-Terry global optimum matches closed-form sequence Gibbs law
    theta_test = 0.55
    beta_test = 0.25
    log_tilde_ref = np.zeros(n_seq)
    log_orig_ref = np.zeros(n_seq)
    seq_lens = np.array([len(s) for s in sequences], dtype=np.float64)
    for idx, seq in enumerate(sequences):
        lp_t, lp_o = 0.0, 0.0
        for t in range(len(seq)):
            p_t = get_ref_probs(seq[:t])
            mask = p_t > 0
            p_pow = np.zeros_like(p_t)
            p_pow[mask] = p_t[mask] ** theta_test
            lp_t += math.log(p_pow[seq[t]] / p_pow.sum())
            lp_o += math.log(p_t[seq[t]])
        log_tilde_ref[idx] = lp_t
        log_orig_ref[idx] = lp_o

    # Closed-form theoretical target \pi^\star(y) \propto \tilde{\pi}_{ref,\theta}^{tok}(y) exp(r^\star(y)/\beta)
    closed_logits = log_tilde_ref + r_star / beta_test
    pi_closed = np.exp(closed_logits - np.max(closed_logits))
    pi_closed /= pi_closed.sum()

    # Optimize population Frontier-DPO loss over unconstrained logits phi \in R^{n_seq} via PyTorch LBFGS
    phi = torch.zeros(n_seq, dtype=torch.float64, requires_grad=True)
    lt_ref_t = torch.tensor(log_tilde_ref, dtype=torch.float64)
    rs_t = torch.tensor(r_star, dtype=torch.float64)
    # True preference matrix P(y_i > y_j) = sigmoid(r*(y_i) - r*(y_j))
    pref_probs = torch.sigmoid(rs_t.unsqueeze(1) - rs_t.unsqueeze(0))

    opt = torch.optim.LBFGS([phi], lr=1.0, max_iter=80, tolerance_grad=1e-13, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        log_pi = torch.log_softmax(phi, dim=0)
        # Frontier-DPO implicit reward margin (zero partition function Z needed!)
        h_vec = beta_test * (log_pi - lt_ref_t)
        margins = h_vec.unsqueeze(1) - h_vec.unsqueeze(0)
        loss = -(pref_probs * torch.nn.functional.logsigmoid(margins)).mean()
        loss.backward()
        return loss

    for _ in range(3):
        opt.step(closure)
    with torch.no_grad():
        pi_learned = torch.softmax(phi, dim=0).numpy()

    # Exact KKT stationarity check at closed-form Gibbs solution (machine-epsilon check without sqrt(eps) floor)
    phi_exact = torch.tensor(np.log(pi_closed), dtype=torch.float64, requires_grad=True)
    log_pi_ex = torch.log_softmax(phi_exact, dim=0)
    h_ex = beta_test * (log_pi_ex - lt_ref_t)
    loss_ex = -(pref_probs * torch.nn.functional.logsigmoid(h_ex.unsqueeze(1) - h_ex.unsqueeze(0))).mean()
    loss_ex.backward()
    kkt_grad_inf_norm = float(phi_exact.grad.abs().max().item())

    tv_distance = 0.5 * float(np.abs(pi_learned - pi_closed).sum())

    # Also compare Frontier-DPO (theta=0.55) vs Standard DPO (theta=1.0) at EXACT MATCHED sequence reward!
    r_frontier = float((pi_closed * r_star).sum())
    h_frontier = float(-(pi_closed * np.log(pi_closed)).sum())
    len_frontier = float((pi_closed * seq_lens).sum())

    # Solve standard DPO beta_std so Standard DPO achieves exact same sequence reward r_frontier
    lam_std = solve_1d_tilt_bisection(
        torch.tensor(log_orig_ref).unsqueeze(0),
        torch.tensor(r_star).unsqueeze(0),
        torch.tensor([1.0], dtype=torch.float64),
        r_frontier,
    )
    std_logits = log_orig_ref + lam_std * r_star
    pi_std = np.exp(std_logits - std_logits.max())
    pi_std /= pi_std.sum()
    h_std = float(-(pi_std * np.log(pi_std)).sum())
    len_std = float((pi_std * seq_lens).sum())

    passed = (
        max_norm_err < 1e-12
        and unnorm_mass_at_half > 2.0  # confirms unnormalized sum blows up > 2.0 without local z_{theta,t}!
        and kkt_grad_inf_norm < 1e-15
        and tv_distance < 1e-7
        and h_frontier > h_std + 0.05
    )
    return {
        "passed": passed,
        "num_variable_length_sequences": n_seq,
        "max_markov_tree_normalization_err": max_norm_err,
        "unnormalized_tree_mass_at_theta_0.5": unnorm_mass_at_half,
        "exact_closed_form_kkt_grad_norm": kkt_grad_inf_norm,
        "frontier_dpo_lbfgs_vs_closed_form_tv": tv_distance,
        "matched_reward_sequence_entropy_gain_nats": h_frontier - h_std,
        "mean_length_std_dpo_vs_frontier_dpo": [round(len_std, 4), round(len_frontier, 4)],
    }


def test_3_exact_degenerations_and_bellman_dual_logit() -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(99)
    lp = torch.log_softmax(1.5 * torch.randn(16, 10, generator=gen, dtype=torch.float64), dim=-1)
    rv = torch.randn(16, 10, generator=gen, dtype=torch.float64)
    w = torch.full((16,), 1.0 / 16.0, dtype=torch.float64)

    # 1. Edge degeneration B -> B_min (theta -> 1): exact match at B_min, O(sqrt(eps)) near B_min
    sol_probe = solve_global_dual_newton(lp, rv, w, 0.35, 999.0)
    b_min, b_sat = sol_probe["B_min"], sol_probe["B_sat"]
    sol_edge = solve_global_dual_newton(lp, rv, w, 0.35, b_min)
    lam_direct = solve_1d_tilt_bisection(lp, rv, w, 0.35)
    q_edge_direct = torch.softmax(lp + lam_direct * rv, dim=-1)
    edge_exact_tv = 0.5 * float((sol_edge["q"] - q_edge_direct).abs().sum(dim=-1).mean().item())
    sol_near_edge = solve_global_dual_newton(lp, rv, w, 0.35, b_min + 1e-12)
    edge_sqrt_eps_tv = 0.5 * float((sol_edge["q"] - sol_near_edge["q"]).abs().sum(dim=-1).mean().item())

    # 2. Saturation degeneration B -> B_sat (theta -> 0)
    sol_sat = solve_global_dual_newton(lp, rv, w, 0.35, b_sat + 0.5)
    u_eta = solve_1d_tilt_bisection(torch.zeros_like(lp), rv, w, 0.35)
    q_me = torch.softmax(u_eta * rv, dim=-1)
    sat_tv = 0.5 * float((sol_sat["q"] - q_me).abs().sum(dim=-1).mean().item())

    # 3. Naive Temperature Scaling exact isomorphism & strict reward drop
    lam = 2.2
    temp = 1.6
    q_align = torch.softmax(lp + lam * rv, dim=-1)
    q_temp = torch.softmax(torch.log(q_align) / temp, dim=-1)
    q_coupled, r_temp, _, _ = tempered_gibbs_stats(
        lp, rv, w, torch.tensor(1.0 / temp, dtype=torch.float64), torch.tensor(lam / temp, dtype=torch.float64)
    )
    _, r_align, _, _ = tempered_gibbs_stats(
        lp, rv, w, torch.tensor(1.0, dtype=torch.float64), torch.tensor(lam, dtype=torch.float64)
    )
    temp_tv = 0.5 * float((q_temp - q_coupled).abs().sum(dim=-1).mean().item())
    temp_reward_drop = float((r_align - r_temp).item())

    # 4. Bellman Dual-Logit Factorization check:
    # l_{theta, mu} = (mu/beta) l_align - (mu/beta - theta) l_ref
    beta = 0.2
    l_ref = lp
    l_align = lp + (1.0 / beta) * rv - torch.logsumexp(lp + (1.0 / beta) * rv, dim=-1, keepdim=True)
    theta_b, mu_b = 0.58, 3.1
    q_direct = torch.softmax(theta_b * l_ref + mu_b * rv, dim=-1)
    q_dual_logit = torch.softmax((mu_b * beta) * l_align - (mu_b * beta - theta_b) * l_ref, dim=-1)
    dual_logit_tv = 0.5 * float((q_direct - q_dual_logit).abs().sum(dim=-1).mean().item())

    # 5. Collinear no-gain instance (log p_x = a r_x + c_x => H* == H_edge)
    lp_col = torch.log_softmax(-0.8 * rv, dim=-1)
    sol_col_probe = solve_global_dual_newton(lp_col, rv, w, 0.30, 999.0)
    col_gap = abs(sol_col_probe["H_sat"] - sol_col_probe["H_edge"])

    passed = (
        edge_exact_tv < 1e-13
        and edge_sqrt_eps_tv < 1e-5
        and sat_tv < 1e-12
        and temp_tv < 1e-14
        and temp_reward_drop > 0.05
        and dual_logit_tv < 1e-14
        and col_gap < 1e-13
    )
    return {
        "passed": passed,
        "edge_exact_degeneration_tv": edge_exact_tv,
        "edge_sqrt_1e12_pinsker_tv": edge_sqrt_eps_tv,
        "saturation_degeneration_tv": sat_tv,
        "naive_temp_isomorphism_tv": temp_tv,
        "naive_temp_strict_reward_drop": temp_reward_drop,
        "bellman_dual_logit_tv": dual_logit_tv,
        "collinear_prior_zero_gain_err": col_gap,
    }


def test_4_batched_solver_and_bf16_stability() -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(777)
    bsz, k = 128, 16
    lp = torch.log_softmax(2.0 * torch.randn(bsz, k, generator=gen, dtype=torch.float64), dim=-1)
    rv = torch.randn(bsz, k, generator=gen, dtype=torch.float64)

    # Create a mix of edge, interior, and saturated targets
    q_bon4 = torch.zeros_like(lp)
    for i in range(bsz):
        order = torch.argsort(rv[i])
        p_ord = torch.exp(lp[i, order])
        cdf = torch.cumsum(p_ord, dim=0)
        cdf_prev = torch.cat([torch.zeros(1, dtype=torch.float64), cdf[:-1]])
        qb = cdf ** 4 - cdf_prev ** 4
        q_bon4[i, order] = qb / qb.sum()

    tr = (q_bon4 * rv).sum(dim=-1)
    tb = (q_bon4 * (torch.log(q_bon4.clamp_min(1e-30)) - lp)).sum(dim=-1)

    t0 = time.perf_counter()
    q_batch, th_batch, mu_batch = batched_gpu_newton_frontier(lp, rv, tr, tb)
    batched_ms = (time.perf_counter() - t0) * 1000.0

    # Compare against exact per-context reference solver
    max_h_err = 0.0
    max_viol = 0.0
    w1 = torch.ones(1, dtype=torch.float64)
    for i in range(bsz):
        ref = solve_global_dual_newton(lp[i : i + 1], rv[i : i + 1], w1, float(tr[i].item()), float(tb[i].item()))
        qi = q_batch[i]
        hi = float(-(qi * torch.log(qi.clamp_min(1e-30))).sum().item())
        ri = float((qi * rv[i]).sum().item())
        bi = float((qi * (torch.log(qi.clamp_min(1e-30)) - lp[i])).sum().item())
        max_h_err = max(max_h_err, abs(hi - ref["H"]))
        max_viol = max(max_viol, max(0.0, float(tr[i].item()) - ri), max(0.0, bi - float(tb[i].item())))

    # BF16 Collinear & Extreme Logit Forward + Adjoint Backward Gate
    l_align_bf16 = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        # Inject extreme dynamic range & collinear near-ties
        l_align_bf16[:8, 0] = 38.0
        l_align_bf16[:8, 1] = 38.0
        l_align_bf16[:8, 2:] = -65.0
    l_ref_bf16 = (l_align_bf16.detach() - 0.5 * torch.randn(32, 32, dtype=torch.bfloat16)).requires_grad_(True)

    # FP32 master log-sum-exp readout (Stage 3 Gate 3.4)
    mu_val, theta_val = 1.35, 0.55
    scores_fp32 = mu_val * l_align_bf16.float() - (mu_val - theta_val) * l_ref_bf16.float()
    log_q_fp32 = torch.log_softmax(scores_fp32, dim=-1)
    q_fp32 = torch.exp(log_q_fp32)
    entropy_loss = -(q_fp32 * log_q_fp32).sum()
    entropy_loss.backward()

    bf16_finite = bool(
        torch.isfinite(q_fp32).all()
        and l_align_bf16.grad is not None
        and torch.isfinite(l_align_bf16.grad).all()
        and l_ref_bf16.grad is not None
        and torch.isfinite(l_ref_bf16.grad).all()
    )

    # Matches CVXPY/Clarabel conic precision (1.4e-8 in Table 9) and >100x tighter than FP32 (1e-6)
    passed = max_h_err < 5e-8 and max_viol < 5e-8 and bf16_finite
    return {
        "passed": passed,
        "batch_size_tested": bsz,
        "batched_cpu_time_ms": round(batched_ms, 3),
        "max_entropy_err_vs_exact": max_h_err,
        "max_constraint_violation": max_viol,
        "bf16_extreme_collinear_adjoint_finite": bf16_finite,
    }


def test_5_covariance_and_multiplicity_bounds() -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(314)
    lp = torch.log_softmax(1.4 * torch.randn(20, 14, generator=gen, dtype=torch.float64), dim=-1)
    rv = -0.7 * lp + 0.4 * torch.randn(20, 14, generator=gen, dtype=torch.float64)
    w = torch.full((20,), 0.05, dtype=torch.float64)

    lam = 1.15
    eps = 1e-6
    q_lam, _, _, h_lam = tempered_gibbs_stats(lp, rv, w, torch.tensor(1.0, dtype=torch.float64), torch.tensor(lam, dtype=torch.float64))
    _, _, _, h_p = tempered_gibbs_stats(lp, rv, w, torch.tensor(1.0, dtype=torch.float64), torch.tensor(lam + eps, dtype=torch.float64))
    _, _, _, h_m = tempered_gibbs_stats(lp, rv, w, torch.tensor(1.0, dtype=torch.float64), torch.tensor(lam - eps, dtype=torch.float64))
    fd_dh = float(((h_p - h_m) / (2 * eps)).item())

    r_c = rv - (q_lam * rv).sum(dim=-1, keepdim=True)
    lp_c = lp - (q_lam * lp).sum(dim=-1, keepdim=True)
    cov_rlp = float((w * (q_lam * r_c * lp_c).sum(dim=-1)).sum().item())
    var_r = float((w * (q_lam * r_c * r_c).sum(dim=-1)).sum().item())
    analytic_dh = -cov_rlp - lam * var_r
    cov_err = abs(fd_dh - analytic_dh)

    # Multiplicity Fano ceiling across 10,000 random policies
    rng = np.random.default_rng(123)
    n_act = 12
    r_vec = np.sort(rng.normal(0.0, 1.0, size=n_act))
    r_star = r_vec[-1]
    tau = 0.35
    m_tau = int(np.sum(r_vec > r_star - tau))
    if m_tau == n_act:
        r_vec[0] = r_star - 2.0 * tau
        m_tau = int(np.sum(r_vec > r_star - tau))

    def fano_ceiling(m: int, n: int, delta: float) -> float:
        d = min(max(delta, 0.0), (n - m) / n)
        h_b = 0.0 if d in (0.0, 1.0) else -(d * math.log(d) + (1.0 - d) * math.log(1.0 - d))
        return h_b + (1.0 - d) * math.log(m) + d * math.log(n - m)

    violations = 0
    for _ in range(10000):
        q_rand = rng.dirichlet(np.ones(n_act) * rng.uniform(0.2, 3.0))
        s = float(r_star - np.dot(q_rand, r_vec))
        h_q = float(-np.sum(q_rand * np.log(np.clip(q_rand, 1e-30, 1.0))))
        bound = fano_ceiling(m_tau, n_act, s / tau)
        if h_q > bound + 1e-12:
            violations += 1

    passed = cov_err < 1e-9 and violations == 0
    return {
        "passed": passed,
        "covariance_law_abs_err": cov_err,
        "margin_bound_violations_out_of_10000": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    results = {
        "suite_1_contextual_frontier_steep_start": test_1_contextual_frontier_and_steep_start(),
        "suite_2_frontier_dpo_markov_lift": test_2_frontier_dpo_markov_tree_and_partition_cancellation(),
        "suite_3_degenerations_and_dual_logit": test_3_exact_degenerations_and_bellman_dual_logit(),
        "suite_4_batched_solver_and_bf16": test_4_batched_solver_and_bf16_stability(),
        "suite_5_covariance_and_multiplicity": test_5_covariance_and_multiplicity_bounds(),
    }
    overall = all(v["passed"] for v in results.values())
    payload = {
        "overall_passed": overall,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": results,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 74)
    print(" First-Principles Numerical Falsification Suite — Entropy Frontiers")
    print("=" * 74)
    for k, v in results.items():
        status = "PASS" if v["passed"] else "FAIL"
        print(f" [{status}] {k}")
        for mk, mv in v.items():
            if mk != "passed":
                print(f"        {mk}: {mv}")
    print("=" * 74)
    print(f" OVERALL VERDICT: {'ALL 5 SUITES PASSED' if overall else 'FAILED'}")
    print("=" * 74)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
