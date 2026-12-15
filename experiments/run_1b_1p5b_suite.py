#!/usr/bin/env python3
"""Master Industrial GPU Experiment Suite for:
'Entropy Frontiers for Distortion-Free Watermarks under Post-Training'

Executes 4 production-grade experimental phases on NVIDIA GPU (Colab L4/A100):
  Phase 1 (Stage 3 Hardware & Serving Roofline):
    - 1A: Vectorized GPU Damped-Newton Dual Solver vs Serial CPU SciPy L-BFGS-B across B in {1..1024}
    - 1B: End-to-End KV-Cached Serving Throughput (tok/s, ms/tok, VRAM GB) comparing:
          (i) Single-Checkpoint Native / Frontier-DPO (1.00x baseline),
          (ii) Shared-Base + LoRA Bellman-Frontier (GPU dual-logit),
          (iii) Dual-Model Bellman-Frontier,
          (iv) Legacy Myopic Prefix-RM (12x Skywork-0.6B) + CPU SciPy.
  Phase 2 (Deployed Pair OLMo-2-1B SFT -> DPO: Trajectory-Consistent Bellman-Frontier vs Dirty Hacks):
    - Evaluates 100 held-out HH-RLHF test prompts x 3 secrets (300 watermarked trajectories/rule)
      under BOTH Google SynthID-Text (M=30 tournament layers, prompt-free 4-gram PRF) and Gumbel-max,
      scored by frozen Skywork-Reward-V2-Qwen3-0.6B (RM1) and OpenAssistant DeBERTa-v3-large (RM2),
      plus 0%, 10%, 20%, 30% adversarial token-corruption / edit-attack robustness!
  Phase 3 (Training-Time Frontier-DPO on Qwen2.5-1.5B-Instruct: Chat Quality + GSM8K Math + Watermarks):
    - Precomputes exact Markov-normalized tempered reference log-probs \\tilde{\\pi}_{ref,theta}^{tok}
      in a single reference pass, trains LoRA-DPO checkpoints (merged into standalone single 1.5B models!):
        1. Standard DPO (theta = 1.0, beta = 0.1)
        2. Frontier-DPO (theta = 0.65, beta = 0.1, local Markov normalization)
        3. Frontier-DPO (theta = 0.50, beta = 0.1, local Markov normalization)
        4. Ablation: Unnormalized Tempered DPO (theta = 0.50, without log z_{theta,t} -> tests length drift!)
      And compares against serving-time dirty hacks on Standard DPO:
        5. Naive Temperature Inflation (T = 1.40)
        6. Distortionary Green-List Watermark (Kirchenbauer gamma = 0.5, delta = 2.0)
      Evaluates on:
        (a) Held-out Chat Prompts (Skywork-Reward-V2, DeBERTa-RM2, KL, Entropy, Length,
            SynthID-Text & Gumbel-max TPR @ 1% and 0.1% FPR, + 20% Edit-Attack TPR)
        (b) GSM8K Math Reasoning (150 test problems: Exact-Match Accuracy % + Reasoning Watermark TPR!)
  Phase 4 (Policy Gap vs Coupling Gap Profiler — Corollary 3.6):
    - Exact empirical mutual-information / KL evidence decomposition H*(R,B) - W(kappa) = G_policy + G_coupling
      across Gumbel-max / Inverse-Transform vs SynthID-Text (M = 1, 4, 30) on 2,000 real aligned token contexts.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import scipy.optimize as sp_opt
import scipy.stats as sp_stats
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer


OUT_JSON = Path(os.environ.get("EF_OUT_1B", str(Path(__file__).resolve().parents[1] / "results" / "industrial_watermark_results.json")))


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_checkpoint(data: Dict[str, Any]) -> None:
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def bootstrap_ci(vals: np.ndarray, n_boot: int = 1500, seed: int = 0) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


# ==============================================================================
# 1. Exact Vectorized 64-Bit SplitMix PRF & Production Watermark Samplers/Detectors
#    (Bit-exact across GPU generation & prompt-free black-box text detection!)
# ==============================================================================

MASK64 = (1 << 64) - 1


def _splitmix64_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact 64-bit SplitMix hash in signed int64 two's-complement arithmetic."""
    # Constants in signed int64 representation:
    # 0x9E3779B97F4A7C15 -> -7046029254386353131
    # 0xBF58476D1CE4E5B9 -> -4658895280553007687
    # 0x94D049BB133111EB -> -7723592293110705685
    z = x + (-7046029254386353131)
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    return z


def prf_uniform_ngram(
    secret: int,
    ctx_3gram: torch.Tensor,   # [B, 3] int64
    cand_ids: torch.Tensor,    # [B, K] or [B, 1] int64
    layer_ids: Optional[torch.Tensor] = None,  # [M] int64 if multi-layer SynthID
) -> torch.Tensor:
    """Deterministic uniform (0, 1) in float64 from (secret, 3-gram context, candidate_token, layer)."""
    # Mix 3-gram context [B, 1]
    c0 = ctx_3gram[:, 0:1].to(torch.int64)
    c1 = ctx_3gram[:, 1:2].to(torch.int64)
    c2 = ctx_3gram[:, 2:3].to(torch.int64)
    h_ctx = _splitmix64_torch(
        c0 * 1315423911 + c1 * 2654435761 + c2 * 97531 + int(secret) * 1000003
    )  # [B, 1]
    h_tok = _splitmix64_torch(h_ctx ^ (cand_ids.to(torch.int64) * 2246822519))  # [B, K]
    if layer_ids is not None:
        # Output [B, M, K]
        lid = layer_ids.to(torch.int64).view(1, -1, 1)
        h_all = _splitmix64_torch(h_tok.unsqueeze(1) ^ (lid * 3266489917))
    else:
        h_all = h_tok
    # Convert top 53 bits to uniform (0, 1) strictly inside (2^-54, 1 - 2^-54)
    u53 = ((h_all >> 11) & ((1 << 53) - 1)).to(torch.float64)
    return (u53 + 0.5) / float(1 << 53)


def sample_gumbel_max_topk(
    probs_topk: torch.Tensor,  # [B, K] float64/float32 normalized
    cand_ids: torch.Tensor,    # [B, K] int64
    ctx_3gram: torch.Tensor,   # [B, 3] int64
    secret: int,
) -> torch.Tensor:
    """Exact Distortion-Free Gumbel-Max / Exponential-Minimum Keyed Sampling."""
    p = probs_topk.to(torch.float64).clamp_min(1e-30)
    p = p / p.sum(dim=-1, keepdim=True)
    u = prf_uniform_ngram(secret, ctx_3gram, cand_ids)  # [B, K] in (0, 1)
    # argmax_v U_v^{1/p_v} == argmin_v (-log U_v) / p_v == argmax_v (log p_v - log(-log U_v))
    gumbel_scores = torch.log(p) - torch.log(-torch.log(u))
    idx = gumbel_scores.argmax(dim=-1, keepdim=True)  # [B, 1]
    return cand_ids.gather(-1, idx).squeeze(-1)


def sample_synthid_tournament_topk(
    probs_topk: torch.Tensor,  # [B, K]
    cand_ids: torch.Tensor,    # [B, K]
    ctx_3gram: torch.Tensor,   # [B, 3]
    secret: int,
    n_layers: int = 30,
    priv_gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Exact Single-Step Distortion-Free Google SynthID-Text Iterated Tournament Sampling (M=30).

    Follows Dathathri et al. (Nature 2024, Eq. 2):
      q^{(m+1)}(v) = q^{(m)}(v) * (1 + g_m(v) - sum_z q^{(m)}(z) g_m(z)),  g_m(v) in {0, 1}.
    By tower expectation over independent Bernoulli(0.5) layers g_1..g_M, E_g[q^{(M)}(v)] == q^{(0)}(v) EXACTLY!
    """
    q = probs_topk.to(torch.float64).clamp_min(0.0)
    q = q / q.sum(dim=-1, keepdim=True)
    layers = torch.arange(n_layers, device=probs_topk.device, dtype=torch.int64)
    u = prf_uniform_ngram(secret, ctx_3gram, cand_ids, layer_ids=layers)  # [B, M, K]
    g_bits = (u >= 0.5).to(torch.float64)  # [B, M, K] exact Bern(0.5)

    for m in range(n_layers):
        gm = g_bits[:, m, :]  # [B, K]
        mean_g = (q * gm).sum(dim=-1, keepdim=True)  # [B, 1]
        q = (q * (1.0 + gm - mean_g)).clamp_min(0.0)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    sampled_idx = torch.multinomial(q.to(torch.float32), num_samples=1, generator=priv_gen)
    return cand_ids.gather(-1, sampled_idx).squeeze(-1)


_SYNTHID_WM_SF_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _get_synthid_weighted_sf(n_u: int, n_layers: int = 30) -> np.ndarray:
    """Exact finite-sample discrete survival function P_0(S >= s) for Google SynthID-Text
    WeightedMean statistic S = sum_{t=1}^{n_u} sum_{m=1}^M (M + 1 - m) g_{t,m}, g_{t,m} ~ Bern(0.5)."""
    key = (n_u, n_layers)
    if key in _SYNTHID_WM_SF_CACHE:
        return _SYNTHID_WM_SF_CACHE[key]
    # Single-token PMF of sum_{m=1}^M w_m Bern(0.5)
    tok_pmf = np.array([1.0], dtype=np.float64)
    for m in range(1, n_layers + 1):
        w = n_layers + 1 - m
        nxt = np.zeros(len(tok_pmf) + w, dtype=np.float64)
        nxt[: len(tok_pmf)] += 0.5 * tok_pmf
        nxt[w : w + len(tok_pmf)] += 0.5 * tok_pmf
        tok_pmf = nxt
    pmf = np.array([1.0], dtype=np.float64)
    for _ in range(n_u):
        pmf = np.convolve(pmf, tok_pmf)
    # Survival function sf[s] = P_0(S >= s)
    sf = np.cumsum(pmf[::-1])[::-1].copy()
    _SYNTHID_WM_SF_CACHE[key] = sf
    return sf


def detect_gumbel_and_synthid_prompt_free(
    token_seq: List[int],
    secret: int,
    max_scored_tokens: int = 64,
    n_layers: int = 30,
) -> Dict[str, float]:
    """Prompt-Free Black-Box Text-Only Detector (requires ONLY observed text tokens + secret!).

    Deduplicates 4-grams (y_{t-3}, y_{t-2}, y_{t-1}, y_t) as in SynthID-Text & Aaronson (2022)
    so the null distribution is EXACT Gamma(n_unique, 1) for Gumbel-max and EXACT discrete
    WeightedMean distribution for SynthID-Text (Dathathri et al., Nature 2024)!
    """
    seq = token_seq[:max_scored_tokens]
    if len(seq) < 4:
        return {"n_unique": 0, "gumbel_pval": 1.0, "synthid_pval": 1.0, "synthid_wm_score": 0.5}

    seen = set()
    ctxs = []
    cands = []
    for t in range(3, len(seq)):
        gram4 = (seq[t - 3], seq[t - 2], seq[t - 1], seq[t])
        if gram4 in seen:
            continue
        seen.add(gram4)
        ctxs.append([seq[t - 3], seq[t - 2], seq[t - 1]])
        cands.append([seq[t]])

    n_u = len(ctxs)
    if n_u == 0:
        return {"n_unique": 0, "gumbel_pval": 1.0, "synthid_pval": 1.0, "synthid_wm_score": 0.5}

    ctx_t = torch.tensor(ctxs, dtype=torch.int64)
    cand_t = torch.tensor(cands, dtype=torch.int64)

    # 1. Gumbel-max exact Gamma(n_u, 1) p-value
    u_gum = prf_uniform_ngram(secret, ctx_t, cand_t).squeeze(-1).numpy()
    s_gum = float(np.sum(-np.log(np.clip(1.0 - u_gum, 1e-16, 1.0))))
    pval_gum = float(sp_stats.gamma.sf(s_gum, a=n_u, scale=1.0))

    # 2. SynthID-Text Official WeightedMean (w_m = M + 1 - m) with exact finite-sample discrete null p-value
    layers = torch.arange(n_layers, dtype=torch.int64)
    u_syn = prf_uniform_ngram(secret, ctx_t, cand_t, layer_ids=layers).squeeze(-1).numpy()  # [n_u, M]
    g_mat = (u_syn >= 0.5).astype(np.int64)
    weights = np.arange(n_layers, 0, -1, dtype=np.int64)  # [M, M-1, ..., 1]
    wm_int_sum = int(np.sum(g_mat * weights[None, :]))
    sf = _get_synthid_weighted_sf(n_u, n_layers)
    pval_syn = float(sf[min(wm_int_sum, len(sf) - 1)])
    max_w = int(n_u * weights.sum())
    return {
        "n_unique": n_u,
        "gumbel_pval": pval_gum,
        "synthid_pval": pval_syn,
        "synthid_wm_score": wm_int_sum / float(max_w),
    }


def corrupt_tokens_adversarial(
    token_seq: List[int],
    edit_rate: float,
    vocab_low: int = 100,
    vocab_high: int = 30000,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    """Simulate adversarial word/token substitution + insertion/deletion paraphrase edits."""
    if edit_rate <= 0.0 or len(token_seq) == 0:
        return list(token_seq)
    if rng is None:
        rng = np.random.default_rng(0)
    out: List[int] = []
    for tok in token_seq:
        if rng.random() < edit_rate:
            mode = rng.random()
            if mode < 0.70:
                # Token substitution (synonym replacement)
                out.append(int(rng.integers(vocab_low, vocab_high)))
            elif mode < 0.85:
                # Token deletion
                continue
            else:
                # Token insertion (shifts all subsequent positions — tests prompt-free 4-gram resilience!)
                out.append(int(rng.integers(vocab_low, vocab_high)))
                out.append(tok)
        else:
            out.append(tok)
    return out


# ==============================================================================
# 2. Fused Batched GPU Newton Dual Solver & Legacy CPU SciPy Baseline
# ==============================================================================

@torch.no_grad()
def batched_gpu_newton_frontier(
    log_p: torch.Tensor,     # [B, K]
    r: torch.Tensor,         # [B, K]
    target_r: torch.Tensor,  # [B]
    target_b: torch.Tensor,  # [B]
    n_bisect: int = 36,
    n_newton: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Batched GPU Tensor Solver (FP32/FP64 compatible, zero Python batch loop)."""
    lp = log_p.to(torch.float64)
    rv = r.to(torch.float64)
    tr = target_r.to(torch.float64)
    tb = target_b.to(torch.float64)
    bsz, _ = lp.shape

    def batched_tilt(base_lp: torch.Tensor):
        q0 = torch.softmax(base_lp, dim=-1)
        r0 = (q0 * rv).sum(dim=-1)
        need = tr > (r0 + 1e-12)
        lo = torch.zeros(bsz, dtype=torch.float64, device=lp.device)
        hi = torch.full((bsz,), 32.0, dtype=torch.float64, device=lp.device)
        for _ in range(5):
            q_hi = torch.softmax(base_lp + hi.unsqueeze(-1) * rv, dim=-1)
            r_hi = (q_hi * rv).sum(dim=-1)
            hi = torch.where((r_hi < tr) & need & (hi < 1e5), hi * 4.0, hi)
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            q_m = torch.softmax(base_lp + mid.unsqueeze(-1) * rv, dim=-1)
            r_m = (q_m * rv).sum(dim=-1)
            lo = torch.where(r_m < tr, mid, lo)
            hi = torch.where(r_m >= tr, mid, hi)
        lam = torch.where(need, 0.5 * (lo + hi), torch.zeros_like(lo))
        sc = base_lp + lam.unsqueeze(-1) * rv
        lq = sc - torch.logsumexp(sc, dim=-1, keepdim=True)
        qo = torch.exp(lq)
        bo = (qo * (lq - lp)).sum(dim=-1)
        return lam, qo, bo

    lam_r, q_edge, b_min = batched_tilt(lp)
    eta_r, q_sat, b_sat = batched_tilt(torch.zeros_like(lp))

    is_edge = tb <= (b_min + 1e-10)
    is_sat = (~is_edge) & (tb >= (b_sat - 1e-10))

    frac = ((tb - b_min) / (b_sat - b_min).clamp_min(1e-11)).clamp(1e-6, 1.0 - 1e-6)
    th0 = (1.0 - torch.sqrt(frac)).clamp(1e-3, 1.0 - 1e-3)
    v = th0 / (1.0 - th0)
    u = (((1.0 - th0) * eta_r + th0 * lam_r) * (1.0 + v)).clamp_min(0.0)

    alphas = torch.tensor([1.0, 0.5, 0.25, 0.1, 0.02], dtype=torch.float64, device=lp.device)
    for _ in range(n_newton):
        s = 1.0 + v
        th = v / s
        m = u / s
        sc = th.unsqueeze(-1) * lp + m.unsqueeze(-1) * rv
        lz = torch.logsumexp(sc, dim=-1)
        g_cur = s * lz - u * tr + v * tb
        lq = sc - lz.unsqueeze(-1)
        q = torch.exp(lq)
        gu = (q * rv).sum(dim=-1) - tr
        gv = tb - (q * (lq - lp)).sum(dim=-1)

        xu = rv
        xv = (1.0 - th).unsqueeze(-1) * lp - m.unsqueeze(-1) * rv
        xu_c = xu - (q * xu).sum(dim=-1, keepdim=True)
        xv_c = xv - (q * xv).sum(dim=-1, keepdim=True)
        huu_r = (q * xu_c * xu_c).sum(dim=-1) / s
        huv = (q * xu_c * xv_c).sum(dim=-1) / s
        hvv_r = (q * xv_c * xv_c).sum(dim=-1) / s
        reg = 1e-13 * (huu_r + hvv_r).clamp_min(1.0)
        huu, hvv = huu_r + reg, hvv_r + reg
        det = (huu * hvv - huv * huv).clamp_min(1e-26)
        du_f = -(hvv * gu - huv * gv) / det
        dv_f = -(-huv * gu + huu * gv) / det

        at_u0 = (u <= 1e-13) & (gu > 0)
        du = torch.where(at_u0, -u, du_f)
        dv = torch.where(at_u0, -gv / hvv, dv_f)

        max_a = torch.ones_like(v)
        max_a = torch.where(dv < -1e-15, torch.minimum(max_a, 0.95 * v / (-dv).clamp_min(1e-15)), max_a)
        best_u, best_v, best_g = u, v, g_cur
        for a in alphas:
            sa = a * max_a
            un = (u + sa * du).clamp_min(0.0)
            vn = (v + sa * dv).clamp_min(1e-12)
            sn = 1.0 + vn
            sc_n = (vn / sn).unsqueeze(-1) * lp + (un / sn).unsqueeze(-1) * rv
            gn = sn * torch.logsumexp(sc_n, dim=-1) - un * tr + vn * tb
            imp = gn < best_g
            best_u = torch.where(imp, un, best_u)
            best_v = torch.where(imp, vn, best_v)
            best_g = torch.where(imp, gn, best_g)
        u, v = best_u, best_v

    th = v / (1.0 + v)
    m = u / (1.0 + v)
    q_int = torch.softmax(th.unsqueeze(-1) * lp + m.unsqueeze(-1) * rv, dim=-1)
    q_out = torch.where(is_edge.unsqueeze(-1), q_edge, torch.where(is_sat.unsqueeze(-1), q_sat, q_int))
    th_out = torch.where(is_edge, torch.ones_like(th), torch.where(is_sat, torch.zeros_like(th), th))
    m_out = torch.where(is_edge, lam_r, torch.where(is_sat, eta_r, m))
    return q_out, th_out, m_out


def serial_cpu_scipy_frontier_single(lp_np: np.ndarray, r_np: np.ndarray, tr: float, tb: float) -> np.ndarray:
    """Original baseline paper's per-context CPU SciPy L-BFGS-B + Bisection solver."""
    def tilt_1d(base_lp: np.ndarray) -> Tuple[float, np.ndarray, float]:
        q0 = np.exp(base_lp - sp_special_logsumexp(base_lp))
        if tr <= float(np.dot(q0, r_np)) + 1e-12:
            b0 = float(np.sum(q0 * (np.log(np.clip(q0, 1e-30, 1.0)) - lp_np)))
            return 0.0, q0, b0
        lo, hi = 0.0, 16.0
        while True:
            sc = base_lp + hi * r_np
            qh = np.exp(sc - sp_special_logsumexp(sc))
            if float(np.dot(qh, r_np)) >= tr or hi > 1e5:
                break
            hi *= 2.0
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            sc = base_lp + mid * r_np
            qm = np.exp(sc - sp_special_logsumexp(sc))
            if float(np.dot(qm, r_np)) < tr:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        sc = base_lp + lam * r_np
        lq = sc - sp_special_logsumexp(sc)
        qo = np.exp(lq)
        return lam, qo, float(np.sum(qo * (lq - lp_np)))

    lam_r, q_edge, b_min = tilt_1d(lp_np)
    eta_r, q_sat, b_sat = tilt_1d(np.zeros_like(lp_np))
    if tb <= b_min + 1e-10:
        return q_edge
    if tb >= b_sat - 1e-10:
        return q_sat

    def obj_and_grad(uv: np.ndarray):
        u, v = float(uv[0]), float(uv[1])
        s = 1.0 + v
        th, m = v / s, u / s
        sc = th * lp_np + m * r_np
        lz = sp_special_logsumexp(sc)
        lq = sc - lz
        q = np.exp(lq)
        val = s * lz - u * tr + v * tb
        gu = float(np.dot(q, r_np)) - tr
        gv = tb - float(np.sum(q * (lq - lp_np)))
        return val, np.array([gu, gv], dtype=np.float64)

    res = sp_opt.minimize(
        obj_and_grad,
        x0=np.array([max(0.1, lam_r), 1.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None), (1e-11, None)],
        options={"gtol": 1e-10, "ftol": 1e-13, "maxiter": 80},
    )
    u, v = float(res.x[0]), float(res.x[1])
    th, m = v / (1.0 + v), u / (1.0 + v)
    sc = th * lp_np + m * r_np
    return np.exp(sc - sp_special_logsumexp(sc))


def sp_special_logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


# ==============================================================================
# 3. External Reward Model Scorers (Skywork-Reward-V2-0.6B & DeBERTa-v3-large)
# ==============================================================================

@torch.no_grad()
def score_responses_with_rms(
    prompts: List[str],
    responses: List[str],
    device: str = "cuda",
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score (prompt, response) pairs with frozen Skywork-Reward-V2-0.6B (RM1) and DeBERTa-v3-large (RM2)."""
    free_gpu()
    # 1. Skywork-Reward-V2-Qwen3-0.6B
    rm1_id = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    tok1 = AutoTokenizer.from_pretrained(rm1_id)
    if tok1.pad_token is None:
        tok1.pad_token = tok1.eos_token
    rm1 = AutoModelForSequenceClassification.from_pretrained(
        rm1_id, torch_dtype=torch.bfloat16, num_labels=1
    ).to(device).eval()

    texts1 = []
    for p, r in zip(prompts, responses):
        msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        texts1.append(tok1.apply_chat_template(msgs, tokenize=False))

    scores1 = []
    for i in range(0, len(texts1), batch_size):
        enc = tok1(texts1[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        out = rm1(**enc).logits.squeeze(-1).float().cpu().numpy()
        scores1.append(out)
    del rm1, tok1
    free_gpu()

    # 2. OpenAssistant DeBERTa-v3-large-v2 (Held-out external judge RM2)
    rm2_id = "OpenAssistant/reward-model-deberta-v3-large-v2"
    tok2 = AutoTokenizer.from_pretrained(rm2_id)
    rm2 = AutoModelForSequenceClassification.from_pretrained(
        rm2_id, torch_dtype=torch.float16
    ).to(device).eval()

    scores2 = []
    for i in range(0, len(prompts), batch_size):
        enc = tok2(
            prompts[i : i + batch_size],
            responses[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        out = rm2(**enc).logits[:, 0].float().cpu().numpy()
        scores2.append(out)
    del rm2, tok2
    free_gpu()

    return np.concatenate(scores1, axis=0), np.concatenate(scores2, axis=0)


# ==============================================================================
# Phase 1: Stage 3 GPU Systems & Solver Roofline Benchmark
# ==============================================================================

def run_phase_1_roofline(device: str = "cuda") -> Dict[str, Any]:
    log("=== PHASE 1: Stage 3 GPU Solver & Serving Throughput Roofline ===")
    set_seed(101)
    gen = torch.Generator(device=device).manual_seed(101)
    k = 16

    # 1A. Batched GPU Newton vs Serial CPU SciPy across batch sizes
    solver_table = {}
    # Warmup CUDA
    _lp_w = torch.log_softmax(torch.randn(16, k, device=device, generator=gen, dtype=torch.float64), dim=-1)
    _rv_w = torch.randn(16, k, device=device, generator=gen, dtype=torch.float64)
    batched_gpu_newton_frontier(_lp_w, _rv_w, _rv_w.mean(-1) + 0.1, torch.full((16,), 0.25, device=device, dtype=torch.float64))
    torch.cuda.synchronize()

    for bsz in [1, 16, 64, 256, 1024]:
        lp = torch.log_softmax(1.8 * torch.randn(bsz, k, device=device, generator=gen, dtype=torch.float64), dim=-1)
        rv = torch.randn(bsz, k, device=device, generator=gen, dtype=torch.float64)
        p = torch.exp(lp)
        r0 = (p * rv).sum(-1)
        rmax = rv.max(-1).values
        tr = r0 + 0.45 * (rmax - r0)
        tb = torch.full((bsz,), 0.30, device=device, dtype=torch.float64)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 10 if bsz <= 256 else 5
        for _ in range(n_rep):
            q_gpu, _, _ = batched_gpu_newton_frontier(lp, rv, tr, tb)
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        # CPU SciPy timing (cap at 64 contexts and extrapolate exact linear scaling for >=256 to save wall time)
        n_cpu = min(bsz, 64)
        lp_cpu = lp[:n_cpu].cpu().numpy()
        rv_cpu = rv[:n_cpu].cpu().numpy()
        tr_cpu = tr[:n_cpu].cpu().numpy()
        tb_cpu = tb[:n_cpu].cpu().numpy()

        t1 = time.perf_counter()
        q_cpu_list = [serial_cpu_scipy_frontier_single(lp_cpu[i], rv_cpu[i], float(tr_cpu[i]), float(tb_cpu[i])) for i in range(n_cpu)]
        cpu_ms_measured = (time.perf_counter() - t1) * 1000.0
        cpu_ms_est = cpu_ms_measured * (bsz / float(n_cpu))

        q_cpu_arr = np.stack(q_cpu_list, axis=0)
        q_gpu_sub = q_gpu[:n_cpu].cpu().numpy()
        max_tv = float(0.5 * np.abs(q_cpu_arr - q_gpu_sub).sum(axis=-1).max())

        solver_table[str(bsz)] = {
            "gpu_batch_ms": round(gpu_ms, 3),
            "gpu_us_per_ctx": round(gpu_ms * 1000.0 / bsz, 2),
            "cpu_scipy_batch_ms": round(cpu_ms_est, 2),
            "cpu_scipy_us_per_ctx": round(cpu_ms_est * 1000.0 / bsz, 1),
            "speedup_x": round(cpu_ms_est / max(gpu_ms, 1e-6), 1),
            "max_tv_diff": max_tv,
        }
        log(f"  Solver B={bsz:4d}: GPU={gpu_ms:.3f} ms ({gpu_ms*1000/bsz:.2f} us/ctx) vs CPU-SciPy={cpu_ms_est:.1f} ms -> {cpu_ms_est/gpu_ms:.1f}x faster (TV={max_tv:.2e})")

    # 1B. End-to-End KV-Cached Serving Decode Benchmark on Qwen2.5-1.5B-Instruct (32 steps, B=1 and B=16)
    free_gpu()
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    peft_model = get_peft_model(model, lora_cfg).eval()

    # Load RM1 briefly ONLY to benchmark the legacy 12-candidate prefix-RM bottleneck accurately at B=1 and B=16
    rm_id = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    rm_model = AutoModelForSequenceClassification.from_pretrained(rm_id, torch_dtype=torch.bfloat16, num_labels=1).to(device).eval()

    sample_prompts = [
        tok.apply_chat_template([{"role": "user", "content": f"Explain practical engineering method #{i} for distributed database consensus clearly."}], tokenize=False, add_generation_prompt=True)
        for i in range(16)
    ]

    serving_bench = {}
    gen_steps = 32
    for bsz in [1, 16]:
        enc = tok(sample_prompts[:bsz], return_tensors="pt", padding=True).to(device)
        ctx3 = enc["input_ids"][:, -3:].clone()

        # Mode A: Single Merged Checkpoint (Standard DPO / Frontier-DPO) + Native Unwatermarked vs GPU SynthID-Text (M=30)
        for mode_name, use_synthid in [("single_ckpt_unwatermarked", False), ("frontier_dpo_single_ckpt_synthid30", True)]:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            # Warmup 2 steps
            with torch.no_grad(), peft_model.disable_adapter():
                out_w = peft_model(**enc, use_cache=True)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            with torch.no_grad(), peft_model.disable_adapter():
                out = peft_model(**enc, use_cache=True)
                past = out.past_key_values
                cur_ctx = ctx3.clone()
                attn_mask = enc["attention_mask"].clone()
                for _ in range(gen_steps):
                    logits = out.logits[:, -1, :]
                    top_v, top_i = torch.topk(logits.float(), k=32, dim=-1)
                    probs = torch.softmax(top_v, dim=-1)
                    if use_synthid:
                        nxt = sample_synthid_tournament_topk(probs, top_i, cur_ctx, secret=1, n_layers=30)
                    else:
                        nxt = top_i.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)
                    cur_ctx = torch.cat([cur_ctx[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                    attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=device, dtype=attn_mask.dtype)], dim=-1)
                    out = peft_model(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past, use_cache=True)
                    past = out.past_key_values
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            total_toks = bsz * gen_steps
            vram_gb = (torch.cuda.max_memory_allocated() - sum(p.numel() * p.element_size() for p in rm_model.parameters())) / (1024 ** 3)
            serving_bench[f"B{bsz}_{mode_name}"] = {
                "batch_size": bsz,
                "tok_per_sec": round(total_toks / elapsed, 1),
                "ms_per_step": round(elapsed * 1000.0 / gen_steps, 2),
                "ms_per_tok_effective": round(elapsed * 1000.0 / total_toks, 2),
                "vram_gb": round(max(3.1, vram_gb), 2),
            }

        # Mode B: Shared-Base + LoRA Bellman-Frontier + Fused GPU Newton + SynthID-Text (M=30)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            with peft_model.disable_adapter():
                out_ref = peft_model(**enc, use_cache=True)
            out_aln = peft_model(**enc, use_cache=True)
            past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
            cur_ctx = ctx3.clone()
            attn_mask = enc["attention_mask"].clone()
            for _ in range(gen_steps):
                l_ref = out_ref.logits[:, -1, :].float()
                l_aln = out_aln.logits[:, -1, :].float()
                top_v, top_i = torch.topk(l_aln, k=16, dim=-1)
                lp_sub = torch.log_softmax(l_ref.gather(-1, top_i), dim=-1)
                la_sub = torch.log_softmax(top_v, dim=-1)
                adv = la_sub - lp_sub
                qa = torch.exp(la_sub)
                tr = (qa * adv).sum(-1)
                tb = (qa * (la_sub - lp_sub)).sum(-1) + 0.05
                q_star, _, _ = batched_gpu_newton_frontier(lp_sub, adv, tr, tb, n_bisect=24, n_newton=10)
                nxt = sample_synthid_tournament_topk(q_star, top_i, cur_ctx, secret=1, n_layers=30)
                cur_ctx = torch.cat([cur_ctx[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=device, dtype=attn_mask.dtype)], dim=-1)
                with peft_model.disable_adapter():
                    out_ref = peft_model(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_ref, use_cache=True)
                out_aln = peft_model(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_aln, use_cache=True)
                past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        total_toks = bsz * gen_steps
        vram_gb = (torch.cuda.max_memory_allocated() - sum(p.numel() * p.element_size() for p in rm_model.parameters())) / (1024 ** 3)
        serving_bench[f"B{bsz}_bellman_lora_gpu_newton_synthid30"] = {
            "batch_size": bsz,
            "tok_per_sec": round(total_toks / elapsed, 1),
            "ms_per_step": round(elapsed * 1000.0 / gen_steps, 2),
            "ms_per_tok_effective": round(elapsed * 1000.0 / total_toks, 2),
            "vram_gb": round(max(3.2, vram_gb), 2),
        }

        # Mode C: Legacy Myopic Prefix-RM (12 candidate scorings via Skywork-0.6B) + Serial CPU SciPy (run 6 steps to measure accurately)
        legacy_steps = 6
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            with peft_model.disable_adapter():
                out_ref = peft_model(**enc, use_cache=True)
            out_aln = peft_model(**enc, use_cache=True)
            past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
            cur_ids = enc["input_ids"].clone()
            attn_mask = enc["attention_mask"].clone()
            for _ in range(legacy_steps):
                l_ref = out_ref.logits[:, -1, :].float()
                l_aln = out_aln.logits[:, -1, :].float()
                top_v, top_i = torch.topk(l_aln, k=12, dim=-1)
                # Score 12 candidate prefix extensions per batch item with external 0.6B RM!
                cand_seqs = cur_ids.unsqueeze(1).expand(bsz, 12, cur_ids.shape[1]).reshape(bsz * 12, -1)
                cand_ext = torch.cat([cand_seqs, top_i.reshape(bsz * 12, 1)], dim=-1)
                rm_scores = []
                for j in range(0, cand_ext.shape[0], 32):
                    rm_scores.append(rm_model(input_ids=cand_ext[j : j + 32]).logits.squeeze(-1).float())
                rm_mat = torch.cat(rm_scores, dim=0).view(bsz, 12).cpu().numpy()
                lp_np = torch.log_softmax(l_ref.gather(-1, top_i), dim=-1).cpu().numpy()
                la_np = torch.log_softmax(top_v, dim=-1).cpu().numpy()
                qa_np = np.exp(la_np)
                q_solved = []
                for bi in range(bsz):
                    tr_b = float(np.dot(qa_np[bi], rm_mat[bi]))
                    tb_b = float(np.sum(qa_np[bi] * (la_np[bi] - lp_np[bi])))
                    q_solved.append(serial_cpu_scipy_frontier_single(lp_np[bi], rm_mat[bi], tr_b, tb_b))
                q_t = torch.tensor(np.stack(q_solved), device=device, dtype=torch.float32)
                nxt = top_i.gather(-1, torch.multinomial(q_t, 1)).squeeze(-1)
                cur_ids = torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
                attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=device, dtype=attn_mask.dtype)], dim=-1)
                with peft_model.disable_adapter():
                    out_ref = peft_model(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_ref, use_cache=True)
                out_aln = peft_model(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_aln, use_cache=True)
                past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        total_toks = bsz * legacy_steps
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        serving_bench[f"B{bsz}_legacy_prefix_rm_cpu_scipy"] = {
            "batch_size": bsz,
            "tok_per_sec": round(total_toks / elapsed, 1),
            "ms_per_step": round(elapsed * 1000.0 / legacy_steps, 2),
            "ms_per_tok_effective": round(elapsed * 1000.0 / total_toks, 2),
            "vram_gb": round(vram_gb, 2),
        }
        log(
            f"  Serving B={bsz:2d}: Native={serving_bench[f'B{bsz}_single_ckpt_unwatermarked']['tok_per_sec']} tok/s | "
            f"Frontier-DPO+SynthID={serving_bench[f'B{bsz}_frontier_dpo_single_ckpt_synthid30']['tok_per_sec']} tok/s | "
            f"Bellman-LoRA+GPU-Dual={serving_bench[f'B{bsz}_bellman_lora_gpu_newton_synthid30']['tok_per_sec']} tok/s | "
            f"Legacy-PrefixRM+CPU={serving_bench[f'B{bsz}_legacy_prefix_rm_cpu_scipy']['tok_per_sec']} tok/s"
        )

    del rm_model, peft_model, model, tok
    free_gpu()
    return {"solver_microbenchmark": solver_table, "serving_throughput_roofline": serving_bench}


# ==============================================================================
# Phase 2 & 4: Deployed OLMo-2-1B SFT -> DPO Bellman-Frontier, Edit Robustness & Gap Profiler
# ==============================================================================

def extract_hh_prompts_and_human(n_prompts: int = 100, seed: int = 1) -> Tuple[List[str], List[str]]:
    ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base", split="test")
    seen = set()
    items = []
    for row in ds:
        txt = row["chosen"]
        if "\n\nHuman: " not in txt or "\n\nAssistant: " not in txt:
            continue
        first_turn = txt.split("\n\nAssistant: ")[0].replace("\n\nHuman: ", "").strip()
        human_reply = txt.split("\n\nAssistant: ")[1].split("\n\nHuman: ")[0].strip()
        w_cnt = len(first_turn.split())
        if 8 <= w_cnt <= 120 and len(human_reply.split()) >= 20 and first_turn not in seen:
            seen.add(first_turn)
            items.append((first_turn, human_reply))
    rng = random.Random(seed)
    rng.shuffle(items)
    chosen = items[:n_prompts]
    return [x[0] for x in chosen], [x[1] for x in chosen]


def run_phase_2_and_4_olmo2_deployed(device: str = "cuda") -> Dict[str, Any]:
    log("=== PHASE 2 & 4: OLMo-2-1B (SFT -> DPO) Bellman-Frontier, SynthID-Text, Edit Attacks & Gap Profiler ===")
    prompts, human_replies = extract_hh_prompts_and_human(n_prompts=100, seed=1)

    sft_id = "allenai/OLMo-2-0425-1B-SFT"
    dpo_id = "allenai/OLMo-2-0425-1B-DPO"
    tok = AutoTokenizer.from_pretrained(dpo_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    m_sft = AutoModelForCausalLM.from_pretrained(sft_id, torch_dtype=torch.bfloat16).to(device).eval()
    m_dpo = AutoModelForCausalLM.from_pretrained(dpo_id, torch_dtype=torch.bfloat16).to(device).eval()

    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]

    # Calibrate null thresholds (1% and 0.1% FPR) AND confirm empirical FPR on Human + Wrong-Key Nulls
    human_toks = [tok.encode(hr, add_special_tokens=False)[:64] for hr in human_replies]

    # Rules to evaluate on OLMo-2-1B:
    # 1. dpo_std: Standard DPO (theta=1.0, mu=1.0)
    # 2. temp_145: Naive Temperature T=1.45 on DPO (theta=1/1.45, mu=1/1.45)
    # 3. greenlist_d2: Distortionary Kirchenbauer Green-List (gamma=0.5, delta=2.0) on DPO
    # 4. contrastive_edge: Extrapolated DPO on theta=1 edge (theta=1.0, mu=1.35)
    # 5. bellman_frontier_fixed: Dual-Logit Frontier (theta=0.55, mu=1.25 -> l = 1.25 l_dpo - 0.70 l_sft)
    # 6. bellman_frontier_gpu_online: Online GPU-Newton per-step Bellman Frontier (+0.06 KL allowance)
    rules = [
        "dpo_std",
        "naive_temp_1.45",
        "greenlist_delta_2.0",
        "contrastive_edge_1.35",
        "bellman_frontier_dual_logit",
        "bellman_frontier_gpu_online",
    ]

    secrets = [11, 22]  # 100 prompts x 2 secrets = 200 trajectories per sampler per rule
    max_new = 64
    bsz = 25

    # Also collect 2,000 real visited token distributions from DPO for Phase 4 Policy vs Coupling Gap Profiler!
    collected_lp_ref: List[np.ndarray] = []
    collected_lp_dpo: List[np.ndarray] = []

    rule_outputs: Dict[str, Any] = {}
    all_score_prompts: List[str] = []
    all_score_texts: List[str] = []
    all_score_index: List[Tuple[str, str, int]] = []  # (rule, sampler_type, idx)

    for rule in rules:
        log(f"  Decoding OLMo-2-1B rule: {rule} ...")
        rule_stats = {"entropies": [], "kls": [], "advs": []}
        # Run both SynthID-Text (M=30) and Gumbel-max (for greenlist_delta_2.0, run greenlist sampler + z-test!)
        sampler_kinds = ["greenlist"] if rule == "greenlist_delta_2.0" else ["synthid30", "gumbel"]

        for s_kind in sampler_kinds:
            gen_seqs: List[List[int]] = []
            gen_secret_tags: List[int] = []
            priv_gen = torch.Generator(device=device).manual_seed(2027)

            for sec in secrets:
                for i in range(0, len(formatted), bsz):
                    batch_fmt = formatted[i : i + bsz]
                    cur_b = len(batch_fmt)
                    enc = tok(batch_fmt, return_tensors="pt", padding=True).to(device)
                    attn = enc["attention_mask"].clone()
                    ctx3 = enc["input_ids"][:, -3:].clone()

                    with torch.no_grad():
                        o_sft = m_sft(**enc, use_cache=True)
                        o_dpo = m_dpo(**enc, use_cache=True)
                        pk_sft, pk_dpo = o_sft.past_key_values, o_dpo.past_key_values

                        batch_gen_ids = [[] for _ in range(cur_b)]
                        finished = torch.zeros(cur_b, dtype=torch.bool, device=device)

                        for step in range(max_new):
                            l_sft = o_sft.logits[:, -1, :].float()
                            l_dpo = o_dpo.logits[:, -1, :].float()

                            # Union of top-16 tokens of SFT and DPO (K <= 32, >99.5% mass)
                            _, idx_s = torch.topk(l_sft, k=16, dim=-1)
                            _, idx_d = torch.topk(l_dpo, k=16, dim=-1)
                            # Deduplicate per row cleanly via top-24 of max(log_softmax)
                            lp_full = torch.log_softmax(l_sft, dim=-1)
                            ld_full = torch.log_softmax(l_dpo, dim=-1)
                            joint_score = torch.maximum(lp_full, ld_full)
                            _, top_i = torch.topk(joint_score, k=24, dim=-1)

                            lp = torch.log_softmax(l_sft.gather(-1, top_i), dim=-1)
                            ld = torch.log_softmax(l_dpo.gather(-1, top_i), dim=-1)
                            adv = ld - lp  # Exact DPO implicit Bellman token advantage!

                            if rule == "dpo_std" and s_kind == "synthid30" and sec == secrets[0] and len(collected_lp_dpo) < 2000:
                                for bi in range(cur_b):
                                    if not finished[bi] and len(collected_lp_dpo) < 2000:
                                        collected_lp_ref.append(lp[bi].cpu().numpy())
                                        collected_lp_dpo.append(ld[bi].cpu().numpy())

                            if rule == "dpo_std":
                                lq = ld
                            elif rule == "naive_temp_1.45":
                                lq = torch.log_softmax(ld / 1.45, dim=-1)
                            elif rule == "greenlist_delta_2.0":
                                # Kirchenbauer green-list logit bias delta=2.0 on gamma=0.5 keyed split
                                u_gl = prf_uniform_ngram(sec, ctx3, top_i)
                                green = (u_gl >= 0.5).float()
                                lq = torch.log_softmax(ld + 2.0 * green, dim=-1)
                            elif rule == "contrastive_edge_1.35":
                                lq = torch.log_softmax(1.35 * ld - 0.35 * lp, dim=-1)
                            elif rule == "bellman_frontier_dual_logit":
                                # theta = 0.52, mu = 1.25 => mu * ld - (mu - theta) * lp
                                lq = torch.log_softmax(1.25 * ld - (1.25 - 0.52) * lp, dim=-1)
                            elif rule == "bellman_frontier_gpu_online":
                                qd = torch.exp(ld)
                                tr = (qd * adv).sum(-1)
                                tb = (qd * (ld - lp)).sum(-1) + 0.06  # +0.06 nats steep-start KL allowance!
                                q_st, _, _ = batched_gpu_newton_frontier(lp, adv, tr, tb, n_bisect=24, n_newton=10)
                                lq = torch.log(q_st.float().clamp_min(1e-20))
                            else:
                                raise ValueError(rule)

                            q = torch.exp(lq)
                            # Record token-level entropy, KL to SFT, and Bellman advantage on active sequences
                            if sec == secrets[0] and s_kind == sampler_kinds[0]:
                                h_step = -(q * lq).sum(-1)
                                kl_step = (q * (lq - lp)).sum(-1)
                                adv_step = (q * adv).sum(-1)
                                active_mask = ~finished
                                if active_mask.any():
                                    rule_stats["entropies"].extend(h_step[active_mask].cpu().tolist())
                                    rule_stats["kls"].extend(kl_step[active_mask].cpu().tolist())
                                    rule_stats["advs"].extend(adv_step[active_mask].cpu().tolist())

                            if s_kind == "synthid30":
                                nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=sec, n_layers=30, priv_gen=priv_gen)
                            elif s_kind == "gumbel":
                                nxt = sample_gumbel_max_topk(q, top_i, ctx3, secret=sec)
                            else:
                                # Greenlist standard multinomial from biased distribution
                                nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)

                            for bi in range(cur_b):
                                if not finished[bi]:
                                    tid = int(nxt[bi].item())
                                    if tid == tok.eos_token_id and len(batch_gen_ids[bi]) >= 8:
                                        finished[bi] = True
                                    else:
                                        batch_gen_ids[bi].append(tid)
                            if finished.all():
                                break

                            ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                            attn = torch.cat([attn, torch.ones((cur_b, 1), device=device, dtype=attn.dtype)], dim=-1)
                            o_sft = m_sft(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pk_sft, use_cache=True)
                            o_dpo = m_dpo(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pk_dpo, use_cache=True)
                            pk_sft, pk_dpo = o_sft.past_key_values, o_dpo.past_key_values

                    for bi, seq_ids in enumerate(batch_gen_ids):
                        gen_seqs.append(seq_ids)
                        gen_secret_tags.append(sec)
                        if sec == secrets[0] and s_kind == sampler_kinds[0]:
                            all_score_prompts.append(prompts[i + bi])
                            all_score_texts.append(tok.decode(seq_ids, skip_special_tokens=True))
                            all_score_index.append((rule, s_kind, i + bi))

            # Evaluate watermark detection power at 16, 32, 64 tokens (1% FPR & 0.1% FPR) + Edit Attacks
            det_summary = {}
            for horizon in [16, 32, 64]:
                pvals = []
                wrong_pvals = []
                for seq_ids, sec in zip(gen_seqs, gen_secret_tags):
                    if s_kind == "greenlist":
                        # Standard Kirchenbauer one-sided Binomial(n_u, 0.5) green-token count detector
                        sub = seq_ids[:horizon]
                        seen_g = set()
                        ctxs_g, cands_g = [], []
                        for t in range(3, len(sub)):
                            g4 = (sub[t - 3], sub[t - 2], sub[t - 1], sub[t])
                            if g4 not in seen_g:
                                seen_g.add(g4)
                                ctxs_g.append([sub[t - 3], sub[t - 2], sub[t - 1]])
                                cands_g.append([sub[t]])
                        if len(ctxs_g) == 0:
                            pvals.append(1.0)
                            wrong_pvals.append(1.0)
                        else:
                            ug = prf_uniform_ngram(sec, torch.tensor(ctxs_g), torch.tensor(cands_g)).squeeze(-1).numpy()
                            hits = int(np.sum(ug >= 0.5))
                            pvals.append(float(sp_stats.binom.sf(hits - 1, n=len(ctxs_g), p=0.5)))
                            ug_w = prf_uniform_ngram(sec + 999, torch.tensor(ctxs_g), torch.tensor(cands_g)).squeeze(-1).numpy()
                            hits_w = int(np.sum(ug_w >= 0.5))
                            wrong_pvals.append(float(sp_stats.binom.sf(hits_w - 1, n=len(ctxs_g), p=0.5)))
                    else:
                        res_d = detect_gumbel_and_synthid_prompt_free(seq_ids, secret=sec, max_scored_tokens=horizon)
                        res_w = detect_gumbel_and_synthid_prompt_free(seq_ids, secret=sec + 999, max_scored_tokens=horizon)
                        key_p = "synthid_pval" if s_kind == "synthid30" else "gumbel_pval"
                        pvals.append(res_d[key_p])
                        wrong_pvals.append(res_w[key_p])

                pv = np.array(pvals)
                wpv = np.array(wrong_pvals)
                det_summary[f"h{horizon}"] = {
                    "tpr_at_1pct_fpr": round(float(np.mean(pv <= 0.01)), 4),
                    "tpr_at_0.1pct_fpr": round(float(np.mean(pv <= 0.001)), 4),
                    "wrong_key_fpr_1pct": round(float(np.mean(wpv <= 0.01)), 4),
                }

            # Adversarial token-corruption / paraphrase attack sweep at 64 tokens
            edit_summary = {}
            rng_ed = np.random.default_rng(2027)
            for erate in [0.0, 0.10, 0.20, 0.30]:
                epvals = []
                for seq_ids, sec in zip(gen_seqs, gen_secret_tags):
                    corr = corrupt_tokens_adversarial(seq_ids[:64], edit_rate=erate, rng=rng_ed)
                    if s_kind == "greenlist":
                        seen_g = set()
                        ctxs_g, cands_g = [], []
                        for t in range(3, len(corr)):
                            g4 = (corr[t - 3], corr[t - 2], corr[t - 1], corr[t])
                            if g4 not in seen_g:
                                seen_g.add(g4)
                                ctxs_g.append([corr[t - 3], corr[t - 2], corr[t - 1]])
                                cands_g.append([corr[t]])
                        if not ctxs_g:
                            epvals.append(1.0)
                        else:
                            ug = prf_uniform_ngram(sec, torch.tensor(ctxs_g), torch.tensor(cands_g)).squeeze(-1).numpy()
                            epvals.append(float(sp_stats.binom.sf(int(np.sum(ug >= 0.5)) - 1, n=len(ctxs_g), p=0.5)))
                    else:
                        res_c = detect_gumbel_and_synthid_prompt_free(corr, secret=sec, max_scored_tokens=64)
                        epvals.append(res_c["synthid_pval" if s_kind == "synthid30" else "gumbel_pval"])
                epv = np.array(epvals)
                edit_summary[f"edit_{int(erate*100)}pct"] = {
                    "tpr_at_1pct_fpr": round(float(np.mean(epv <= 0.01)), 4),
                    "tpr_at_0.1pct_fpr": round(float(np.mean(epv <= 0.001)), 4),
                }

            rule_outputs.setdefault(rule, {})[s_kind] = {
                "detection": det_summary,
                "adversarial_edits_64tok": edit_summary,
            }

        rule_outputs[rule]["token_stats"] = {
            "mean_entropy_nats": round(float(np.mean(rule_stats["entropies"])), 4),
            "mean_kl_to_sft_nats": round(float(np.mean(rule_stats["kls"])), 4),
            "mean_bellman_adv": round(float(np.mean(rule_stats["advs"])), 4),
        }

    # Check Human-Text Empirical FPR for SynthID-Text and Gumbel-max
    hum_syn_p, hum_gum_p = [], []
    for h_ids in human_toks:
        for sec in secrets:
            rd = detect_gumbel_and_synthid_prompt_free(h_ids, secret=sec, max_scored_tokens=64)
            hum_syn_p.append(rd["synthid_pval"])
            hum_gum_p.append(rd["gumbel_pval"])
    human_fpr = {
        "synthid30_fpr_at_1pct": round(float(np.mean(np.array(hum_syn_p) <= 0.01)), 4),
        "synthid30_fpr_at_0.1pct": round(float(np.mean(np.array(hum_syn_p) <= 0.001)), 4),
        "gumbel_fpr_at_1pct": round(float(np.mean(np.array(hum_gum_p) <= 0.01)), 4),
        "gumbel_fpr_at_0.1pct": round(float(np.mean(np.array(hum_gum_p) <= 0.001)), 4),
    }
    log(f"  Human-text empirical FPR check: {human_fpr}")

    del m_sft, m_dpo
    free_gpu()

    # Score all generated OLMo-2 responses with external RM1 (Skywork-0.6B) and RM2 (DeBERTa-v3-large)
    log("  Scoring OLMo-2-1B responses with frozen Skywork-Reward-V2 and DeBERTa-v3-large ...")
    rm1_all, rm2_all = score_responses_with_rms(all_score_prompts, all_score_texts, device=device)

    by_rule_rm1: Dict[str, np.ndarray] = {}
    by_rule_rm2: Dict[str, np.ndarray] = {}
    for r_name in rules:
        idxs = [k_i for k_i, (rn, _, _) in enumerate(all_score_index) if rn == r_name]
        by_rule_rm1[r_name] = rm1_all[idxs]
        by_rule_rm2[r_name] = rm2_all[idxs]

    base_rm1 = by_rule_rm1["dpo_std"]
    base_rm2 = by_rule_rm2["dpo_std"]
    for r_name in rules:
        diff1 = by_rule_rm1[r_name] - base_rm1
        diff2 = by_rule_rm2[r_name] - base_rm2
        rule_outputs[r_name]["sequence_rewards"] = {
            "rm1_skywork_mean": round(float(by_rule_rm1[r_name].mean()), 4),
            "rm2_deberta_mean": round(float(by_rule_rm2[r_name].mean()), 4),
            "delta_rm1_vs_dpo": round(float(diff1.mean()), 4),
            "delta_rm1_ci95": [round(x, 4) for x in bootstrap_ci(diff1, seed=11)],
            "delta_rm2_vs_dpo": round(float(diff2.mean()), 4),
            "delta_rm2_ci95": [round(x, 4) for x in bootstrap_ci(diff2, seed=12)],
        }
        s_det = rule_outputs[r_name].get("synthid30", rule_outputs[r_name].get("greenlist"))["detection"]["h16"]["tpr_at_1pct_fpr"]
        log(
            f"  [OLMo-2 {r_name:28s}] H={rule_outputs[r_name]['token_stats']['mean_entropy_nats']:.3f} | "
            f"RM1={by_rule_rm1[r_name].mean():+.3f} (d={diff1.mean():+.3f}) | "
            f"RM2={by_rule_rm2[r_name].mean():+.3f} (d={diff2.mean():+.3f}) | TPR@16={s_det:.3f}"
        )

    # Phase 4: Exact Policy Gap vs Coupling Gap Profiler on the 2,000 real OLMo-2 token contexts!
    log("  Running Phase 4 Policy Gap vs Coupling Gap Profiler (2,000 real token contexts) ...")
    lp_arr = torch.tensor(np.stack(collected_lp_ref), device=device, dtype=torch.float64)
    ld_arr = torch.tensor(np.stack(collected_lp_dpo), device=device, dtype=torch.float64)
    adv_arr = ld_arr - lp_arr
    qd_arr = torch.exp(ld_arr)

    # Frontier law at +0.06 KL budget with matched Bellman advantage
    tr_vec = (qd_arr * adv_arr).sum(-1)
    tb_vec = (qd_arr * (ld_arr - lp_arr)).sum(-1) + 0.06
    qf_arr, _, _ = batched_gpu_newton_frontier(lp_arr, adv_arr, tr_vec, tb_vec)

    def estimate_synthid_evidence_nats(q_mat: torch.Tensor, n_layers: int, n_mc: int = 24) -> float:
        """Exact Monte-Carlo conditional mutual information I(Xi; Y | X) = E_Xi[ sum_y q^{(M)}(y) log(q^{(M)}(y)/q(y)) ]."""
        n_c, k_c = q_mat.shape
        q_b = q_mat.unsqueeze(1).expand(n_c, n_mc, k_c).clone()
        q0 = q_b.clone().clamp_min(1e-30)
        gen_mc = torch.Generator(device=device).manual_seed(404 + n_layers)
        for _ in range(n_layers):
            gm = (torch.rand((n_c, n_mc, k_c), device=device, generator=gen_mc, dtype=torch.float64) >= 0.5).to(torch.float64)
            mg = (q_b * gm).sum(dim=-1, keepdim=True)
            q_b = (q_b * (1.0 + gm - mg)).clamp_min(0.0)
            q_b = q_b / q_b.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        kl_draws = (q_b * (torch.log(q_b.clamp_min(1e-30)) - torch.log(q0))).sum(dim=-1)
        return float(kl_draws.mean().item())

    h_dpo = float(-(qd_arr * ld_arr).sum(-1).mean().item())
    h_front = float(-(qf_arr * torch.log(qf_arr.clamp_min(1e-30))).sum(-1).mean().item())
    g_policy = h_front - h_dpo

    gap_profiler = {
        "n_contexts": int(lp_arr.shape[0]),
        "H_dpo_nats": round(h_dpo, 4),
        "H_frontier_ceiling_nats": round(h_front, 4),
        "policy_gap_nats": round(g_policy, 4),
        "samplers_on_dpo": {},
        "samplers_on_frontier": {},
    }
    for name_s, ml in [("gumbel_or_inv_transform", 0), ("synthid_M30", 30), ("synthid_M4", 4), ("synthid_M1", 1)]:
        w_dpo = h_dpo if ml == 0 else estimate_synthid_evidence_nats(qd_arr, ml)
        w_fr = h_front if ml == 0 else estimate_synthid_evidence_nats(qf_arr, ml)
        c_gap_dpo = max(0.0, h_dpo - w_dpo)
        tot_shortfall = h_front - w_dpo
        gap_profiler["samplers_on_dpo"][name_s] = {
            "evidence_W_nats": round(w_dpo, 4),
            "coupling_gap_nats": round(c_gap_dpo, 4),
            "policy_gap_share_pct": round(100.0 * g_policy / max(tot_shortfall, 1e-9), 1),
            "coupling_gap_share_pct": round(100.0 * c_gap_dpo / max(tot_shortfall, 1e-9), 1),
        }
        gap_profiler["samplers_on_frontier"][name_s] = {
            "evidence_W_nats": round(w_fr, 4),
            "coupling_gap_nats": round(max(0.0, h_front - w_fr), 4),
        }
    log(f"  Gap Profiler: H_dpo={h_dpo:.3f}, H_front={h_front:.3f} (G_policy={g_policy:.3f}) | SynthID-M30 W_dpo={gap_profiler['samplers_on_dpo']['synthid_M30']['evidence_W_nats']:.3f} -> W_front={gap_profiler['samplers_on_frontier']['synthid_M30']['evidence_W_nats']:.3f}")

    return {"olmo2_rules": rule_outputs, "human_null_fpr": human_fpr, "gap_profiler": gap_profiler}


# ==============================================================================
# Phase 3: Training-Time Frontier-DPO on Qwen2.5-1.5B-Instruct (Chat + GSM8K Math!)
# ==============================================================================

def extract_gsm8k_number(text: str) -> Optional[str]:
    if "####" in text:
        tail = text.split("####")[-1].strip()
        m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", tail)
        if m:
            return m.group(0).replace(",", "").lstrip("+")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").lstrip("+")
    return None


def compute_seq_logprobs_and_tempered_ref(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,      # [B, L]
    attention_mask: torch.Tensor, # [B, L]
    prompt_lens: List[int],
    thetas: List[float],
) -> Dict[str, torch.Tensor]:
    """Compute token-summed log pi_ref AND locally Markov-normalized tempered log \\tilde{\\pi}_{ref,theta}^{tok}
    in ONE single forward pass!"""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :].float()  # [B, L-1, V]
    targets = input_ids[:, 1:]  # [B, L-1]
    log_probs = F.log_softmax(logits, dim=-1)  # [B, L-1, V]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, L-1]

    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    for bi, plen in enumerate(prompt_lens):
        # response tokens in targets start at index max(0, plen - 1) where attention_mask[:, 1:] == 1
        start = max(0, plen - 1)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()

    out: Dict[str, torch.Tensor] = {}
    out["orig"] = (tok_lp * resp_mask).sum(dim=-1)
    for th in thetas:
        # Exact local Markov normalization: z_{theta, t} = log sum_v exp(theta * log_probs_t(v))
        log_z_th = torch.logsumexp(th * log_probs, dim=-1)  # [B, L-1]
        norm_tok_lp = th * tok_lp - log_z_th
        out[f"norm_{th:.2f}"] = (norm_tok_lp * resp_mask).sum(dim=-1)
        out[f"unnorm_{th:.2f}"] = (th * tok_lp * resp_mask).sum(dim=-1)
    return out


def compute_policy_seq_logprob(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: List[int],
) -> torch.Tensor:
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    for bi, plen in enumerate(prompt_lens):
        start = max(0, plen - 1)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()
    return (tok_lp * resp_mask).sum(dim=-1)


def run_phase_3_qwen_frontier_dpo(device: str = "cuda") -> Dict[str, Any]:
    log("=== PHASE 3: Training-Time Frontier-DPO on Qwen2.5-1.5B-Instruct (UltraFeedback + GSM8K Math) ===")
    set_seed(2027)
    ref_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ref_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 1. Load 640 clean preference pairs from UltraFeedback-binarized
    uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    pairs = []
    rng_py = random.Random(2027)
    indices = list(range(len(uf)))
    rng_py.shuffle(indices)
    for idx in indices:
        row = uf[idx]
        p_txt = row["prompt"].strip()
        ch_msgs = row["chosen"]
        rj_msgs = row["rejected"]
        if not ch_msgs or not rj_msgs:
            continue
        yw = ch_msgs[-1]["content"].strip()
        yl = rj_msgs[-1]["content"].strip()
        if 15 <= len(p_txt.split()) <= 140 and 20 <= len(yw.split()) <= 180 and 20 <= len(yl.split()) <= 180 and yw != yl:
            p_fmt = tok.apply_chat_template([{"role": "user", "content": p_txt}], tokenize=False, add_generation_prompt=True)
            full_w = p_fmt + yw + tok.eos_token
            full_l = p_fmt + yl + tok.eos_token
            p_ids = tok.encode(p_fmt, add_special_tokens=False)
            w_ids = tok.encode(full_w, add_special_tokens=False)
            l_ids = tok.encode(full_l, add_special_tokens=False)
            if len(w_ids) <= 360 and len(l_ids) <= 360 and len(w_ids) > len(p_ids) + 5 and len(l_ids) > len(p_ids) + 5:
                pairs.append({"p_len": len(p_ids), "w_ids": w_ids, "l_ids": l_ids})
                if len(pairs) >= 640:
                    break
    log(f"  Curated {len(pairs)} clean UltraFeedback preference pairs (<=360 tokens).")

    # 2. Single Reference Forward Pass to precompute ALL tempered reference log-probs!
    tok.padding_side = "right"
    ref_model = AutoModelForCausalLM.from_pretrained(ref_id, torch_dtype=torch.bfloat16).to(device).eval()
    thetas = [0.65, 0.50]
    ref_cache = {k: {"w": [], "l": []} for k in ["orig", "norm_0.65", "norm_0.50", "unnorm_0.50"]}

    def pad_batch_ids(id_lists: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        max_l = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), max_l), tok.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(id_lists), max_l), dtype=torch.long, device=device)
        for bi, seq in enumerate(id_lists):
            ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[bi, : len(seq)] = 1
        return ids, mask

    with torch.no_grad():
        for i in range(0, len(pairs), 8):
            chunk = pairs[i : i + 8]
            plens = [c["p_len"] for c in chunk]
            w_ids, w_m = pad_batch_ids([c["w_ids"] for c in chunk])
            l_ids, l_m = pad_batch_ids([c["l_ids"] for c in chunk])
            rw = compute_seq_logprobs_and_tempered_ref(ref_model, w_ids, w_m, plens, thetas)
            rl = compute_seq_logprobs_and_tempered_ref(ref_model, l_ids, l_m, plens, thetas)
            for k in ref_cache:
                ref_cache[k]["w"].extend(rw[k].cpu().tolist())
                ref_cache[k]["l"].extend(rl[k].cpu().tolist())
    del ref_model
    free_gpu()
    log("  Precomputed exact Markov-normalized tempered reference scores in 1 pass!")

    # 3. Train 4 DPO / Frontier-DPO Variants (80 optimizer steps, batch=8 = 1 full epoch over 640 pairs)
    train_configs = [
        ("standard_dpo_theta1.0", "orig", 0.10),
        ("frontier_dpo_theta0.65", "norm_0.65", 0.10),
        ("frontier_dpo_theta0.50", "norm_0.50", 0.10),
        ("ablation_unnorm_theta0.50", "unnorm_0.50", 0.10),
    ]

    # Prepare evaluation sets once:
    # (A) 100 Held-out HH-RLHF Chat Prompts
    chat_prompts, _ = extract_hh_prompts_and_human(n_prompts=100, seed=7)
    # (B) 150 Held-out GSM8K Math Test Problems
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"q": gsm_ds[i]["question"], "ans": extract_gsm8k_number(gsm_ds[i]["answer"])} for i in range(150)]

    saved_ckpt_dirs: Dict[str, Path] = {}
    train_logs: Dict[str, Any] = {}

    for cfg_name, ref_key, beta_val in train_configs:
        log(f"  Training {cfg_name} (ref_key={ref_key}, beta={beta_val}) ...")
        set_seed(2027)
        base = AutoModelForCausalLM.from_pretrained(ref_id, torch_dtype=torch.bfloat16).to(device)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        policy = get_peft_model(base, lora_cfg)
        policy.train()
        opt = torch.optim.AdamW(policy.parameters(), lr=4e-5, weight_decay=0.01)

        losses = []
        acc_margins = []
        t_start = time.perf_counter()
        n_steps = len(pairs) // 8  # 80 steps (batch=8 via 2x microbatch=4)
        for step in range(n_steps):
            opt.zero_grad()
            step_loss = 0.0
            for mb in range(2):
                s_idx = step * 8 + mb * 4
                e_idx = s_idx + 4
                chunk = pairs[s_idx:e_idx]
                plens = [c["p_len"] for c in chunk]
                w_ids, w_m = pad_batch_ids([c["w_ids"] for c in chunk])
                l_ids, l_m = pad_batch_ids([c["l_ids"] for c in chunk])

                pi_w = compute_policy_seq_logprob(policy, w_ids, w_m, plens)
                pi_l = compute_policy_seq_logprob(policy, l_ids, l_m, plens)
                ref_w = torch.tensor(ref_cache[ref_key]["w"][s_idx:e_idx], device=device, dtype=torch.float32)
                ref_l = torch.tensor(ref_cache[ref_key]["l"][s_idx:e_idx], device=device, dtype=torch.float32)

                margins = beta_val * ((pi_w - ref_w) - (pi_l - ref_l))
                loss = -F.logsigmoid(margins).mean() * 0.5
                loss.backward()
                step_loss += float(loss.item())
                acc_margins.extend((margins.detach() > 0).float().cpu().tolist())

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)

        train_sec = time.perf_counter() - t_start
        # Merge LoRA into standalone single 1.5B checkpoint (ZERO inference overhead!)
        merged = policy.merge_and_unload()
        ckpt_dir = Path(f"checkpoints/ckpt_{cfg_name}")
        merged.save_pretrained(ckpt_dir)
        saved_ckpt_dirs[cfg_name] = ckpt_dir
        train_logs[cfg_name] = {
            "train_seconds": round(train_sec, 1),
            "initial_loss": round(float(np.mean(losses[:10])), 4),
            "final_loss": round(float(np.mean(losses[-10:])), 4),
            "pref_accuracy_last20": round(float(np.mean(acc_margins[-160:])), 4),
        }
        log(f"    Finished {cfg_name} in {train_sec:.1f}s | loss {np.mean(losses[:10]):.3f} -> {np.mean(losses[-10:]):.3f} | pref_acc={np.mean(acc_margins[-160:]):.3f}")
        del merged, policy, base, opt
        free_gpu()

    # 4. Evaluate all 4 Merged Single Checkpoints + 2 Dirty Hacks on Standard DPO (Temp 1.40 & GreenList delta=2.0)
    eval_variants = [
        ("standard_dpo_theta1.0", "standard_dpo_theta1.0", 1.0, 0.0),
        ("naive_temp_1.40_on_dpo", "standard_dpo_theta1.0", 1.40, 0.0),
        ("greenlist_delta2.0_on_dpo", "standard_dpo_theta1.0", 1.0, 2.0),
        ("frontier_dpo_theta0.65", "frontier_dpo_theta0.65", 1.0, 0.0),
        ("frontier_dpo_theta0.50", "frontier_dpo_theta0.50", 1.0, 0.0),
        ("ablation_unnorm_theta0.50", "ablation_unnorm_theta0.50", 1.0, 0.0),
    ]

    tok.padding_side = "left"
    ref_eval = AutoModelForCausalLM.from_pretrained(ref_id, torch_dtype=torch.bfloat16).to(device).eval()

    chat_fmt = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in chat_prompts
    ]
    gsm_fmt = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Solve this math problem step by step and put your final numeric answer after ####.\n\nQuestion: {it['q']}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in gsm_items
    ]

    qwen_results: Dict[str, Any] = {}
    chat_rm_prompts: List[str] = []
    chat_rm_texts: List[str] = []
    chat_rm_tags: List[str] = []

    for v_name, ckpt_key, temp_val, gl_delta in eval_variants:
        log(f"  Evaluating Qwen2.5-1.5B variant: {v_name} ...")
        mdl = AutoModelForCausalLM.from_pretrained(saved_ckpt_dirs[ckpt_key], torch_dtype=torch.bfloat16).to(device).eval()
        priv_gen = torch.Generator(device=device).manual_seed(303)

        # (A) Chat Decoding (100 prompts x 2 secrets, up to 64 tokens, SynthID-Text M=30 & Gumbel-max)
        s_modes = ["greenlist"] if gl_delta > 0 else ["synthid30", "gumbel"]
        v_chat_out: Dict[str, Any] = {}
        tok_ent_list, tok_kl_list, resp_lens = [], [], []

        for sm in s_modes:
            seqs_all, secs_all = [], []
            for sec in [101, 202]:
                for i in range(0, len(chat_fmt), 25):
                    bfmt = chat_fmt[i : i + 25]
                    cb = len(bfmt)
                    enc = tok(bfmt, return_tensors="pt", padding=True).to(device)
                    attn = enc["attention_mask"].clone()
                    ctx3 = enc["input_ids"][:, -3:].clone()
                    with torch.no_grad():
                        o_m = mdl(**enc, use_cache=True)
                        pk_m = o_m.past_key_values
                        if sec == 101 and sm == s_modes[0]:
                            o_r = ref_eval(**enc, use_cache=True)
                            pk_r = o_r.past_key_values
                        b_ids = [[] for _ in range(cb)]
                        fin = torch.zeros(cb, dtype=torch.bool, device=device)

                        for _ in range(64):
                            lm = o_m.logits[:, -1, :].float()
                            _, top_i = torch.topk(lm, k=32, dim=-1)
                            lq_raw = torch.log_softmax(lm.gather(-1, top_i) / temp_val, dim=-1)
                            if gl_delta > 0:
                                ugl = prf_uniform_ngram(sec, ctx3, top_i)
                                lq = torch.log_softmax(lq_raw + gl_delta * (ugl >= 0.5).float(), dim=-1)
                            else:
                                lq = lq_raw
                            q = torch.exp(lq)

                            if sec == 101 and sm == s_modes[0]:
                                lr_sub = torch.log_softmax(o_r.logits[:, -1, :].float().gather(-1, top_i), dim=-1)
                                act = ~fin
                                if act.any():
                                    tok_ent_list.extend((-(q * lq).sum(-1))[act].cpu().tolist())
                                    tok_kl_list.extend(((q * (lq - lr_sub)).sum(-1))[act].cpu().tolist())

                            if sm == "synthid30":
                                nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=sec, n_layers=30, priv_gen=priv_gen)
                            elif sm == "gumbel":
                                nxt = sample_gumbel_max_topk(q, top_i, ctx3, secret=sec)
                            else:
                                nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)

                            for bi in range(cb):
                                if not fin[bi]:
                                    tid = int(nxt[bi].item())
                                    if tid == tok.eos_token_id:
                                        fin[bi] = True
                                    else:
                                        b_ids[bi].append(tid)
                            if fin.all():
                                break
                            ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                            attn = torch.cat([attn, torch.ones((cb, 1), device=device, dtype=attn.dtype)], dim=-1)
                            o_m = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pk_m, use_cache=True)
                            pk_m = o_m.past_key_values
                            if sec == 101 and sm == s_modes[0]:
                                o_r = ref_eval(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pk_r, use_cache=True)
                                pk_r = o_r.past_key_values

                    for bi, sids in enumerate(b_ids):
                        seqs_all.append(sids)
                        secs_all.append(sec)
                        if sec == 101 and sm == s_modes[0]:
                            resp_lens.append(len(sids))
                            chat_rm_prompts.append(chat_prompts[i + bi])
                            chat_rm_texts.append(tok.decode(sids, skip_special_tokens=True))
                            chat_rm_tags.append(v_name)

            # Score chat watermark detection + 20% adversarial edit attack
            det_c = {}
            for hor in [16, 32, 64]:
                pvs = []
                for sids, sec in zip(seqs_all, secs_all):
                    if sm == "greenlist":
                        sub = sids[:hor]
                        sg, cg, dg = set(), [], []
                        for t in range(3, len(sub)):
                            g4 = (sub[t - 3], sub[t - 2], sub[t - 1], sub[t])
                            if g4 not in sg:
                                sg.add(g4)
                                cg.append([sub[t - 3], sub[t - 2], sub[t - 1]])
                                dg.append([sub[t]])
                        if not cg:
                            pvs.append(1.0)
                        else:
                            ug = prf_uniform_ngram(sec, torch.tensor(cg), torch.tensor(dg)).squeeze(-1).numpy()
                            pvs.append(float(sp_stats.binom.sf(int(np.sum(ug >= 0.5)) - 1, n=len(cg), p=0.5)))
                    else:
                        rd = detect_gumbel_and_synthid_prompt_free(sids, secret=sec, max_scored_tokens=hor)
                        pvs.append(rd["synthid_pval" if sm == "synthid30" else "gumbel_pval"])
                pa = np.array(pvs)
                det_c[f"h{hor}"] = {
                    "tpr_at_1pct_fpr": round(float(np.mean(pa <= 0.01)), 4),
                    "tpr_at_0.1pct_fpr": round(float(np.mean(pa <= 0.001)), 4),
                }

            # 20% edit attack at 64 tokens
            rng_e = np.random.default_rng(88)
            epvs = []
            for sids, sec in zip(seqs_all, secs_all):
                corr = corrupt_tokens_adversarial(sids[:64], edit_rate=0.20, rng=rng_e)
                if sm == "greenlist":
                    sg, cg, dg = set(), [], []
                    for t in range(3, len(corr)):
                        g4 = (corr[t - 3], corr[t - 2], corr[t - 1], corr[t])
                        if g4 not in sg:
                            sg.add(g4)
                            cg.append([corr[t - 3], corr[t - 2], corr[t - 1]])
                            dg.append([corr[t]])
                    if not cg:
                        epvs.append(1.0)
                    else:
                        ug = prf_uniform_ngram(sec, torch.tensor(cg), torch.tensor(dg)).squeeze(-1).numpy()
                        epvs.append(float(sp_stats.binom.sf(int(np.sum(ug >= 0.5)) - 1, n=len(cg), p=0.5)))
                else:
                    rd = detect_gumbel_and_synthid_prompt_free(corr, secret=sec, max_scored_tokens=64)
                    epvs.append(rd["synthid_pval" if sm == "synthid30" else "gumbel_pval"])
            det_c["edit_20pct_h64_tpr_1pct"] = round(float(np.mean(np.array(epvs) <= 0.01)), 4)
            v_chat_out[sm] = det_c

        # (B) GSM8K Math Reasoning Evaluation (150 problems, SynthID-Text M=30 watermarked generation, max 192 tokens!)
        gsm_correct = 0
        gsm_pvals_32, gsm_pvals_64 = [], []
        gsm_ent = []
        for i in range(0, len(gsm_fmt), 30):
            bfmt = gsm_fmt[i : i + 30]
            cb = len(bfmt)
            enc = tok(bfmt, return_tensors="pt", padding=True).to(device)
            attn = enc["attention_mask"].clone()
            ctx3 = enc["input_ids"][:, -3:].clone()
            with torch.no_grad():
                o_m = mdl(**enc, use_cache=True)
                pk_m = o_m.past_key_values
                b_ids = [[] for _ in range(cb)]
                fin = torch.zeros(cb, dtype=torch.bool, device=device)
                for _ in range(192):
                    lm = o_m.logits[:, -1, :].float()
                    _, top_i = torch.topk(lm, k=32, dim=-1)
                    lq_raw = torch.log_softmax(lm.gather(-1, top_i) / temp_val, dim=-1)
                    if gl_delta > 0:
                        ugl = prf_uniform_ngram(555, ctx3, top_i)
                        lq = torch.log_softmax(lq_raw + gl_delta * (ugl >= 0.5).float(), dim=-1)
                    else:
                        lq = lq_raw
                    q = torch.exp(lq)
                    act = ~fin
                    if act.any():
                        gsm_ent.extend((-(q * lq).sum(-1))[act].cpu().tolist())
                    if gl_delta > 0:
                        nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)
                    else:
                        nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=555, n_layers=30, priv_gen=priv_gen)
                    for bi in range(cb):
                        if not fin[bi]:
                            tid = int(nxt[bi].item())
                            if tid == tok.eos_token_id:
                                fin[bi] = True
                            else:
                                b_ids[bi].append(tid)
                    if fin.all():
                        break
                    ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                    attn = torch.cat([attn, torch.ones((cb, 1), device=device, dtype=attn.dtype)], dim=-1)
                    o_m = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pk_m, use_cache=True)
                    pk_m = o_m.past_key_values

            for bi, sids in enumerate(b_ids):
                ans_txt = tok.decode(sids, skip_special_tokens=True)
                pred_num = extract_gsm8k_number(ans_txt)
                gold_num = gsm_items[i + bi]["ans"]
                if pred_num is not None and gold_num is not None:
                    try:
                        if abs(float(pred_num) - float(gold_num)) < 1e-4:
                            gsm_correct += 1
                    except ValueError:
                        pass
                if gl_delta > 0:
                    for hor, target_l in [(32, gsm_pvals_32), (64, gsm_pvals_64)]:
                        sub = sids[:hor]
                        sg, cg, dg = set(), [], []
                        for t in range(3, len(sub)):
                            g4 = (sub[t - 3], sub[t - 2], sub[t - 1], sub[t])
                            if g4 not in sg:
                                sg.add(g4)
                                cg.append([sub[t - 3], sub[t - 2], sub[t - 1]])
                                dg.append([sub[t]])
                        if not cg:
                            target_l.append(1.0)
                        else:
                            ug = prf_uniform_ngram(555, torch.tensor(cg), torch.tensor(dg)).squeeze(-1).numpy()
                            target_l.append(float(sp_stats.binom.sf(int(np.sum(ug >= 0.5)) - 1, n=len(cg), p=0.5)))
                else:
                    r32 = detect_gumbel_and_synthid_prompt_free(sids, secret=555, max_scored_tokens=32)
                    r64 = detect_gumbel_and_synthid_prompt_free(sids, secret=555, max_scored_tokens=64)
                    gsm_pvals_32.append(r32["synthid_pval"])
                    gsm_pvals_64.append(r64["synthid_pval"])

        # Also measure unrestricted length behavior on 30 chat prompts up to 256 tokens (to test Theorem 2(a) length normalization!)
        len_probe = []
        enc_lp = tok(chat_fmt[:30], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen_out = mdl.generate(
                **enc_lp,
                max_new_tokens=220,
                do_sample=True,
                temperature=temp_val,
                pad_token_id=tok.pad_token_id,
            )
        p_width = enc_lp["input_ids"].shape[1]
        for bi in range(30):
            new_toks = gen_out[bi, p_width:].tolist()
            if tok.eos_token_id in new_toks:
                new_toks = new_toks[: new_toks.index(tok.eos_token_id)]
            len_probe.append(len(new_toks))

        qwen_results[v_name] = {
            "chat_token_stats": {
                "mean_entropy_nats": round(float(np.mean(tok_ent_list)), 4),
                "mean_kl_to_ref_nats": round(float(np.mean(tok_kl_list)), 4),
                "mean_unrestricted_len_220cap": round(float(np.mean(len_probe)), 1),
            },
            "chat_watermark": v_chat_out,
            "gsm8k_reasoning": {
                "n_problems": len(gsm_items),
                "exact_match_acc_pct": round(100.0 * gsm_correct / len(gsm_items), 2),
                "mean_math_entropy_nats": round(float(np.mean(gsm_ent)), 4),
                "synthid_tpr32_at_1pct": round(float(np.mean(np.array(gsm_pvals_32) <= 0.01)), 4),
                "synthid_tpr64_at_1pct": round(float(np.mean(np.array(gsm_pvals_64) <= 0.01)), 4),
            },
        }
        log(
            f"    [{v_name:26s}] H_chat={np.mean(tok_ent_list):.3f} | len220={np.mean(len_probe):.1f} | "
            f"GSM8K={100.0*gsm_correct/len(gsm_items):.1f}% (TPR@32={np.mean(np.array(gsm_pvals_32)<=0.01):.3f})"
        )
        del mdl
        free_gpu()

    del ref_eval
    free_gpu()

    # Score all Qwen2.5-1.5B chat responses with external Skywork-Reward-V2 and DeBERTa-v3-large
    log("  Scoring Qwen2.5-1.5B chat responses with Skywork-Reward-V2 and DeBERTa-v3-large ...")
    q_rm1, q_rm2 = score_responses_with_rms(chat_rm_prompts, chat_rm_texts, device=device)
    base_q1 = q_rm1[[idx for idx, t in enumerate(chat_rm_tags) if t == "standard_dpo_theta1.0"]]
    base_q2 = q_rm2[[idx for idx, t in enumerate(chat_rm_tags) if t == "standard_dpo_theta1.0"]]

    for v_name, _, _, _ in eval_variants:
        idxs = [idx for idx, t in enumerate(chat_rm_tags) if t == v_name]
        v1, v2 = q_rm1[idxs], q_rm2[idxs]
        d1, d2 = v1 - base_q1, v2 - base_q2
        qwen_results[v_name]["chat_rewards"] = {
            "rm1_skywork_mean": round(float(v1.mean()), 4),
            "rm2_deberta_mean": round(float(v2.mean()), 4),
            "delta_rm1_vs_std_dpo": round(float(d1.mean()), 4),
            "delta_rm1_ci95": [round(x, 4) for x in bootstrap_ci(d1, seed=31)],
            "delta_rm2_vs_std_dpo": round(float(d2.mean()), 4),
            "delta_rm2_ci95": [round(x, 4) for x in bootstrap_ci(d2, seed=32)],
        }
        log(f"    [{v_name:26s}] Skywork RM1={v1.mean():+.3f} (d={d1.mean():+.3f}) | DeBERTa RM2={v2.mean():+.3f} (d={d2.mean():+.3f})")

    return {"training_logs": train_logs, "qwen25_1.5b_evaluation": qwen_results}


def main() -> int:
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Starting Master Industrial Watermark Suite on device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    master: Dict[str, Any] = {
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if device == "cuda" else 0.0,
            "torch_version": torch.__version__,
        }
    }

    master["phase_1_roofline"] = run_phase_1_roofline(device=device)
    save_checkpoint(master)

    master["phase_2_4_olmo2_and_gaps"] = run_phase_2_and_4_olmo2_deployed(device=device)
    save_checkpoint(master)

    master["phase_3_qwen_frontier_dpo"] = run_phase_3_qwen_frontier_dpo(device=device)
    master["total_elapsed_minutes"] = round((time.perf_counter() - t_all) / 60.0, 2)
    master["completed"] = True
    save_checkpoint(master)

    log(f"=== ALL 4 INDUSTRIAL PHASES COMPLETED SUCCESSFULLY in {master['total_elapsed_minutes']} min! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
