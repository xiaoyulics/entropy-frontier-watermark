"""Bit-Exact 64-Bit SplitMix PRF, Distortion-Free Samplers & 4-Gram Deduplicated Detectors.

Implements:
  - `prf_uniform_ngram`: Deterministic 64-bit SplitMix hash mapping (sk, 3-gram, candidate, layer) -> (0, 1).
  - `sample_synthid_tournament_topk`: M-layer Google SynthID-Text iterated tournament coupling (Dathathri et al., 2024).
  - `sample_gumbel_max_topk`: Aaronson (2022) Gumbel-max exponential-minimum coupling.
  - `detect_watermarks_prompt_free`: Exact finite-sample discrete WeightedMean & Gamma(n_u, 1) detectors
    over deduplicated 4-grams (Algorithm 4, Part B).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as sp_stats
import torch


_SYNTHID_WM_SF_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _splitmix64_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact 64-bit SplitMix hash in signed int64 two's-complement arithmetic."""
    z = x + (-7046029254386353131)
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    return z


def prf_uniform_ngram(
    secret: int,
    ctx_3gram: torch.Tensor,   # [B, 3] int64
    cand_ids: torch.Tensor,    # [B, K] or [B, 1] int64
    layer_ids: Optional[torch.Tensor] = None,  # [M] int64 for M-layer tournament
) -> torch.Tensor:
    """Map (secret_key, 3-gram prefix, candidate_id, layer_m) deterministically to Unif(0, 1) in float64."""
    c0 = ctx_3gram[:, 0:1].to(torch.int64)
    c1 = ctx_3gram[:, 1:2].to(torch.int64)
    c2 = ctx_3gram[:, 2:3].to(torch.int64)
    h_ctx = _splitmix64_torch(c0 * 1315423911 + c1 * 2654435761 + c2 * 97531 + int(secret) * 1000003)
    h_tok = _splitmix64_torch(h_ctx ^ (cand_ids.to(torch.int64) * 2246822519))
    if layer_ids is not None:
        lid = layer_ids.to(torch.int64).view(1, -1, 1)
        h_all = _splitmix64_torch(h_tok.unsqueeze(1) ^ (lid * 3266489917))
    else:
        h_all = h_tok
    u53 = ((h_all >> 11) & ((1 << 53) - 1)).to(torch.float64)
    return (u53 + 0.5) / float(1 << 53)


def sample_gumbel_max_topk(
    probs_topk: torch.Tensor,  # [B, K]
    cand_ids: torch.Tensor,    # [B, K] int64
    ctx_3gram: torch.Tensor,   # [B, 3] int64
    secret: int,
) -> torch.Tensor:
    """Distortion-free Gumbel-max keyed token sampler: argmax_v [log q(v) - log(-log U_v)]."""
    p = probs_topk.to(torch.float64).clamp_min(1e-30)
    p = p / p.sum(dim=-1, keepdim=True)
    u = prf_uniform_ngram(secret, ctx_3gram, cand_ids)
    gumbel_scores = torch.log(p) - torch.log(-torch.log(u))
    idx = gumbel_scores.argmax(dim=-1, keepdim=True)
    return cand_ids.gather(-1, idx).squeeze(-1)


def sample_synthid_tournament_topk(
    probs_topk: torch.Tensor,  # [B, K]
    cand_ids: torch.Tensor,    # [B, K] int64
    ctx_3gram: torch.Tensor,   # [B, 3] int64
    secret: int,
    n_layers: int = 30,
    priv_gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Exact single-step distortion-free M-layer SynthID-Text tournament sampler (Eq. 11 & Lemma 2.1)."""
    q = probs_topk.to(torch.float64).clamp_min(0.0)
    q = q / q.sum(dim=-1, keepdim=True)
    layers = torch.arange(n_layers, device=probs_topk.device, dtype=torch.int64)
    u = prf_uniform_ngram(secret, ctx_3gram, cand_ids, layer_ids=layers)
    g_bits = (u >= 0.5).to(torch.float64)

    for m in range(n_layers):
        gm = g_bits[:, m, :]
        mean_g = (q * gm).sum(dim=-1, keepdim=True)
        q = (q * (1.0 + gm - mean_g)).clamp_min(0.0)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    sampled_idx = torch.multinomial(q.to(torch.float32), num_samples=1, generator=priv_gen)
    return cand_ids.gather(-1, sampled_idx).squeeze(-1)


def _get_synthid_weighted_sf(n_u: int, n_layers: int = 30) -> np.ndarray:
    """Exact discrete survival function P_0(S >= s) for WeightedMean sum_{t=1}^{n_u} sum_{m=1}^M (M+1-m) g_{t,m}."""
    key = (n_u, n_layers)
    if key in _SYNTHID_WM_SF_CACHE:
        return _SYNTHID_WM_SF_CACHE[key]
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
    sf = np.cumsum(pmf[::-1])[::-1].copy()
    _SYNTHID_WM_SF_CACHE[key] = sf
    return sf


def detect_watermarks_prompt_free(
    token_seq: List[int],
    secret: int,
    max_scored_tokens: int = 64,
    n_layers: int = 30,
) -> Dict[str, float]:
    """Prompt-free black-box text detector over deduplicated 4-grams U_n (exact Type-I FPR control)."""
    seq = token_seq[:max_scored_tokens]
    if len(seq) < 4:
        return {"n_unique": 0, "gumbel_pval": 1.0, "synthid_pval": 1.0, "synthid_wm_score": 0.5}

    seen = set()
    ctxs, cands = [], []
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

    # Gumbel-max exact Gamma(n_u, 1) test
    u_gum = prf_uniform_ngram(secret, ctx_t, cand_t).squeeze(-1).numpy()
    s_gum = float(np.sum(-np.log(np.clip(1.0 - u_gum, 1e-16, 1.0))))
    pval_gum = float(sp_stats.gamma.sf(s_gum, a=n_u, scale=1.0))

    # SynthID-Text exact finite-sample WeightedMean test
    layers = torch.arange(n_layers, dtype=torch.int64)
    u_syn = prf_uniform_ngram(secret, ctx_t, cand_t, layer_ids=layers).squeeze(-1).numpy()
    g_mat = (u_syn >= 0.5).astype(np.int64)
    weights = np.arange(n_layers, 0, -1, dtype=np.int64)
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
    """Apply random token substitutions, deletions, and insertions at rate eta in [0, 1)."""
    if edit_rate <= 0.0:
        return list(token_seq)
    gen = rng if rng is not None else np.random.default_rng(0)
    out: List[int] = []
    for tok in token_seq:
        if gen.random() < edit_rate:
            mode = int(gen.integers(0, 3))
            if mode == 0:
                out.append(int(gen.integers(vocab_low, vocab_high)))  # substitution
            elif mode == 1:
                continue  # deletion
            else:
                out.append(int(gen.integers(vocab_low, vocab_high)))  # insertion
                out.append(tok)
        else:
            out.append(tok)
    return out
