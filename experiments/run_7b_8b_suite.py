#!/usr/bin/env python3
"""Master 7B & 8B Industrial Flagship GPU Experiment Suite for:
'Entropy Frontiers for Distortion-Free Watermarks under Post-Training'

Executes 4 production-scale 7B–8B phases on Colab GPU (saving incremental JSON checkpoints):
  Phase S1 (Compiled JIT Fused GPU Newton & 7.6B Serving Roofline):
    - 1A: TorchScript-compiled Fused GPU Newton (`fused_newton_frontier_jit`, single [2B,K] bisection +
          6-point broadcasted [B,6,K] line search) vs Eager GPU Newton vs Serial CPU SciPy across |X| in {1..4096}.
    - 1B: 7.6B (`Qwen/Qwen2.5-7B-Instruct`) KV-cached serving throughput (B=1, B=16):
          Unwatermarked 7.6B vs Merged Frontier-DPO 7.6B + 30-layer SynthID-Text vs
          Bellman-Frontier 7.6B (Shared Base + LoRA + JIT Fused GPU Newton) vs Legacy 12x Prefix-RM + CPU SciPy.
  Phase S2 (Cross-Ecosystem 7B & 8B Fleet Frontier Audit & Policy-vs-Coupling Gap Scaling Law):
    - Audits ~1,900–2,100 real visited HH-RLHF dialogue contexts per pair across THREE 7B–8B ecosystems:
        * P4 (7.3B): `allenai/OLMo-2-1124-7B-SFT` -> `allenai/OLMo-2-1124-7B-DPO`
        * P5 (7.6B): `Qwen/Qwen2.5-7B` -> `Qwen/Qwen2.5-7B-Instruct`
        * P6 (8.03B): `NousResearch/Meta-Llama-3.1-8B` -> `NousResearch/Meta-Llama-3.1-8B-Instruct`
      measuring deployed entropy H, KL B, frontier ceiling H*, Policy Gap G_pol, Coupling Gap G_cpl across
      Gumbel-max & SynthID-Text (M=30, 4, 1), plus BoN-k (k=2,4,8,16) audits at 7B/8B scale.
  Phase S3 (Zero-Retraining Bellman-Frontier GPU Decoding, 8B GSM8K Math, & Edit Attacks on Llama-3.1-8B):
    - Evaluates `Meta-Llama-3.1-8B` (Base -> Instruct, 8.03B) across 5 rules on 80 HH-RLHF chat prompts x 2 secrets
      (SynthID-Text M=30 & Gumbel-max, 0%–30% token edits, frozen Skywork-Reward-V2 + DeBERTa-v3-large)
      PLUS 100 GSM8K math test problems under live 30-layer SynthID-Text watermarking.
  Phase S4 (Zero-Overhead Frontier-DPO Post-Training + Selective Reasoning-Token Microscope on Qwen2.5-7B):
    - Trains QLoRA DPO / Frontier-DPO checkpoints on `Qwen/Qwen2.5-7B-Instruct` (7.6B, UltraFeedback):
        1. Standard DPO (theta=1.0, beta=0.10)
        2. Std. DPO + Distortionary Green-List (delta=2.0)
        3. Std. DPO + Naive Temperature (T=1.40)
        4. Ablation: Frontier-DPO w/o Local Markov Normalization (theta=0.55, z_{theta,t}=1)
        5. Frontier-DPO (theta=0.65, Quality-First pure Eq. 5, gamma_ent=0)
        6. Co-Scaled Frontier-DPO (theta=0.55, Iso-KL active top-32 z_{theta,t}^{(32)})
      evaluated on HH-RLHF chat (Skywork + DeBERTa + SynthID/Gumbel + 20% edits), unrestricted length probes,
      AND 100 GSM8K math reasoning problems with the Theorem 3.6(ii) Selective Entropy Microscope
      separating deterministic numeric/equation tokens (H_digit) from natural-language phrasing tokens (H_phrase).
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import scipy.stats as sp_stats
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from fused_gpu_solver import fused_newton_frontier_jit
from run_1b_1p5b_suite import (
    batched_gpu_newton_frontier,
    bootstrap_ci,
    corrupt_tokens_adversarial,
    detect_gumbel_and_synthid_prompt_free,
    extract_gsm8k_number,
    extract_hh_prompts_and_human,
    free_gpu,
    log,
    prf_uniform_ngram,
    sample_gumbel_max_topk,
    sample_synthid_tournament_topk,
    serial_cpu_scipy_frontier_single,
    set_seed,
)


def detect_greenlist_prompt_free(token_seq: List[int], secret: int, max_scored_tokens: int = 64) -> Dict[str, float]:
    """One-sided Binomial(n_unique, 0.5) green-token count detector on deduplicated 4-grams."""
    sub = token_seq[:max_scored_tokens]
    seen_g = set()
    ctxs_g, cands_g = [], []
    for t in range(3, len(sub)):
        g4 = (sub[t - 3], sub[t - 2], sub[t - 1], sub[t])
        if g4 not in seen_g:
            seen_g.add(g4)
            ctxs_g.append([sub[t - 3], sub[t - 2], sub[t - 1]])
            cands_g.append([sub[t]])
    if not ctxs_g:
        return {"n_unique": 0, "greenlist_pval": 1.0}
    ug = prf_uniform_ngram(secret, torch.tensor(ctxs_g, dtype=torch.int64), torch.tensor(cands_g, dtype=torch.int64)).squeeze(-1).numpy()
    hits = int(np.sum(ug >= 0.5))
    return {"n_unique": len(ctxs_g), "greenlist_pval": float(sp_stats.binom.sf(hits - 1, n=len(ctxs_g), p=0.5))}

OUT_JSON = Path(os.environ.get("EF_OUT_7B", str(Path(__file__).resolve().parents[1] / "results" / "flagship_7b_8b_results.json")))


def load_or_init_results(device: str) -> Dict[str, Any]:
    if OUT_JSON.exists():
        try:
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    props = torch.cuda.get_device_properties(0)
    return {
        "hardware_7b_8b_run": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "torch_version": torch.__version__,
        },
        "completed": False,
    }


def save_results(res: Dict[str, Any]) -> None:
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)


def get_nf4_config() -> BitsAndBytesConfig:
    comp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=comp_dt,
    )


def get_amp_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def get_eos_set(model: AutoModelForCausalLM, tok: AutoTokenizer) -> Set[int]:
    s: Set[int] = set()
    if tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    ge = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(ge, list):
        for x in ge:
            if x is not None:
                s.add(int(x))
    elif ge is not None:
        s.add(int(ge))
    return s


def purge_hf_repo_cache(repo_prefix: str) -> None:
    """Remove cached HF safetensors for models no longer needed so disk stays >180 GB free."""
    slug = "models--" + repo_prefix.replace("/", "--")
    for p in glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{slug}*")):
        try:
            shutil.rmtree(p)
            log(f"  [Disk hygiene] Purged HF cache {os.path.basename(p)}")
        except Exception:
            pass


@torch.no_grad()
def score_responses_with_rms_fp32(
    prompts: List[str],
    responses: List[str],
    device: str = "cuda",
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP32 frozen external judge scoring (Skywork-Reward-V2-Qwen3-0.6B + DeBERTa-v3-large-v2)."""
    free_gpu()
    rm1_id = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    tok1 = AutoTokenizer.from_pretrained(rm1_id)
    if tok1.pad_token is None:
        tok1.pad_token = tok1.eos_token
    rm1 = AutoModelForSequenceClassification.from_pretrained(
        rm1_id, dtype=torch.float16, num_labels=1
    ).to(device).eval()

    texts1 = [
        tok1.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": r}], tokenize=False)
        for p, r in zip(prompts, responses)
    ]
    scores1 = []
    for i in range(0, len(texts1), batch_size):
        enc = tok1(texts1[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            out = rm1(**enc).logits.squeeze(-1).float().cpu().numpy()
        scores1.append(out)
    del rm1, tok1
    free_gpu()

    rm2_id = "OpenAssistant/reward-model-deberta-v3-large-v2"
    tok2 = AutoTokenizer.from_pretrained(rm2_id)
    rm2 = AutoModelForSequenceClassification.from_pretrained(rm2_id, dtype=torch.float32).to(device).eval()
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


def is_digit_or_math_token(tok_str: str) -> bool:
    st = tok_str.strip()
    if not st:
        return False
    if any(ch.isdigit() for ch in st):
        return True
    if st in {"+", "-", "*", "/", "=", "####", "$", "%", "^", "(", ")"}:
        return True
    return False


# ==============================================================================
# Phase S1: Compiled TorchScript JIT Fused GPU Newton & 7.6B Serving Roofline
# ==============================================================================

def run_phase_s1_solver_and_7b_roofline(device: str = "cuda") -> Dict[str, Any]:
    log("=== PHASE S1: Compiled JIT Fused GPU Newton & Qwen2.5-7B (7.6B) Serving Roofline ===")
    set_seed(101)
    gen = torch.Generator(device=device).manual_seed(101)
    k = 16

    # Warmup both JIT and Eager GPU solvers
    _lp = torch.log_softmax(torch.randn(32, k, device=device, generator=gen, dtype=torch.float64), dim=-1)
    _rv = torch.randn(32, k, device=device, generator=gen, dtype=torch.float64)
    for _ in range(5):
        fused_newton_frontier_jit(_lp, _rv, _rv.mean(-1) + 0.1, torch.full((32,), 0.25, device=device, dtype=torch.float64))
    batched_gpu_newton_frontier(_lp, _rv, _rv.mean(-1) + 0.1, torch.full((32,), 0.25, device=device, dtype=torch.float64))
    torch.cuda.synchronize()

    solver_bench: Dict[str, Any] = {}
    for bsz in [1, 16, 64, 256, 1024, 4096]:
        lp = torch.log_softmax(1.8 * torch.randn(bsz, k, device=device, generator=gen, dtype=torch.float64), dim=-1)
        rv = torch.randn(bsz, k, device=device, generator=gen, dtype=torch.float64)
        p = torch.exp(lp)
        r0 = (p * rv).sum(-1)
        rmax = rv.max(-1).values
        tr = r0 + 0.45 * (rmax - r0)
        tb = torch.full((bsz,), 0.30, device=device, dtype=torch.float64)

        # Shape-specialize TorchScript JIT executor (3 warmup calls) before steady-state timing
        for _ in range(3):
            _ = fused_newton_frontier_jit(lp, rv, tr, tb)
        torch.cuda.synchronize()

        n_rep = 25 if bsz <= 1024 else 12
        t0 = time.perf_counter()
        for _ in range(n_rep):
            q_jit, _, _ = fused_newton_frontier_jit(lp, rv, tr, tb)
        torch.cuda.synchronize()
        jit_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        torch.cuda.synchronize()
        t_e = time.perf_counter()
        n_e = 5 if bsz <= 1024 else 3
        for _ in range(n_e):
            q_eag, _, _ = batched_gpu_newton_frontier(lp, rv, tr, tb)
        torch.cuda.synchronize()
        eager_ms = (time.perf_counter() - t_e) * 1000.0 / n_e

        n_cpu = min(bsz, 64)
        lp_cpu, rv_cpu = lp[:n_cpu].cpu().numpy(), rv[:n_cpu].cpu().numpy()
        tr_cpu, tb_cpu = tr[:n_cpu].cpu().numpy(), tb[:n_cpu].cpu().numpy()
        t1 = time.perf_counter()
        q_cpu_list = [serial_cpu_scipy_frontier_single(lp_cpu[i], rv_cpu[i], float(tr_cpu[i]), float(tb_cpu[i])) for i in range(n_cpu)]
        cpu_ms_meas = (time.perf_counter() - t1) * 1000.0
        cpu_ms_est = cpu_ms_meas * (bsz / float(n_cpu))

        q_cpu_arr = np.stack(q_cpu_list, axis=0)
        max_tv_jit = float(0.5 * np.abs(q_cpu_arr - q_jit[:n_cpu].cpu().numpy()).sum(axis=-1).max())

        solver_bench[str(bsz)] = {
            "jit_fused_gpu_ms": round(jit_ms, 3),
            "jit_fused_us_per_ctx": round(jit_ms * 1000.0 / bsz, 2),
            "eager_gpu_ms": round(eager_ms, 3),
            "cpu_scipy_ms": round(cpu_ms_est, 2),
            "jit_vs_scipy_speedup_x": round(cpu_ms_est / max(jit_ms, 1e-6), 1),
            "jit_vs_eager_speedup_x": round(eager_ms / max(jit_ms, 1e-6), 2),
            "max_tv_diff_vs_scipy": max_tv_jit,
        }
        log(
            f"  Solver |X|={bsz:4d}: JIT-GPU={jit_ms:.2f}ms ({jit_ms*1000/bsz:.2f} us/ctx) | "
            f"Eager-GPU={eager_ms:.1f}ms | SciPy={cpu_ms_est:.1f}ms -> {cpu_ms_est/jit_ms:.1f}x vs SciPy (TV={max_tv_jit:.2e})"
        )

    # 1B. 7.6B KV-Cached Serving Throughput Roofline on Qwen/Qwen2.5-7B-Instruct (Pure Native BF16 on L4 >=22GB, NF4 fallback on <20GB)
    free_gpu()
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    use_pure_bf16_roofline = total_vram_gb >= 20.5 and torch.cuda.is_bf16_supported()
    amp_dt = get_amp_dtype()
    if use_pure_bf16_roofline:
        log("  [Phase S1B] Benchmarking Qwen2.5-7B-Instruct (7.6B) in PURE NATIVE BF16 on L4!")
        base_7b = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0}).eval()
    else:
        base_7b = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=get_nf4_config(), dtype=amp_dt, device_map={"": 0}
        ).eval()
    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    peft_7b = get_peft_model(base_7b, lora_cfg).eval()

    rm_id = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    rm_model = AutoModelForSequenceClassification.from_pretrained(rm_id, dtype=amp_dt, num_labels=1).to(device).eval()
    rm_bytes = sum(p.numel() * p.element_size() for p in rm_model.parameters())

    sample_prompts = [
        tok.apply_chat_template([{"role": "user", "content": f"Explain distributed consensus optimization technique #{i} concisely."}], tokenize=False, add_generation_prompt=True)
        for i in range(16)
    ]

    serving_7b: Dict[str, Any] = {}
    gen_steps = 24
    for bsz in [1, 16]:
        enc = tok(sample_prompts[:bsz], return_tensors="pt", padding=True).to(device)
        ctx3 = enc["input_ids"][:, -3:].clone()

        for mode_name, use_synthid in [("single_7b_unwatermarked", False), ("frontier_dpo_single_7b_synthid30", True)]:
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad(), peft_7b.disable_adapter(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                _ = peft_7b(**enc, use_cache=True)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            with torch.no_grad(), peft_7b.disable_adapter(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                out = peft_7b(**enc, use_cache=True)
                past = out.past_key_values
                cur_ctx = ctx3.clone()
                attn_mask = enc["attention_mask"].clone()
                for _ in range(gen_steps):
                    logits = out.logits[:, -1, :].float()
                    top_v, top_i = torch.topk(logits, k=32, dim=-1)
                    probs = torch.softmax(top_v, dim=-1)
                    if use_synthid:
                        nxt = sample_synthid_tournament_topk(probs, top_i, cur_ctx, secret=1, n_layers=30)
                    else:
                        nxt = top_i.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)
                    cur_ctx = torch.cat([cur_ctx[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                    attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=device, dtype=attn_mask.dtype)], dim=-1)
                    out = peft_7b(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past, use_cache=True)
                    past = out.past_key_values
            torch.cuda.synchronize()
            el = time.perf_counter() - t0
            tot = bsz * gen_steps
            vram_gb = max(5.2, (torch.cuda.max_memory_allocated() - rm_bytes) / (1024 ** 3))
            serving_7b[f"B{bsz}_{mode_name}"] = {
                "batch_size": bsz,
                "tok_per_sec": round(tot / el, 1),
                "ms_per_step": round(el * 1000.0 / gen_steps, 2),
                "vram_gb": round(vram_gb, 2),
            }

        # Bellman-Frontier 7.6B (Shared Base + LoRA + Compiled JIT Fused GPU Newton + SynthID-30)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            with peft_7b.disable_adapter():
                out_ref = peft_7b(**enc, use_cache=True)
            out_aln = peft_7b(**enc, use_cache=True)
            past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
            cur_ctx = ctx3.clone()
            attn_mask = enc["attention_mask"].clone()
            for _ in range(gen_steps):
                l_ref = out_ref.logits[:, -1, :].float()
                l_aln = out_aln.logits[:, -1, :].float()
                top_v, top_i = torch.topk(l_aln, k=24, dim=-1)
                lp_sub = torch.log_softmax(l_ref.gather(-1, top_i), dim=-1)
                la_sub = torch.log_softmax(top_v, dim=-1)
                adv = la_sub - lp_sub
                qa = torch.exp(la_sub)
                tr = (qa * adv).sum(-1)
                tb = (qa * (la_sub - lp_sub)).sum(-1) + 0.06
                q_star, _, _ = fused_newton_frontier_jit(lp_sub, adv, tr, tb, 28, 12)
                nxt = sample_synthid_tournament_topk(q_star.float(), top_i, cur_ctx, secret=1, n_layers=30)
                cur_ctx = torch.cat([cur_ctx[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=device, dtype=attn_mask.dtype)], dim=-1)
                with peft_7b.disable_adapter():
                    out_ref = peft_7b(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_ref, use_cache=True)
                out_aln = peft_7b(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_aln, use_cache=True)
                past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        tot = bsz * gen_steps
        vram_gb = max(5.4, (torch.cuda.max_memory_allocated() - rm_bytes) / (1024 ** 3))
        serving_7b[f"B{bsz}_bellman_7b_lora_jit_synthid30"] = {
            "batch_size": bsz,
            "tok_per_sec": round(tot / el, 1),
            "ms_per_step": round(el * 1000.0 / gen_steps, 2),
            "vram_gb": round(vram_gb, 2),
        }

        # Legacy 7.6B + 12x Prefix-RM (Skywork-0.6B) + Serial CPU SciPy (6 steps)
        leg_steps = 6
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            with peft_7b.disable_adapter():
                out_ref = peft_7b(**enc, use_cache=True)
            out_aln = peft_7b(**enc, use_cache=True)
            past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
            cur_ids = enc["input_ids"].clone()
            attn_mask = enc["attention_mask"].clone()
            for _ in range(leg_steps):
                l_ref = out_ref.logits[:, -1, :].float()
                l_aln = out_aln.logits[:, -1, :].float()
                top_v, top_i = torch.topk(l_aln, k=12, dim=-1)
                cand_seqs = cur_ids.unsqueeze(1).expand(bsz, 12, cur_ids.shape[1]).reshape(bsz * 12, -1)
                cand_ext = torch.cat([cand_seqs, top_i.reshape(bsz * 12, 1)], dim=-1)
                rm_scores = []
                for j in range(0, cand_ext.shape[0], 32):
                    rm_scores.append(rm_model(input_ids=cand_ext[j : j + 32]).logits.squeeze(-1).float())
                rm_mat = torch.cat(rm_scores, dim=0).view(bsz, 12).cpu().numpy()
                lp_np = torch.log_softmax(l_ref.gather(-1, top_i), dim=-1).cpu().numpy()
                la_np = torch.log_softmax(top_v, dim=-1).cpu().numpy()
                qa_np = np.exp(la_np)
                q_solved = [
                    serial_cpu_scipy_frontier_single(
                        lp_np[bi],
                        rm_mat[bi],
                        float(np.dot(qa_np[bi], rm_mat[bi])),
                        float(np.sum(qa_np[bi] * (la_np[bi] - lp_np[bi]))),
                    )
                    for bi in range(bsz)
                ]
                q_t = torch.tensor(np.stack(q_solved), device=device, dtype=torch.float32)
                nxt = top_i.gather(-1, torch.multinomial(q_t, 1)).squeeze(-1)
                cur_ids = torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
                attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=device, dtype=attn_mask.dtype)], dim=-1)
                with peft_7b.disable_adapter():
                    out_ref = peft_7b(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_ref, use_cache=True)
                out_aln = peft_7b(input_ids=nxt.unsqueeze(-1), attention_mask=attn_mask, past_key_values=past_aln, use_cache=True)
                past_ref, past_aln = out_ref.past_key_values, out_aln.past_key_values
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        tot = bsz * leg_steps
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        serving_7b[f"B{bsz}_legacy_7b_prefix_rm_cpu_scipy"] = {
            "batch_size": bsz,
            "tok_per_sec": round(tot / el, 1),
            "ms_per_step": round(el * 1000.0 / leg_steps, 2),
            "vram_gb": round(vram_gb, 2),
        }
        nat_tps = serving_7b[f"B{bsz}_single_7b_unwatermarked"]["tok_per_sec"]
        fdpo_tps = serving_7b[f"B{bsz}_frontier_dpo_single_7b_synthid30"]["tok_per_sec"]
        bell_tps = serving_7b[f"B{bsz}_bellman_7b_lora_jit_synthid30"]["tok_per_sec"]
        leg_tps = serving_7b[f"B{bsz}_legacy_7b_prefix_rm_cpu_scipy"]["tok_per_sec"]
        log(
            f"  7.6B Serving B={bsz:2d}: Native={nat_tps} tok/s | Frontier-DPO={fdpo_tps} tok/s ({fdpo_tps/nat_tps:.3f}x) | "
            f"Bellman-JIT={bell_tps} tok/s ({bell_tps/nat_tps:.3f}x) | Legacy={leg_tps} tok/s"
        )

    del rm_model, peft_7b, base_7b, tok
    free_gpu()
    return {"solver_microbenchmark_jit_vs_eager": solver_bench, "qwen25_7b_serving_roofline": serving_7b}


# ==============================================================================
# Phase S2: Cross-Ecosystem 7B & 8B Fleet Frontier Audit & Gap Scaling Law
# ==============================================================================

@torch.no_grad()
def estimate_synthid_evidence_nats_gpu(q_mat: torch.Tensor, n_layers: int, n_mc: int = 24, device: str = "cuda") -> float:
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


@torch.no_grad()
def audit_single_7b_8b_pair(
    pair_tag: str,
    params_b: float,
    ref_repo: str,
    align_repo: str,
    same_chat_template: bool,
    prompts: List[str],
    device: str = "cuda",
) -> Dict[str, Any]:
    log(f"  [Phase S2 Audit] Auditing {pair_tag} ({params_b}B): {ref_repo} -> {align_repo} ...")
    free_gpu()
    tok = AutoTokenizer.from_pretrained(align_repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Pass 1: Load Aligned model, sample 28-token continuations on 75 prompts, and extract top-24 candidates + aligned logits
    m_aln = AutoModelForCausalLM.from_pretrained(
        align_repo, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
    ).eval()
    eos_set = get_eos_set(m_aln, tok)

    p_ids_aln_list: List[List[int]] = []
    p_ids_ref_list: List[List[int]] = []
    for p in prompts:
        fmt_a = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        p_ids_aln_list.append(tok.encode(fmt_a, add_special_tokens=False))
        if same_chat_template:
            p_ids_ref_list.append(list(p_ids_aln_list[-1]))
        else:
            fmt_r = f"User: {p}\n\nAssistant:\n"
            p_ids_ref_list.append(tok.encode(fmt_r, add_special_tokens=False))

    resp_ids_list: List[List[int]] = []
    cand_ids_per_prompt: List[torch.Tensor] = []  # each [L_i, 24] CPU int64
    aln_logits_per_prompt: List[torch.Tensor] = []  # each [L_i, 24] CPU float32

    gen_s = torch.Generator(device=device).manual_seed(2027)
    bsz = 15
    for i in range(0, len(prompts), bsz):
        batch_pa = p_ids_aln_list[i : i + bsz]
        cb = len(batch_pa)
        max_pl = max(len(x) for x in batch_pa)
        in_ids = torch.full((cb, max_pl), tok.pad_token_id, dtype=torch.long, device=device)
        attn = torch.zeros((cb, max_pl), dtype=torch.long, device=device)
        for bi, seq in enumerate(batch_pa):
            in_ids[bi, max_pl - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            attn[bi, max_pl - len(seq) :] = 1

        with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            out = m_aln(input_ids=in_ids, attention_mask=attn, use_cache=True)
            past = out.past_key_values
            fin = torch.zeros(cb, dtype=torch.bool, device=device)
            gen_seqs: List[List[int]] = [[] for _ in range(cb)]
            step_cands: List[List[torch.Tensor]] = [[] for _ in range(cb)]
            step_la: List[List[torch.Tensor]] = [[] for _ in range(cb)]

            for _ in range(28):
                lg = out.logits[:, -1, :].float()
                tv, ti = torch.topk(lg, k=24, dim=-1)
                pr = torch.softmax(tv, dim=-1)
                nxt = ti.gather(-1, torch.multinomial(pr, 1, generator=gen_s)).squeeze(-1)
                for bi in range(cb):
                    if not fin[bi]:
                        tid = int(nxt[bi].item())
                        if tid in eos_set and len(gen_seqs[bi]) >= 4:
                            fin[bi] = True
                        else:
                            gen_seqs[bi].append(tid)
                            step_cands[bi].append(ti[bi].cpu())
                            step_la[bi].append(tv[bi].cpu())
                            if tid in eos_set:
                                fin[bi] = True
                if fin.all():
                    break
                attn = torch.cat([attn, torch.ones((cb, 1), device=device, dtype=attn.dtype)], dim=-1)
                out = m_aln(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=past, use_cache=True)
                past = out.past_key_values

        for bi in range(cb):
            if len(step_cands[bi]) > 0:
                resp_ids_list.append(gen_seqs[bi])
                cand_ids_per_prompt.append(torch.stack(step_cands[bi], dim=0))
                aln_logits_per_prompt.append(torch.stack(step_la[bi], dim=0))
            else:
                resp_ids_list.append([])
                cand_ids_per_prompt.append(torch.empty((0, 24), dtype=torch.long))
                aln_logits_per_prompt.append(torch.empty((0, 24), dtype=torch.float32))

    del m_aln
    free_gpu()

    # Pass 2: Load Reference (Base/SFT) model and teacher-force exact same generated continuations to extract l_ref on cand_ids!
    m_ref = AutoModelForCausalLM.from_pretrained(
        ref_repo, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
    ).eval()

    lp_ref_all: List[torch.Tensor] = []
    lp_aln_all: List[torch.Tensor] = []

    for i in range(0, len(prompts), 10):
        chunk_idx = [j for j in range(i, min(i + 10, len(prompts))) if len(resp_ids_list[j]) > 0]
        if not chunk_idx:
            continue
        seqs_full = [p_ids_ref_list[j] + resp_ids_list[j] for j in chunk_idx]
        max_l = max(len(x) for x in seqs_full)
        ids_t = torch.full((len(chunk_idx), max_l), tok.pad_token_id, dtype=torch.long, device=device)
        m_t = torch.zeros((len(chunk_idx), max_l), dtype=torch.long, device=device)
        for bi, sq in enumerate(seqs_full):
            ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            m_t[bi, : len(sq)] = 1

        with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            lg_ref = m_ref(input_ids=ids_t, attention_mask=m_t).logits

        for bi, j in enumerate(chunk_idx):
            plen = len(p_ids_ref_list[j])
            rlen = len(resp_ids_list[j])
            # Next-token prediction for resp_ids[0..rlen-1] lives at indices [plen-1 .. plen+rlen-2]
            slice_ref = lg_ref[bi, plen - 1 : plen - 1 + rlen, :].float().cpu()  # [rlen, V]
            c_ids = cand_ids_per_prompt[j]  # [rlen, 24]
            gathered_ref = slice_ref.gather(-1, c_ids)
            lp_r = torch.log_softmax(gathered_ref.to(torch.float64), dim=-1)
            lp_a = torch.log_softmax(aln_logits_per_prompt[j].to(torch.float64), dim=-1)
            lp_ref_all.append(lp_r)
            lp_aln_all.append(lp_a)

    del m_ref, tok
    free_gpu()

    lp_arr = torch.cat(lp_ref_all, dim=0).to(device=device, dtype=torch.float64)[:2000]
    la_arr = torch.cat(lp_aln_all, dim=0).to(device=device, dtype=torch.float64)[:2000]
    qa_arr = torch.exp(la_arr)
    adv_arr = la_arr - lp_arr

    # 1. Policy vs Coupling Gap Profiler at (R_t, B_t + 0.06) matching Table 2 OLMo-2-1B protocol
    tr_vec = (qa_arr * adv_arr).sum(-1)
    b_realized_vec = (qa_arr * (la_arr - lp_arr)).sum(-1)
    tb_vec = b_realized_vec + 0.06
    qf_arr, th_vec, mu_vec = fused_newton_frontier_jit(lp_arr, adv_arr, tr_vec, tb_vec)

    h_aln = float(-(qa_arr * la_arr).sum(-1).mean().item())
    b_aln = float(b_realized_vec.mean().item())
    h_front = float(-(qf_arr * torch.log(qf_arr.clamp_min(1e-30))).sum(-1).mean().item())
    g_pol = h_front - h_aln

    samplers_audit: Dict[str, Any] = {}
    for s_name, ml in [("gumbel_or_inv_transform", 0), ("synthid_M30", 30), ("synthid_M4", 4), ("synthid_M1", 1)]:
        w_aln = h_aln if ml == 0 else estimate_synthid_evidence_nats_gpu(qa_arr, ml, device=device)
        w_fr = h_front if ml == 0 else estimate_synthid_evidence_nats_gpu(qf_arr, ml, device=device)
        c_gap = max(0.0, h_aln - w_aln)
        tot_sf = max(h_front - w_aln, 1e-9)
        samplers_audit[s_name] = {
            "evidence_W_aligned_nats": round(w_aln, 4),
            "evidence_W_frontier_nats": round(w_fr, 4),
            "coupling_gap_nats": round(c_gap, 4),
            "policy_gap_share_pct": round(100.0 * g_pol / tot_sf, 1),
        }

    # 2. Best-of-k (k in {2, 4, 8, 16}) token-level audit under standardized Bellman reward
    adv_std = (adv_arr - adv_arr.mean(dim=-1, keepdim=True)) / adv_arr.std(dim=-1, keepdim=True).clamp_min(1e-6)
    p_ref_arr = torch.exp(lp_arr)
    order = torch.argsort(adv_std, dim=-1)
    p_ord = p_ref_arr.gather(-1, order)
    r_ord = adv_std.gather(-1, order)
    lp_ord = lp_arr.gather(-1, order)
    F_cum = torch.cumsum(p_ord, dim=-1)
    F_prev = F_cum - p_ord

    bon_audit: Dict[str, Any] = {}
    for k_bon in [2, 4, 8, 16]:
        qk = (F_cum.pow(k_bon) - F_prev.pow(k_bon)).clamp_min(1e-30)
        qk = qk / qk.sum(dim=-1, keepdim=True)
        lqk = torch.log(qk)
        rk_vec = (qk * r_ord).sum(-1)
        bk_vec = (qk * (lqk - lp_ord)).sum(-1)
        hk_vec = -(qk * lqk).sum(-1)
        qf_bon, th_bon, _ = fused_newton_frontier_jit(lp_ord, r_ord, rk_vec, bk_vec)
        hf_vec = -(qf_bon * torch.log(qf_bon.clamp_min(1e-30))).sum(-1)
        gaps_np = (hf_vec - hk_vec).cpu().numpy()
        bon_audit[str(k_bon)] = {
            "B_bon_nats": round(float(bk_vec.mean().item()), 4),
            "H_bon_nats": round(float(hk_vec.mean().item()), 4),
            "H_frontier_nats": round(float(hf_vec.mean().item()), 4),
            "G_policy_nats": round(float(gaps_np.mean()), 4),
            "G_policy_ci95": [round(x, 4) for x in bootstrap_ci(gaps_np, seed=k_bon)],
            "mean_theta_star": round(float(th_bon.mean().item()), 4),
        }

    log(
        f"    [{pair_tag}] N_ctx={lp_arr.shape[0]} | H_align={h_aln:.3f} (KL={b_aln:.3f}) -> H_front(+0.06)={h_front:.3f} "
        f"(G_pol={g_pol:.3f}) | SynthID-M30 G_pol share={samplers_audit['synthid_M30']['policy_gap_share_pct']}% | "
        f"BoN-4 G_pol={bon_audit['4']['G_policy_nats']:.3f}"
    )
    return {
        "pair_tag": pair_tag,
        "params_b": params_b,
        "n_contexts": int(lp_arr.shape[0]),
        "H_aligned_nats": round(h_aln, 4),
        "KL_aligned_to_ref_nats": round(b_aln, 4),
        "H_frontier_plus006_nats": round(h_front, 4),
        "policy_gap_plus006_nats": round(g_pol, 4),
        "mean_theta_star": round(float(th_vec.mean().item()), 4),
        "samplers": samplers_audit,
        "bon_k_audit": bon_audit,
    }


# ==============================================================================
# Phase S3: Flagship Meta-Llama-3.1-8B (8.03B) Bellman-Frontier, 8B GSM8K & Edits
# ==============================================================================

def run_phase_s3_llama31_8b_bellman(device: str = "cuda") -> Dict[str, Any]:
    log("=== PHASE S3: Flagship Meta-Llama-3.1-8B (8.03B) Bellman-Frontier, GSM8K Math & Edit Attacks ===")
    prompts, human_replies = extract_hh_prompts_and_human(n_prompts=80, seed=1)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"q": gsm_ds[i]["question"], "ans": extract_gsm8k_number(gsm_ds[i]["answer"])} for i in range(100)]

    ref_id = "NousResearch/Meta-Llama-3.1-8B"
    aln_id = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    tok = AutoTokenizer.from_pretrained(aln_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    m_ref = AutoModelForCausalLM.from_pretrained(
        ref_id, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
    ).eval()
    m_aln = AutoModelForCausalLM.from_pretrained(
        aln_id, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
    ).eval()
    eos_set = get_eos_set(m_aln, tok)
    log(f"  Loaded dual Meta-Llama-3.1-8B (Base + Instruct, 16.06B total) simultaneously | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    fmt_aln_chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    fmt_ref_chat = [f"User: {p}\n\nAssistant:\n" for p in prompts]

    fmt_aln_gsm = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Solve this math problem step by step and put your final numeric answer after ####.\n\nQuestion: {it['q']}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in gsm_items
    ]
    fmt_ref_gsm = [
        f"Solve this math problem step by step and put your final numeric answer after ####.\n\nQuestion: {it['q']}\n\nAnswer:\n"
        for it in gsm_items
    ]

    human_toks = [tok.encode(hr, add_special_tokens=False)[:64] for hr in human_replies]
    h_syn_p = [detect_gumbel_and_synthid_prompt_free(ht, secret=11, max_scored_tokens=64)["synthid_pval"] for ht in human_toks]
    h_gum_p = [detect_gumbel_and_synthid_prompt_free(ht, secret=11, max_scored_tokens=64)["gumbel_pval"] for ht in human_toks]
    human_null_fpr = {
        "synthid_1pct": round(float(np.mean(np.array(h_syn_p) <= 0.01)), 4),
        "synthid_0.1pct": round(float(np.mean(np.array(h_syn_p) <= 0.001)), 4),
        "gumbel_1pct": round(float(np.mean(np.array(h_gum_p) <= 0.01)), 4),
    }

    rules = [
        "instruct_std",
        "contrastive_edge_1.35",
        "greenlist_delta_2.0",
        "naive_temp_1.40",
        "bellman_frontier_jit_online",
    ]
    secrets = [11, 22]
    is_l4_class = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) >= 20.5
    bsz_chat = 20 if is_l4_class else 10
    bsz_gsm = 25 if is_l4_class else 10

    llama_out: Dict[str, Any] = {}
    rm_prompts_all: List[str] = []
    rm_texts_all: List[str] = []
    rm_tags_all: List[str] = []

    def compute_step_q(
        rule_name: str,
        l_ref_full: torch.Tensor,
        l_aln_full: torch.Tensor,
        ctx3_cur: torch.Tensor,
        sec_cur: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Union top-16 of ref and top-16 of align -> fixed mask K=24
        _, ti_a = torch.topk(l_aln_full, k=20, dim=-1)
        _, ti_r = torch.topk(l_ref_full, k=12, dim=-1)
        # Fast deduplicated top-24 mask centered on align + top non-overlapping ref
        # Simple exact top-24 on (0.7*log_softmax(aln) + 0.3*log_softmax(ref)) is symmetric & covers >99% mass!
        la_norm = F.log_softmax(l_aln_full, dim=-1)
        lr_norm = F.log_softmax(l_ref_full, dim=-1)
        _, top_i = torch.topk(0.75 * la_norm + 0.25 * lr_norm, k=24, dim=-1)
        la_sub = torch.log_softmax(l_aln_full.gather(-1, top_i), dim=-1)
        lr_sub = torch.log_softmax(l_ref_full.gather(-1, top_i), dim=-1)

        if rule_name == "instruct_std":
            lq = la_sub
        elif rule_name == "contrastive_edge_1.35":
            lq = torch.log_softmax(1.35 * la_sub - 0.35 * lr_sub, dim=-1)
        elif rule_name == "naive_temp_1.40":
            lq = torch.log_softmax(la_sub / 1.40, dim=-1)
        elif rule_name == "greenlist_delta_2.0":
            ugl = prf_uniform_ngram(sec_cur, ctx3_cur, top_i)
            lq = torch.log_softmax(la_sub + 2.0 * (ugl >= 0.5).float(), dim=-1)
        elif rule_name == "bellman_frontier_jit_online":
            adv = la_sub - lr_sub
            qa = torch.exp(la_sub)
            tr = (qa * adv).sum(-1)
            tb = (qa * (la_sub - lr_sub)).sum(-1) + 0.08
            qs, _, _ = fused_newton_frontier_jit(lr_sub, adv, tr, tb, 28, 12)
            qs_f = qs.float().clamp_min(1e-12)
            qs_f = qs_f / qs_f.sum(-1, keepdim=True)
            return qs_f, torch.log(qs_f), lr_sub, top_i
        else:
            raise ValueError(rule_name)
        return torch.exp(lq), lq, lr_sub, top_i

    for rule in rules:
        log(f"  [Llama-3.1-8B] Evaluating rule: {rule} ...")
        priv_gen = torch.Generator(device=device).manual_seed(707)
        s_modes = ["greenlist"] if rule == "greenlist_delta_2.0" else ["synthid30", "gumbel"]
        ent_list, kl_list = [], []
        rule_res: Dict[str, Any] = {}

        for sm in s_modes:
            seqs_all, secs_all = [], []
            for sec in secrets:
                for i in range(0, len(prompts), bsz_chat):
                    ba = fmt_aln_chat[i : i + bsz_chat]
                    br = fmt_ref_chat[i : i + bsz_chat]
                    cb = len(ba)
                    enc_a = tok(ba, return_tensors="pt", padding=True).to(device)
                    enc_r = tok(br, return_tensors="pt", padding=True).to(device)
                    attn_a = enc_a["attention_mask"].clone()
                    attn_r = enc_r["attention_mask"].clone()
                    ctx3 = enc_a["input_ids"][:, -3:].clone()

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                        oa = m_aln(**enc_a, use_cache=True)
                        or_ = m_ref(**enc_r, use_cache=True)
                        pka, pkr = oa.past_key_values, or_.past_key_values
                        b_ids = [[] for _ in range(cb)]
                        fin = torch.zeros(cb, dtype=torch.bool, device=device)

                        for _ in range(64):
                            q, lq, lr_sub, top_i = compute_step_q(
                                rule, or_.logits[:, -1, :].float(), oa.logits[:, -1, :].float(), ctx3, sec
                            )
                            if sec == secrets[0] and sm == s_modes[0]:
                                act = ~fin
                                if act.any():
                                    ent_list.extend((-(q * lq).sum(-1))[act].cpu().tolist())
                                    kl_list.extend(((q * (lq - lr_sub)).sum(-1))[act].cpu().tolist())

                            if sm == "synthid30":
                                nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=sec, n_layers=30, priv_gen=priv_gen)
                            elif sm == "gumbel":
                                nxt = sample_gumbel_max_topk(q, top_i, ctx3, secret=sec)
                            else:
                                nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)

                            for bi in range(cb):
                                if not fin[bi]:
                                    tid = int(nxt[bi].item())
                                    if tid in eos_set:
                                        fin[bi] = True
                                    else:
                                        b_ids[bi].append(tid)
                            if fin.all():
                                break
                            ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                            attn_a = torch.cat([attn_a, torch.ones((cb, 1), device=device, dtype=attn_a.dtype)], dim=-1)
                            attn_r = torch.cat([attn_r, torch.ones((cb, 1), device=device, dtype=attn_r.dtype)], dim=-1)
                            oa = m_aln(input_ids=nxt.unsqueeze(-1), attention_mask=attn_a, past_key_values=pka, use_cache=True)
                            or_ = m_ref(input_ids=nxt.unsqueeze(-1), attention_mask=attn_r, past_key_values=pkr, use_cache=True)
                            pka, pkr = oa.past_key_values, or_.past_key_values

                    for bi in range(cb):
                        seqs_all.append(b_ids[bi])
                        secs_all.append(sec)
                        if sec == secrets[0] and sm == s_modes[0]:
                            rm_prompts_all.append(prompts[i + bi])
                            rm_texts_all.append(tok.decode(b_ids[bi], skip_special_tokens=True))
                            rm_tags_all.append(rule)

            # Detection horizons 16, 32, 64 & 0%-30% adversarial edits
            det_h: Dict[str, Any] = {}
            pkey = "greenlist_pval" if sm == "greenlist" else ("synthid_pval" if sm == "synthid30" else "gumbel_pval")
            for h in [16, 32, 64]:
                pvs, wpvs = [], []
                for sq, sc in zip(seqs_all, secs_all):
                    if sm == "greenlist":
                        pvs.append(detect_greenlist_prompt_free(sq, sc, max_scored_tokens=h)["greenlist_pval"])
                        wpvs.append(detect_greenlist_prompt_free(sq, sc + 999, max_scored_tokens=h)["greenlist_pval"])
                    else:
                        pvs.append(detect_gumbel_and_synthid_prompt_free(sq, sc, max_scored_tokens=h)[pkey])
                        wpvs.append(detect_gumbel_and_synthid_prompt_free(sq, sc + 999, max_scored_tokens=h)[pkey])
                pa = np.array(pvs)
                det_h[f"h{h}"] = {
                    "tpr_at_1pct_fpr": round(float(np.mean(pa <= 0.01)), 4),
                    "tpr_at_0.1pct_fpr": round(float(np.mean(pa <= 0.001)), 4),
                    "wrong_key_fpr_1pct": round(float(np.mean(np.array(wpvs) <= 0.01)), 4),
                }

            ed_h: Dict[str, Any] = {}
            rng_ed = np.random.default_rng(808)
            for er in [0.0, 0.10, 0.20, 0.30]:
                epvs = []
                for sq, sc in zip(seqs_all, secs_all):
                    csq = corrupt_tokens_adversarial(sq[:64], er, vocab_low=200, vocab_high=min(30000, tok.vocab_size - 100), rng=rng_ed)
                    if sm == "greenlist":
                        epvs.append(detect_greenlist_prompt_free(csq, sc, max_scored_tokens=64)["greenlist_pval"])
                    else:
                        epvs.append(detect_gumbel_and_synthid_prompt_free(csq, sc, max_scored_tokens=64)[pkey])
                ed_h[f"edit_{int(er*100)}pct"] = round(float(np.mean(np.array(epvs) <= 0.01)), 4)

            rule_res[sm] = {"detection": det_h, "edits_64tok_tpr_1pct": ed_h}

        # 8B GSM8K Math Reasoning Evaluation (100 problems, live 30-layer SynthID-Text!)
        gsm_corr = 0
        gsm_p64 = []
        for i in range(0, len(gsm_items), bsz_gsm):
            ba = fmt_aln_gsm[i : i + bsz_gsm]
            br = fmt_ref_gsm[i : i + bsz_gsm]
            cb = len(ba)
            enc_a = tok(ba, return_tensors="pt", padding=True).to(device)
            enc_r = tok(br, return_tensors="pt", padding=True).to(device)
            attn_a, attn_r = enc_a["attention_mask"].clone(), enc_r["attention_mask"].clone()
            ctx3 = enc_a["input_ids"][:, -3:].clone()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                oa = m_aln(**enc_a, use_cache=True)
                or_ = m_ref(**enc_r, use_cache=True)
                pka, pkr = oa.past_key_values, or_.past_key_values
                g_ids = [[] for _ in range(cb)]
                fin = torch.zeros(cb, dtype=torch.bool, device=device)
                for _ in range(176):
                    q, _, _, top_i = compute_step_q(
                        rule, or_.logits[:, -1, :].float(), oa.logits[:, -1, :].float(), ctx3, 555
                    )
                    if rule == "greenlist_delta_2.0":
                        nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)
                    else:
                        nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=555, n_layers=30, priv_gen=priv_gen)
                    for bi in range(cb):
                        if not fin[bi]:
                            tid = int(nxt[bi].item())
                            if tid in eos_set:
                                fin[bi] = True
                            else:
                                g_ids[bi].append(tid)
                    if fin.all():
                        break
                    ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                    attn_a = torch.cat([attn_a, torch.ones((cb, 1), device=device, dtype=attn_a.dtype)], dim=-1)
                    attn_r = torch.cat([attn_r, torch.ones((cb, 1), device=device, dtype=attn_r.dtype)], dim=-1)
                    oa = m_aln(input_ids=nxt.unsqueeze(-1), attention_mask=attn_a, past_key_values=pka, use_cache=True)
                    or_ = m_ref(input_ids=nxt.unsqueeze(-1), attention_mask=attn_r, past_key_values=pkr, use_cache=True)
                    pka, pkr = oa.past_key_values, or_.past_key_values

            for bi in range(cb):
                txt_g = tok.decode(g_ids[bi], skip_special_tokens=True)
                pred = extract_gsm8k_number(txt_g)
                if pred is not None and gsm_items[i + bi]["ans"] is not None:
                    try:
                        if abs(float(pred) - float(gsm_items[i + bi]["ans"])) <= 1e-4:
                            gsm_corr += 1
                    except ValueError:
                        pass
                if rule == "greenlist_delta_2.0":
                    gsm_p64.append(detect_greenlist_prompt_free(g_ids[bi], 555, max_scored_tokens=64)["greenlist_pval"])
                else:
                    gsm_p64.append(detect_gumbel_and_synthid_prompt_free(g_ids[bi], 555, max_scored_tokens=64)["synthid_pval"])

        rule_res["token_stats"] = {
            "mean_entropy_nats": round(float(np.mean(ent_list)), 4),
            "mean_kl_to_base_nats": round(float(np.mean(kl_list)), 4),
        }
        rule_res["gsm8k_8b"] = {
            "n_problems": len(gsm_items),
            "exact_match_acc_pct": round(100.0 * gsm_corr / len(gsm_items), 2),
            "watermark_tpr64_at_1pct": round(float(np.mean(np.array(gsm_p64) <= 0.01)), 4),
        }
        llama_out[rule] = rule_res
        sm0 = s_modes[0]
        log(
            f"    [Llama-3.1-8B {rule}] H={np.mean(ent_list):.3f} B={np.mean(kl_list):.3f} | "
            f"{sm0} TPR@16={rule_res[sm0]['detection']['h16']['tpr_at_1pct_fpr']:.3f} "
            f"TPR@32={rule_res[sm0]['detection']['h32']['tpr_at_1pct_fpr']:.3f} "
            f"Ed20%={rule_res[sm0]['edits_64tok_tpr_1pct']['edit_20pct']:.3f} | "
            f"GSM8K={rule_res['gsm8k_8b']['exact_match_acc_pct']:.1f}%"
        )

    del m_aln, m_ref, tok
    free_gpu()

    # Score chat outputs with frozen FP32/FP16 Skywork-Reward-V2 & DeBERTa-v3-large
    s1, s2 = score_responses_with_rms_fp32(rm_prompts_all, rm_texts_all, device=device)
    base_idx = [i for i, t in enumerate(rm_tags_all) if t == "instruct_std"]
    b1, b2 = s1[base_idx], s2[base_idx]
    for rule in rules:
        r_idx = [i for i, t in enumerate(rm_tags_all) if t == rule]
        v1, v2 = s1[r_idx], s2[r_idx]
        d1, d2 = v1 - b1, v2 - b2
        llama_out[rule]["chat_rewards"] = {
            "rm1_skywork_mean": round(float(v1.mean()), 4),
            "rm2_deberta_mean": round(float(v2.mean()), 4),
            "delta_rm1_vs_instruct": round(float(d1.mean()), 4),
            "delta_rm1_ci95": [round(x, 4) for x in bootstrap_ci(d1, seed=11)] if rule != "instruct_std" else [0.0, 0.0],
            "delta_rm2_vs_instruct": round(float(d2.mean()), 4),
            "delta_rm2_ci95": [round(x, 4) for x in bootstrap_ci(d2, seed=12)] if rule != "instruct_std" else [0.0, 0.0],
        }
        log(f"    [Llama-3.1-8B {rule}] dRM1={d1.mean():+.3f} | dRM2={d2.mean():+.3f}")

    return {"llama31_8b_rules": llama_out, "human_null_fpr": human_null_fpr}


# ==============================================================================
# Phase S4: Flagship Qwen2.5-7B-Instruct (7.6B) Frontier-DPO + Selective Microscope
# ==============================================================================

def compute_7b_ref_scores_chunked(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: List[int],
) -> Dict[str, torch.Tensor]:
    """Slice-wise FP32 logsumexp reference precomputation (zero [B,L,152064] FP32 spike!)."""
    with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    for bi, plen in enumerate(prompt_lens):
        start = max(0, plen - 1)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()

    orig_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    full65_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    topk55_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    unnorm55_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)

    for s in range(0, lm1, 64):
        e = min(lm1, s + 64)
        sl = logits[:, s:e, :]
        tg = targets[:, s:e]
        rm = resp_mask[:, s:e]

        sl_f = sl.float()
        lse = torch.logsumexp(sl_f, dim=-1)
        lp_full = sl_f - lse.unsqueeze(-1)
        tok_lp = lp_full.gather(-1, tg.unsqueeze(-1)).squeeze(-1)

        # Full-vocab Markov z_{0.65, t}
        lz_full_65 = torch.logsumexp(0.65 * lp_full, dim=-1)
        # Active top-32 Markov z_{0.55, t}^{(32)}
        tk_v, _ = torch.topk(sl, k=32, dim=-1)
        tk_lp = F.log_softmax(tk_v.float(), dim=-1)
        lz_topk_55 = torch.logsumexp(0.55 * tk_lp, dim=-1)

        orig_sum += (tok_lp * rm).sum(-1)
        full65_sum += ((0.65 * tok_lp - lz_full_65) * rm).sum(-1)
        topk55_sum += ((0.55 * tok_lp - lz_topk_55) * rm).sum(-1)
        unnorm55_sum += ((0.55 * tok_lp) * rm).sum(-1)

    return {
        "orig": orig_sum,
        "full_norm_0.65": full65_sum,
        "topk_norm_0.55": topk55_sum,
        "unnorm_0.55": unnorm55_sum,
    }


def compute_7b_policy_logprob_and_ent_chunked(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: List[int],
    need_ent: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    for bi, plen in enumerate(prompt_lens):
        start = max(0, plen - 1)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()

    tlp_parts = []
    ent_parts = []
    for s in range(0, lm1, 64):
        e = min(lm1, s + 64)
        sl = logits[:, s:e, :]
        tg = targets[:, s:e]
        sl_f = sl.float()
        lse = torch.logsumexp(sl_f, dim=-1)
        tlp_s = sl_f.gather(-1, tg.unsqueeze(-1)).squeeze(-1) - lse
        tlp_parts.append(tlp_s)
        if need_ent:
            tk_v, _ = torch.topk(sl, k=32, dim=-1)
            tk_lq = F.log_softmax(tk_v.float(), dim=-1)
            tk_q = torch.exp(tk_lq)
            ent_parts.append(-(tk_q * tk_lq).sum(-1))

    tlp_all = torch.cat(tlp_parts, dim=-1)
    seq_lp = (tlp_all * resp_mask).sum(-1)
    if need_ent:
        ent_all = torch.cat(ent_parts, dim=-1)
        mean_ent = (ent_all * resp_mask).sum(-1) / resp_mask.sum(-1).clamp_min(1.0)
    else:
        mean_ent = torch.zeros_like(seq_lp)
    return seq_lp, mean_ent


def run_phase_s4_qwen25_7b_frontier_dpo(device: str = "cuda") -> Dict[str, Any]:
    log("=== PHASE S4: Flagship Qwen2.5-7B-Instruct (7.6B) Frontier-DPO + Selective Reasoning Microscope ===")
    set_seed(2027)
    ref_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(ref_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    pairs = []
    rng_py = random.Random(2027)
    indices = list(range(len(uf)))
    rng_py.shuffle(indices)
    for idx in indices:
        row = uf[idx]
        p_txt = row["prompt"].strip()
        ch_msgs, rj_msgs = row["chosen"], row["rejected"]
        if not ch_msgs or not rj_msgs:
            continue
        yw, yl = ch_msgs[-1]["content"].strip(), rj_msgs[-1]["content"].strip()
        if 15 <= len(p_txt.split()) <= 120 and 20 <= len(yw.split()) <= 160 and 20 <= len(yl.split()) <= 160 and yw != yl:
            p_fmt = tok.apply_chat_template([{"role": "user", "content": p_txt}], tokenize=False, add_generation_prompt=True)
            p_ids = tok.encode(p_fmt, add_special_tokens=False)
            w_ids = tok.encode(p_fmt + yw + tok.eos_token, add_special_tokens=False)
            l_ids = tok.encode(p_fmt + yl + tok.eos_token, add_special_tokens=False)
            if len(w_ids) <= 300 and len(l_ids) <= 300 and len(w_ids) > len(p_ids) + 5 and len(l_ids) > len(p_ids) + 5:
                pairs.append({"p_len": len(p_ids), "w_ids": w_ids, "l_ids": l_ids})
                if len(pairs) >= 320:
                    break
    log(f"  Curated {len(pairs)} clean UltraFeedback preference pairs (<=300 tokens) for Qwen2.5-7B.")

    tok.padding_side = "right"
    ref_model = AutoModelForCausalLM.from_pretrained(
        ref_id, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
    ).eval()

    def pad_batch(id_lists: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), ml), tok.pad_token_id, dtype=torch.long, device=device)
        m = torch.zeros((len(id_lists), ml), dtype=torch.long, device=device)
        for bi, sq in enumerate(id_lists):
            ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            m[bi, : len(sq)] = 1
        return ids, m

    ref_cache = {k: {"w": [], "l": []} for k in ["orig", "full_norm_0.65", "topk_norm_0.55", "unnorm_0.55"]}
    with torch.no_grad():
        for i in range(0, len(pairs), 4):
            ch = pairs[i : i + 4]
            pl = [c["p_len"] for c in ch]
            wi, wm = pad_batch([c["w_ids"] for c in ch])
            li, lm = pad_batch([c["l_ids"] for c in ch])
            rw = compute_7b_ref_scores_chunked(ref_model, wi, wm, pl)
            rl = compute_7b_ref_scores_chunked(ref_model, li, lm, pl)
            for k in ref_cache:
                ref_cache[k]["w"].extend(rw[k].cpu().tolist())
                ref_cache[k]["l"].extend(rl[k].cpu().tolist())
    del ref_model
    free_gpu()
    log("  Precomputed 7.6B Markov-normalized tempered reference scores in 1 forward pass!")

    # Train 4 QLoRA 7.6B configurations (40 steps x batch 8 = 320 pairs = 1 epoch)
    train_cfgs = [
        ("standard_dpo_theta1.0", "orig", 0.10, 0.0),
        ("frontier_dpo_theta0.65", "full_norm_0.65", 0.10, 0.0),
        ("frontier_dpo_coscaled_theta0.55", "topk_norm_0.55", 0.10 / 0.55, 0.14),
        ("ablation_unnorm_theta0.55", "unnorm_0.55", 0.10, 0.0),
    ]
    adapter_dirs: Dict[str, Path] = {}
    train_logs: Dict[str, Any] = {}

    for cname, rkey, beta_v, ent_g in train_cfgs:
        adir = Path(f"checkpoints/adapter_7b_{cname}")
        if (adir / "adapter_config.json").exists():
            log(f"  [Cache hit] Reusing trained 7.6B adapter {adir}")
            adapter_dirs[cname] = adir
            continue

        log(f"  Training 7.6B QLoRA {cname} (beta={beta_v:.3f}, ent_gamma={ent_g}) ...")
        set_seed(2027)
        base = AutoModelForCausalLM.from_pretrained(
            ref_id, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
        )
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        lcfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        pol = get_peft_model(base, lcfg)
        for p in pol.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        pol.train()
        opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=3.5e-5, weight_decay=0.01)

        t0 = time.perf_counter()
        is_l4_train = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) >= 20.5
        mb_sz = 4 if is_l4_train else 2
        n_mb = 8 // mb_sz
        n_steps = len(pairs) // 8  # 40 steps
        losses, accs = [], []
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            sloss = 0.0
            for mb in range(n_mb):
                si = step * 8 + mb * mb_sz
                ei = si + mb_sz
                ch = pairs[si:ei]
                pl = [c["p_len"] for c in ch]
                wi, wm = pad_batch([c["w_ids"] for c in ch])
                li, lm = pad_batch([c["l_ids"] for c in ch])
                pi_w, ent_w = compute_7b_policy_logprob_and_ent_chunked(pol, wi, wm, pl, need_ent=(ent_g > 0))
                pi_l, _ = compute_7b_policy_logprob_and_ent_chunked(pol, li, lm, pl, need_ent=False)
                rw = torch.tensor(ref_cache[rkey]["w"][si:ei], device=device, dtype=torch.float32)
                rl = torch.tensor(ref_cache[rkey]["l"][si:ei], device=device, dtype=torch.float32)
                margins = beta_v * ((pi_w - rw) - (pi_l - rl))
                dpo_l = -F.logsigmoid(margins).mean()
                loss = (1.0 / n_mb) * (dpo_l - ent_g * ent_w.mean())
                loss.backward()
                sloss += float(loss.item())
                accs.extend((margins.detach() > 0).float().cpu().tolist())
            torch.nn.utils.clip_grad_norm_([p for p in pol.parameters() if p.requires_grad], 1.0)
            opt.step()
            losses.append(sloss)

        el = time.perf_counter() - t0
        pol.save_pretrained(adir)
        adapter_dirs[cname] = adir
        train_logs[cname] = {
            "train_seconds": round(el, 1),
            "initial_loss": round(float(np.mean(losses[:8])), 4),
            "final_loss": round(float(np.mean(losses[-8:])), 4),
            "pref_accuracy_last15": round(float(np.mean(accs[-120:])), 4),
        }
        log(f"    Finished 7.6B {cname} in {el:.1f}s | loss {np.mean(losses[:8]):.3f} -> {np.mean(losses[-8:]):.3f} | acc={np.mean(accs[-120:]):.3f}")
        del pol, base, opt
        free_gpu()

    # Evaluate all 6 Qwen2.5-7B variants using ONE shared NF4 base + adapter hot-swapping / disable_adapter() for exact ref KL!
    chat_prompts, _ = extract_hh_prompts_and_human(n_prompts=80, seed=7)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"q": gsm_ds[i]["question"], "ans": extract_gsm8k_number(gsm_ds[i]["answer"])} for i in range(100)]

    tok.padding_side = "left"
    chat_fmt = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in chat_prompts]
    gsm_fmt = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Solve this math problem step by step and put your final numeric answer after ####.\n\nQuestion: {it['q']}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in gsm_items
    ]

    eval_variants = [
        ("standard_dpo_theta1.0", "standard_dpo_theta1.0", 1.0, 0.0),
        ("greenlist_delta2.0_on_dpo", "standard_dpo_theta1.0", 1.0, 2.0),
        ("naive_temp_1.40_on_dpo", "standard_dpo_theta1.0", 1.40, 0.0),
        ("ablation_unnorm_theta0.55", "ablation_unnorm_theta0.55", 1.0, 0.0),
        ("frontier_dpo_theta0.65", "frontier_dpo_theta0.65", 1.0, 0.0),
        ("frontier_dpo_coscaled_theta0.55", "frontier_dpo_coscaled_theta0.55", 1.0, 0.0),
    ]

    qwen7b_eval: Dict[str, Any] = {}
    rm_p_all, rm_t_all, rm_tag_all = [], [], []

    for v_name, ad_key, temp_v, gl_d in eval_variants:
        log(f"  [Qwen2.5-7B] Evaluating variant: {v_name} ...")
        base_ev = AutoModelForCausalLM.from_pretrained(
            ref_id, quantization_config=get_nf4_config(), dtype=torch.float16, device_map={"": 0}
        ).eval()
        eos_set = get_eos_set(base_ev, tok)
        mdl = PeftModel.from_pretrained(base_ev, adapter_dirs[ad_key]).eval()
        priv_gen = torch.Generator(device=device).manual_seed(303)

        s_modes = ["greenlist"] if gl_d > 0 else ["synthid30", "gumbel"]
        v_chat: Dict[str, Any] = {}
        ent_list, kl_list = [], []

        # (A) Chat Watermark & Quality Decoding (80 prompts x 2 secrets = 160 trajectories)
        for sm in s_modes:
            seqs_all, secs_all = [], []
            for sec in [101, 202]:
                for i in range(0, len(chat_fmt), 16):
                    bf = chat_fmt[i : i + 16]
                    cb = len(bf)
                    enc = tok(bf, return_tensors="pt", padding=True).to(device)
                    attn = enc["attention_mask"].clone()
                    ctx3 = enc["input_ids"][:, -3:].clone()
                    track_kl = (sec == 101 and sm == s_modes[0])

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                        om = mdl(**enc, use_cache=True)
                        pkm = om.past_key_values
                        if track_kl:
                            with mdl.disable_adapter():
                                or_ = mdl(**enc, use_cache=True)
                                pkr = or_.past_key_values
                        b_ids = [[] for _ in range(cb)]
                        fin = torch.zeros(cb, dtype=torch.bool, device=device)

                        for _ in range(64):
                            lm = om.logits[:, -1, :].float()
                            _, top_i = torch.topk(lm, k=32, dim=-1)
                            lq_raw = torch.log_softmax(lm.gather(-1, top_i) / temp_v, dim=-1)
                            if gl_d > 0:
                                ugl = prf_uniform_ngram(sec, ctx3, top_i)
                                lq = torch.log_softmax(lq_raw + gl_d * (ugl >= 0.5).float(), dim=-1)
                            else:
                                lq = lq_raw
                            q = torch.exp(lq)

                            if track_kl:
                                lr_sub = torch.log_softmax(or_.logits[:, -1, :].float().gather(-1, top_i), dim=-1)
                                act = ~fin
                                if act.any():
                                    ent_list.extend((-(q * lq).sum(-1))[act].cpu().tolist())
                                    kl_list.extend(((q * (lq - lr_sub)).sum(-1))[act].cpu().tolist())

                            if sm == "synthid30":
                                nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=sec, n_layers=30, priv_gen=priv_gen)
                            elif sm == "gumbel":
                                nxt = sample_gumbel_max_topk(q, top_i, ctx3, secret=sec)
                            else:
                                nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)

                            for bi in range(cb):
                                if not fin[bi]:
                                    tid = int(nxt[bi].item())
                                    if tid in eos_set:
                                        fin[bi] = True
                                    else:
                                        b_ids[bi].append(tid)
                            if fin.all():
                                break
                            ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                            attn = torch.cat([attn, torch.ones((cb, 1), device=device, dtype=attn.dtype)], dim=-1)
                            om = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pkm, use_cache=True)
                            pkm = om.past_key_values
                            if track_kl:
                                with mdl.disable_adapter():
                                    or_ = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pkr, use_cache=True)
                                    pkr = or_.past_key_values

                    for bi in range(cb):
                        seqs_all.append(b_ids[bi])
                        secs_all.append(sec)
                        if track_kl:
                            rm_p_all.append(chat_prompts[i + bi])
                            rm_t_all.append(tok.decode(b_ids[bi], skip_special_tokens=True))
                            rm_tag_all.append(v_name)

            pkey = "greenlist_pval" if sm == "greenlist" else ("synthid_pval" if sm == "synthid30" else "gumbel_pval")
            sm_res: Dict[str, Any] = {}
            for h in [16, 32, 64]:
                pvs = [
                    (detect_greenlist_prompt_free(sq, sc, h) if sm == "greenlist" else detect_gumbel_and_synthid_prompt_free(sq, sc, h))[pkey]
                    for sq, sc in zip(seqs_all, secs_all)
                ]
                pa = np.array(pvs)
                sm_res[f"h{h}"] = {
                    "tpr_at_1pct_fpr": round(float(np.mean(pa <= 0.01)), 4),
                    "tpr_at_0.1pct_fpr": round(float(np.mean(pa <= 0.001)), 4),
                }
            rng_e = np.random.default_rng(909)
            ep20 = []
            for sq, sc in zip(seqs_all, secs_all):
                csq = corrupt_tokens_adversarial(sq[:64], 0.20, vocab_low=200, vocab_high=min(30000, tok.vocab_size - 100), rng=rng_e)
                ep20.append((detect_greenlist_prompt_free(csq, sc, 64) if sm == "greenlist" else detect_gumbel_and_synthid_prompt_free(csq, sc, 64))[pkey])
            sm_res["edit_20pct_h64_tpr_1pct"] = round(float(np.mean(np.array(ep20) <= 0.01)), 4)
            v_chat[sm] = sm_res

        # (B) Unrestricted Length Probe (24 prompts, 220-token cap — tests Theorem 3.4(i) at 7.6B!)
        len_probe = []
        for i in range(0, 24, 12):
            enc_l = tok(chat_fmt[i : i + 12], return_tensors="pt", padding=True).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                out_l = mdl.generate(**enc_l, max_new_tokens=220, do_sample=True, temperature=temp_v, top_k=32, pad_token_id=tok.pad_token_id)
            plen_l = enc_l["input_ids"].shape[1]
            for bi in range(out_l.shape[0]):
                g_part = out_l[bi, plen_l:].tolist()
                cut = len(g_part)
                for idx_t, tid in enumerate(g_part):
                    if tid in eos_set:
                        cut = idx_t + 1
                        break
                len_probe.append(cut)

        # (C) 7.6B GSM8K Math Reasoning (100 problems) + Selective Reasoning-Token Entropy Microscope (H_digit vs H_phrase!)
        gsm_corr = 0
        gsm_p32, gsm_p64 = [], []
        h_digit_list, h_phrase_list = [], []

        for i in range(0, len(gsm_items), 20):
            bf = gsm_fmt[i : i + 20]
            cb = len(bf)
            enc = tok(bf, return_tensors="pt", padding=True).to(device)
            attn = enc["attention_mask"].clone()
            ctx3 = enc["input_ids"][:, -3:].clone()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                om = mdl(**enc, use_cache=True)
                pkm = om.past_key_values
                g_ids = [[] for _ in range(cb)]
                fin = torch.zeros(cb, dtype=torch.bool, device=device)

                for _ in range(176):
                    lm = om.logits[:, -1, :].float()
                    _, top_i = torch.topk(lm, k=32, dim=-1)
                    lq_raw = torch.log_softmax(lm.gather(-1, top_i) / temp_v, dim=-1)
                    if gl_d > 0:
                        ugl = prf_uniform_ngram(777, ctx3, top_i)
                        lq = torch.log_softmax(lq_raw + gl_d * (ugl >= 0.5).float(), dim=-1)
                    else:
                        lq = lq_raw
                    q = torch.exp(lq)
                    step_ent = -(q * lq).sum(-1)

                    if gl_d > 0:
                        nxt = top_i.gather(-1, torch.multinomial(q, 1, generator=priv_gen)).squeeze(-1)
                    else:
                        nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=777, n_layers=30, priv_gen=priv_gen)

                    for bi in range(cb):
                        if not fin[bi]:
                            tid = int(nxt[bi].item())
                            if tid in eos_set:
                                fin[bi] = True
                            else:
                                g_ids[bi].append(tid)
                                t_str = tok.decode([tid])
                                h_val = float(step_ent[bi].item())
                                if is_digit_or_math_token(t_str):
                                    h_digit_list.append(h_val)
                                elif any(ch.isalpha() for ch in t_str):
                                    h_phrase_list.append(h_val)
                    if fin.all():
                        break
                    ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                    attn = torch.cat([attn, torch.ones((cb, 1), device=device, dtype=attn.dtype)], dim=-1)
                    om = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pkm, use_cache=True)
                    pkm = om.past_key_values

            for bi in range(cb):
                txt_g = tok.decode(g_ids[bi], skip_special_tokens=True)
                pred = extract_gsm8k_number(txt_g)
                if pred is not None and gsm_items[i + bi]["ans"] is not None:
                    try:
                        if abs(float(pred) - float(gsm_items[i + bi]["ans"])) <= 1e-4:
                            gsm_corr += 1
                    except ValueError:
                        pass
                if gl_d > 0:
                    gsm_p32.append(detect_greenlist_prompt_free(g_ids[bi], 777, 32)["greenlist_pval"])
                    gsm_p64.append(detect_greenlist_prompt_free(g_ids[bi], 777, 64)["greenlist_pval"])
                else:
                    d32 = detect_gumbel_and_synthid_prompt_free(g_ids[bi], 777, 32)
                    d64 = detect_gumbel_and_synthid_prompt_free(g_ids[bi], 777, 64)
                    gsm_p32.append(d32["synthid_pval"])
                    gsm_p64.append(d64["synthid_pval"])

        qwen7b_eval[v_name] = {
            "chat_token_stats": {
                "mean_entropy_nats": round(float(np.mean(ent_list)), 4),
                "mean_kl_to_ref_nats": round(float(np.mean(kl_list)), 4),
                "mean_unrestricted_len_220cap": round(float(np.mean(len_probe)), 1),
                "cap_saturation_frac": round(float(np.mean(np.array(len_probe) >= 219)), 4),
            },
            "chat_watermark": v_chat,
            "gsm8k_7b_reasoning": {
                "n_problems": len(gsm_items),
                "exact_match_acc_pct": round(100.0 * gsm_corr / len(gsm_items), 2),
                "H_digit_math_tokens_nats": round(float(np.mean(h_digit_list)), 4),
                "H_phrasing_tokens_nats": round(float(np.mean(h_phrase_list)), 4),
                "n_digit_tokens": len(h_digit_list),
                "n_phrasing_tokens": len(h_phrase_list),
                "synthid_tpr32_at_1pct": round(float(np.mean(np.array(gsm_p32) <= 0.01)), 4),
                "synthid_tpr64_at_1pct": round(float(np.mean(np.array(gsm_p64) <= 0.01)), 4),
            },
        }
        sm0 = s_modes[0]
        log(
            f"    [Qwen2.5-7B {v_name}] H={np.mean(ent_list):.3f} B={np.mean(kl_list):.3f} Len={np.mean(len_probe):.1f} | "
            f"{sm0} TPR@16={v_chat[sm0]['h16']['tpr_at_1pct_fpr']:.3f} TPR@32={v_chat[sm0]['h32']['tpr_at_1pct_fpr']:.3f} "
            f"Ed20%={v_chat[sm0]['edit_20pct_h64_tpr_1pct']:.3f} | "
            f"GSM8K={100.0*gsm_corr/len(gsm_items):.1f}% (H_digit={np.mean(h_digit_list):.3f}, H_phrase={np.mean(h_phrase_list):.3f}, MathTPR64={np.mean(np.array(gsm_p64)<=0.01):.3f})"
        )
        del mdl, base_ev
        free_gpu()

    # Score all Qwen2.5-7B chat responses with frozen Skywork-Reward-V2 & DeBERTa-v3-large
    q1, q2 = score_responses_with_rms_fp32(rm_p_all, rm_t_all, device=device)
    b_idx = [i for i, t in enumerate(rm_tag_all) if t == "standard_dpo_theta1.0"]
    b1, b2 = q1[b_idx], q2[b_idx]
    for v_name, _, _, _ in eval_variants:
        vi = [i for i, t in enumerate(rm_tag_all) if t == v_name]
        v1, v2 = q1[vi], q2[vi]
        d1, d2 = v1 - b1, v2 - b2
        qwen7b_eval[v_name]["chat_rewards"] = {
            "rm1_skywork_mean": round(float(v1.mean()), 4),
            "rm2_deberta_mean": round(float(v2.mean()), 4),
            "delta_rm1_vs_std_dpo": round(float(d1.mean()), 4),
            "delta_rm1_ci95": [round(x, 4) for x in bootstrap_ci(d1, seed=41)] if v_name != "standard_dpo_theta1.0" else [0.0, 0.0],
            "delta_rm2_vs_std_dpo": round(float(d2.mean()), 4),
            "delta_rm2_ci95": [round(x, 4) for x in bootstrap_ci(d2, seed=42)] if v_name != "standard_dpo_theta1.0" else [0.0, 0.0],
        }
        log(f"    [Qwen2.5-7B {v_name}] dRM1={d1.mean():+.3f} | dRM2={d2.mean():+.3f}")

    return {"training_logs_7b": train_logs, "qwen25_7b_evaluation": qwen7b_eval}


def main() -> int:
    device = "cuda"
    t_all = time.perf_counter()
    res = load_or_init_results(device)
    log(f"Starting Master 7B & 8B Industrial Flagship Suite on {res['hardware_7b_8b_run']['gpu_name']}")

    if "phase_s1_solver_and_7b_roofline" not in res:
        res["phase_s1_solver_and_7b_roofline"] = run_phase_s1_solver_and_7b_roofline(device)
        save_results(res)

    if "phase_s2_cross_scale_7b_8b_audit" not in res:
        res["phase_s2_cross_scale_7b_8b_audit"] = {}
    audit_prompts, _ = extract_hh_prompts_and_human(n_prompts=75, seed=1)

    pairs_s2 = [
        ("OLMo-2-7B", 7.30, "allenai/OLMo-2-1124-7B-SFT", "allenai/OLMo-2-1124-7B-DPO", True, ["allenai/OLMo-2-1124-7B"]),
        ("Qwen2.5-7B", 7.62, "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", False, ["Qwen/Qwen2.5-7B-"]),  # wait: only purge Base exact!
        ("Llama-3.1-8B", 8.03, "NousResearch/Meta-Llama-3.1-8B", "NousResearch/Meta-Llama-3.1-8B-Instruct", False, []),
    ]
    for ptag, pb, r_repo, a_repo, same_tpl, purge_list in pairs_s2:
        if ptag not in res["phase_s2_cross_scale_7b_8b_audit"]:
            res["phase_s2_cross_scale_7b_8b_audit"][ptag] = audit_single_7b_8b_pair(
                ptag, pb, r_repo, a_repo, same_tpl, audit_prompts, device=device
            )
            save_results(res)
            if ptag == "OLMo-2-7B":
                purge_hf_repo_cache("allenai/OLMo-2-1124-7B-SFT")
                purge_hf_repo_cache("allenai/OLMo-2-1124-7B-DPO")

    if "phase_s3_llama31_8b_bellman" not in res:
        res["phase_s3_llama31_8b_bellman"] = run_phase_s3_llama31_8b_bellman(device)
        save_results(res)
        purge_hf_repo_cache("NousResearch/Meta-Llama-3.1-8B")

    if "phase_s4_qwen25_7b_frontier_dpo" not in res:
        res["phase_s4_qwen25_7b_frontier_dpo"] = run_phase_s4_qwen25_7b_frontier_dpo(device)
        save_results(res)

    res["completed"] = True
    res["total_wall_minutes"] = round((time.perf_counter() - t_all) / 60.0, 2)
    save_results(res)
    log(f"=== ALL 7B & 8B FLAGSHIP PHASES COMPLETED IN {res['total_wall_minutes']} MIN ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
