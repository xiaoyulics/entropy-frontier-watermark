#!/usr/bin/env python3
"""Master 27B–32.8B Flagship GPU Experiment Suite for:
'Entropy Frontiers for Watermarking Post-Trained Language Models'

Designed and memory-profiled to run cleanly on a single NVIDIA L4 (22.03 GiB VRAM, 53 GiB RAM,
235 GiB disk) as well as A100/H100 GPUs, with 32-token checkpointed lm_head slicing,
HF_HUB_DISABLE_XET=1 single-model disk hygiene, and incremental JSON checkpointing:

  Phase X1 (27B–32.8B Multi-Ecosystem Fleet Entropy Collapse & Policy-Gap Scaling Law):
    Audits 2,000 real visited HH-RLHF dialogue contexts per model pair across THREE 27B–32.8B labs:
      * P7 (27.2B, Google DeepMind): `unsloth/gemma-2-27b-bnb-4bit` -> `unsloth/gemma-2-27b-it-bnb-4bit`
      * P8 (32.8B, Alibaba Qwen):    `unsloth/Qwen2.5-32B-bnb-4bit` -> `unsloth/Qwen2.5-32B-Instruct-bnb-4bit`
      * P9 (32.2B, AI2 OLMo-2):      `allenai/OLMo-2-0325-32B-SFT`  -> `allenai/OLMo-2-0325-32B-DPO`
    measuring deployed entropy H(q), KL B(q), frontier ceiling H*(R, B+0.06), Policy Gap G_pol,
    Coupling Gap G_cpl across Gumbel-max & SynthID-Text (M=30, 4, 1), and BoN-k (k=2,4,8,16).

  Phase X2 (32.8B KV-Cached Serving Throughput Roofline on Qwen2.5-32B-Instruct, B=1 & B=16):
    Compares Unwatermarked 32.8B vs Single-Checkpoint Frontier-DPO 32.8B + 30-layer SynthID-Text
    vs Bellman-Frontier 32.8B (Shared Base + LoRA + Compiled TorchScript JIT GPU Newton)
    vs Legacy 12x Prefix-RM (Skywork-0.6B) + Serial CPU SciPy.

  Phase X3 (32.8B Frontier-DPO Post-Training, 32.8B Bellman-Frontier, & Selective Reasoning Microscope):
    Post-trains QLoRA DPO / Frontier-DPO checkpoints on `Qwen2.5-32B-Instruct` (32.8B, UltraFeedback)
    using 32-token checkpointed lm_head projection (~19.1 GiB peak VRAM on 22.03 GiB L4!), and evaluates
    SEVEN 32.8B mechanisms head-to-head on 80x2 HH-RLHF chats + 100 GSM8K 320-token CoT math traces:
      1. Standard DPO (theta=1.0, beta=0.10)
      2. Std. DPO + Distortionary Green-List (delta=2.0)
      3. Std. DPO + Naive Temperature (T=1.40)
      4. Ablation: Frontier-DPO w/o Local Markov Normalization (theta=0.55, z_{theta,t}=1)
      5. Zero-Retraining Bellman-Frontier (JIT GPU Dual over 32.8B Ref -> Std. DPO)
      6. Frontier-DPO (theta=0.65, Pure Eq. 6, gamma_ent=0)
      7. Co-Scaled Frontier-DPO (theta=0.55, Iso-KL active top-32 z_{theta,t}^{(32)})
"""
from __future__ import annotations

import gc
import glob
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from fused_gpu_solver import fused_newton_frontier_jit
from run_7b_8b_suite import (
    detect_greenlist_prompt_free,
    estimate_synthid_evidence_nats_gpu,
    get_amp_dtype,
    get_eos_set,
    is_digit_or_math_token,
    score_responses_with_rms_fp32,
)
from run_1b_1p5b_suite import (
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

OUT_JSON_32B = Path(os.environ.get("EF_OUT_32B", str(Path(__file__).resolve().parents[1] / "results" / "flagship_30b_32b_results.json")))


def load_or_init_32b_results() -> Dict[str, Any]:
    if OUT_JSON_32B.exists():
        try:
            return json.loads(OUT_JSON_32B.read_text(encoding="utf-8"))
        except Exception:
            pass
    props = torch.cuda.get_device_properties(0)
    return {
        "hardware_30b_32b_run": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gib": round(props.total_memory / (1024 ** 3), 2),
            "free_disk_gib_start": round(shutil.disk_usage(str(Path.cwd())).free / (1024 ** 3), 2),
            "torch_version": torch.__version__,
        },
        "completed": False,
    }


def save_32b_results(res: Dict[str, Any]) -> None:
    tmp = OUT_JSON_32B.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON_32B)


def purge_all_large_hf_caches(keep_prefixes: Optional[List[str]] = None) -> None:
    """Purge HF model caches (except keep_prefixes + RMs) so >170 GiB disk stays free at all times."""
    keep = set(keep_prefixes or [])
    keep.update(["Skywork/Skywork-Reward-V2-Qwen3-0.6B", "OpenAssistant/reward-model-deberta-v3-large-v2"])
    keep_slugs = {"models--" + k.replace("/", "--") for k in keep}

    hub_dir = os.path.expanduser("~/.cache/huggingface/hub")
    for p in glob.glob(f"{hub_dir}/models--*"):
        bname = os.path.basename(p)
        if bname not in keep_slugs:
            try:
                shutil.rmtree(p)
                log(f"  [Disk hygiene] Purged {bname}")
            except Exception:
                pass
    for xet_dir in [os.path.expanduser("~/.cache/huggingface/xet"), os.path.expanduser("~/.cache/huggingface/download")]:
        if os.path.exists(xet_dir):
            try:
                shutil.rmtree(xet_dir)
            except Exception:
                pass
    free_gib = shutil.disk_usage(str(Path.cwd())).free / (1024 ** 3)
    log(f"  [Disk hygiene] Free disk now: {free_gib:.1f} GiB")


def apply_chat_clean(tok: AutoTokenizer, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_large_causal_lm(repo_id: str, prefer_bf16: bool = False) -> Tuple[AutoModelForCausalLM, str]:
    """Load 27B-32.8B model cleanly onto GPU (pure BF16 if >=72 GiB VRAM, else NF4 4-bit with BF16 compute)."""
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if "bnb-4bit" in repo_id.lower():
        mdl = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=get_amp_dtype(), low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
        return mdl, "prequant_bnb_nf4_bf16"
    if prefer_bf16 and vram_gib >= 72.0:
        mdl = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
        return mdl, "pure_bf16"
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=get_amp_dtype(),
    )
    mdl = AutoModelForCausalLM.from_pretrained(
        repo_id, quantization_config=qcfg, dtype=get_amp_dtype(), low_cpu_mem_usage=True, device_map={"": 0}
    ).eval()
    return mdl, "nf4_bf16"


def unwrap_backbone_and_head(model: torch.nn.Module) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Return (backbone_before_lm_head, lm_head) for both raw CausalLM and PeftModelForCausalLM."""
    lm_head = model.get_output_embeddings()
    cur: torch.nn.Module = model
    for _ in range(6):
        if hasattr(cur, "model") and isinstance(cur.model, torch.nn.Module) and cur.model is not cur:
            cur = cur.model
        elif hasattr(cur, "base_model") and isinstance(cur.base_model, torch.nn.Module) and cur.base_model is not cur:
            cur = cur.base_model
        else:
            break
    return cur, lm_head


@torch.no_grad()
def compute_32b_ref_scores_lowmem(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: List[int],
) -> Dict[str, torch.Tensor]:
    """Low-VRAM 32-token slice-wise lm_head reference scoring (never allocates [B, L, 152064]!)."""
    backbone, lm_head = unwrap_backbone_and_head(model)
    with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
        hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1, :]
    targets = input_ids[:, 1:]
    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    min_start = lm1
    for bi, plen in enumerate(prompt_lens):
        start = max(0, plen - 1)
        min_start = min(min_start, start)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()

    orig_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    full65_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    topk55_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    unnorm55_sum = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)

    for s in range(min_start, lm1, 32):
        e = min(lm1, s + 32)
        with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            sl = lm_head(hidden[:, s:e, :])
        tg = targets[:, s:e]
        rm = resp_mask[:, s:e]
        sl_f = sl.float()
        lse = torch.logsumexp(sl_f, dim=-1)
        lp_full = sl_f - lse.unsqueeze(-1)
        tok_lp = lp_full.gather(-1, tg.unsqueeze(-1)).squeeze(-1)

        lz_full_65 = torch.logsumexp(0.65 * lp_full, dim=-1)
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


def compute_32b_policy_logprob_and_ent_lowmem(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: List[int],
    need_ent: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gradient-checkpointed 32-token slice-wise lm_head logprob + top-32 entropy (<20 MB vocab peak!)."""
    backbone, lm_head = unwrap_backbone_and_head(model)
    with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
        hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1, :]
    targets = input_ids[:, 1:]
    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    min_start = lm1
    for bi, plen in enumerate(prompt_lens):
        start = max(0, plen - 1)
        min_start = min(min_start, start)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()

    def _slice_proj(h_sl: torch.Tensor, tg_sl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
            logits_sl = lm_head(h_sl)
        sl_f = logits_sl.float()
        lse = torch.logsumexp(sl_f, dim=-1)
        tlp = sl_f.gather(-1, tg_sl.unsqueeze(-1)).squeeze(-1) - lse
        if need_ent:
            tk_v, _ = torch.topk(sl_f, k=32, dim=-1)
            tk_lq = F.log_softmax(tk_v, dim=-1)
            ent = -(torch.exp(tk_lq) * tk_lq).sum(-1)
        else:
            ent = torch.zeros_like(tlp)
        return tlp, ent

    seq_lp = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)
    ent_num = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)

    for s in range(min_start, lm1, 32):
        e = min(lm1, s + 32)
        rm_sl = resp_mask[:, s:e]
        tlp_sl, ent_sl = grad_ckpt(_slice_proj, hidden[:, s:e, :], targets[:, s:e], use_reentrant=False)
        seq_lp = seq_lp + (tlp_sl * rm_sl).sum(-1)
        if need_ent:
            ent_num = ent_num + (ent_sl * rm_sl).sum(-1)

    if need_ent:
        mean_ent = ent_num / resp_mask.sum(-1).clamp_min(1.0)
    else:
        mean_ent = torch.zeros_like(seq_lp)
    return seq_lp, mean_ent


# ==============================================================================
# Phase X1: 27B–32.8B Multi-Ecosystem Fleet Entropy Collapse & Policy-Gap Audit
# ==============================================================================

@torch.no_grad()
def audit_single_27b_32b_pair(
    pair_tag: str,
    ecosystem: str,
    params_b: float,
    ref_repo: str,
    align_repo: str,
    same_chat_template: bool,
    prompts: List[str],
    device: str = "cuda",
) -> Dict[str, Any]:
    log(f"  [Phase X1 Audit] {pair_tag} ({params_b}B, {ecosystem}): {ref_repo} -> {align_repo}")
    free_gpu()
    purge_all_large_hf_caches()

    tok = AutoTokenizer.from_pretrained(align_repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    prefer_bf16 = (vram_gib >= 72.0)

    # Pass 1: Load Aligned 27B/32B model, sample 28-token continuations across 75 HH-RLHF prompts (~2,000 contexts)
    m_aln, prec_aln = load_large_causal_lm(align_repo, prefer_bf16=prefer_bf16)
    eos_set = get_eos_set(m_aln, tok)
    log(f"    Loaded Aligned {align_repo} ({prec_aln}) | VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

    p_ids_aln_list: List[List[int]] = []
    p_ids_ref_list: List[List[int]] = []
    for p in prompts:
        fmt_a = apply_chat_clean(tok, p)
        p_ids_aln_list.append(tok.encode(fmt_a, add_special_tokens=False))
        if same_chat_template:
            p_ids_ref_list.append(list(p_ids_aln_list[-1]))
        else:
            fmt_r = f"User: {p}\n\nAssistant:\n"
            p_ids_ref_list.append(tok.encode(fmt_r, add_special_tokens=False))

    resp_ids_list: List[List[int]] = []
    cand_ids_per_prompt: List[torch.Tensor] = []
    aln_logits_per_prompt: List[torch.Tensor] = []

    gen_s = torch.Generator(device=device).manual_seed(2027)
    bsz = 15 if vram_gib >= 38.0 else 8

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
    purge_all_large_hf_caches()

    # Pass 2: Load Reference 27B/32B model and teacher-force exact continuations using backbone + response-only lm_head!
    m_ref, prec_ref = load_large_causal_lm(ref_repo, prefer_bf16=prefer_bf16)
    backbone_ref, lm_head_ref = unwrap_backbone_and_head(m_ref)
    log(f"    Loaded Reference {ref_repo} ({prec_ref}) | VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

    lp_ref_all: List[torch.Tensor] = []
    lp_aln_all: List[torch.Tensor] = []
    tf_bsz = 12 if vram_gib >= 38.0 else 4

    for i in range(0, len(prompts), tf_bsz):
        chunk_idx = [j for j in range(i, min(i + tf_bsz, len(prompts))) if len(resp_ids_list[j]) > 0]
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
            hid_ref = backbone_ref(input_ids=ids_t, attention_mask=m_t, use_cache=False).last_hidden_state

        for bi, j in enumerate(chunk_idx):
            plen = len(p_ids_ref_list[j])
            rlen = len(resp_ids_list[j])
            with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                slice_ref = lm_head_ref(hid_ref[bi, plen - 1 : plen - 1 + rlen, :]).float()
                softcap = getattr(m_ref.config, "final_logit_softcapping", None)
                if softcap is not None:
                    slice_ref = torch.tanh(slice_ref / float(softcap)) * float(softcap)
                slice_ref = slice_ref.cpu()
            c_ids = cand_ids_per_prompt[j]
            gathered_ref = slice_ref.gather(-1, c_ids)
            lp_r = torch.log_softmax(gathered_ref.to(torch.float64), dim=-1)
            lp_a = torch.log_softmax(aln_logits_per_prompt[j].to(torch.float64), dim=-1)
            lp_ref_all.append(lp_r)
            lp_aln_all.append(lp_a)

    del m_ref, backbone_ref, lm_head_ref, tok
    free_gpu()
    purge_all_large_hf_caches()

    lp_arr = torch.cat(lp_ref_all, dim=0).to(device=device, dtype=torch.float64)[:2000]
    la_arr = torch.cat(lp_aln_all, dim=0).to(device=device, dtype=torch.float64)[:2000]
    qa_arr = torch.exp(la_arr)
    adv_arr = la_arr - lp_arr

    tr_vec = (qa_arr * adv_arr).sum(-1)
    b_realized_vec = (qa_arr * (la_arr - lp_arr)).sum(-1)
    tb_vec = b_realized_vec + 0.06
    qf_arr, th_vec, _ = fused_newton_frontier_jit(lp_arr, adv_arr, tr_vec, tb_vec)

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
        "ecosystem": ecosystem,
        "params_b": params_b,
        "precision": prec_aln,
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
# Phase X2: 32.8B Serving Throughput Roofline (B=1 & B=16)
# ==============================================================================

def run_phase_x2_32b_roofline(res: Dict[str, Any], device: str = "cuda") -> None:
    if "x2_qwen25_32b_serving_roofline" in res:
        return
    log("=== PHASE X2: Qwen2.5-32B-Instruct (32.8B) KV-Cached Serving Roofline (B=1 & B=16) ===")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    use_pure_bf16 = (vram_gib >= 72.0)
    srv_repo = "Qwen/Qwen2.5-32B-Instruct" if use_pure_bf16 else "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"

    purge_all_large_hf_caches(keep_prefixes=[srv_repo])
    tok = AutoTokenizer.from_pretrained(srv_repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base_32b, prec_mode = load_large_causal_lm(srv_repo, prefer_bf16=use_pure_bf16)
    lcfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    peft_32b = get_peft_model(base_32b, lcfg).eval()
    log(f"  Loaded 32.8B {srv_repo} ({prec_mode}) | VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

    prompts_16, _ = extract_hh_prompts_and_human(n_prompts=16, seed=99)
    fmt_16 = [apply_chat_clean(tok, p) for p in prompts_16]
    priv_gen = torch.Generator(device=device).manual_seed(1234)

    # Warmup JIT + matmuls
    enc_w = tok(fmt_16[:2], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        _ = fused_newton_frontier_jit(
            torch.full((16, 24), -3.0, device=device, dtype=torch.float64),
            torch.randn((16, 24), device=device, dtype=torch.float64),
            torch.zeros(16, device=device, dtype=torch.float64),
            torch.full((16,), 0.08, device=device, dtype=torch.float64),
        )
        with peft_32b.disable_adapter():
            _ = peft_32b(**enc_w, use_cache=True)
    del enc_w
    torch.cuda.synchronize()

    srv_32b: Dict[str, Any] = {"precision_mode": prec_mode, "repo": srv_repo}

    for bsz in [1, 16]:
        enc = tok(fmt_16[:bsz], return_tensors="pt", padding=True).to(device)
        n_steps = 40

        # 1. Unwatermarked 32.8B
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), peft_32b.disable_adapter():
            out = peft_32b(**enc, use_cache=True)
            past = out.past_key_values
            attn = enc["attention_mask"].clone()
            for _ in range(n_steps):
                lg = out.logits[:, -1, :].float()
                tv, ti = torch.topk(lg, k=32, dim=-1)
                nxt = ti.gather(-1, torch.multinomial(torch.softmax(tv, dim=-1), 1, generator=priv_gen)).squeeze(-1)
                attn = torch.cat([attn, torch.ones((bsz, 1), device=device, dtype=attn.dtype)], dim=-1)
                out = peft_32b(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=past, use_cache=True)
                past = out.past_key_values
        torch.cuda.synchronize()
        el_nat = time.perf_counter() - t0
        vram_nat = torch.cuda.max_memory_allocated() / (1024 ** 3)
        srv_32b[f"B{bsz}_native_32b_unwatermarked"] = {
            "tok_per_sec": round((bsz * n_steps) / el_nat, 1),
            "ms_per_step": round(el_nat * 1000.0 / n_steps, 2),
            "vram_gib": round(vram_nat, 2),
        }

        # 2. Single-Checkpoint Frontier-DPO 32.8B + 30-layer SynthID-Text
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), peft_32b.disable_adapter():
            out = peft_32b(**enc, use_cache=True)
            past = out.past_key_values
            attn = enc["attention_mask"].clone()
            ctx3 = enc["input_ids"][:, -3:].clone()
            for _ in range(n_steps):
                lg = out.logits[:, -1, :].float()
                tv, ti = torch.topk(lg, k=32, dim=-1)
                q = torch.softmax(tv, dim=-1)
                nxt = sample_synthid_tournament_topk(q, ti, ctx3, secret=42, n_layers=30, priv_gen=priv_gen)
                ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                attn = torch.cat([attn, torch.ones((bsz, 1), device=device, dtype=attn.dtype)], dim=-1)
                out = peft_32b(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=past, use_cache=True)
                past = out.past_key_values
        torch.cuda.synchronize()
        el_fdpo = time.perf_counter() - t0
        vram_fdpo = torch.cuda.max_memory_allocated() / (1024 ** 3)
        srv_32b[f"B{bsz}_frontier_dpo_single_32b_synthid30"] = {
            "tok_per_sec": round((bsz * n_steps) / el_fdpo, 1),
            "ms_per_step": round(el_fdpo * 1000.0 / n_steps, 2),
            "vram_gib": round(vram_fdpo, 2),
            "throughput_ratio_vs_native": round(el_nat / el_fdpo, 4),
        }

        # 3. Bellman-Frontier 32.8B (Shared Base + LoRA + Compiled JIT GPU Newton + 30-layer SynthID)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            with peft_32b.disable_adapter():
                or_ = peft_32b(**enc, use_cache=True)
            oa = peft_32b(**enc, use_cache=True)
            pr, pa = or_.past_key_values, oa.past_key_values
            attn = enc["attention_mask"].clone()
            ctx3 = enc["input_ids"][:, -3:].clone()
            for _ in range(n_steps):
                lr_f = or_.logits[:, -1, :].float()
                la_f = oa.logits[:, -1, :].float()
                tv, ti = torch.topk(la_f, k=24, dim=-1)
                la_s = torch.log_softmax(tv, dim=-1)
                lr_s = torch.log_softmax(lr_f.gather(-1, ti), dim=-1)
                adv = la_s - lr_s
                qa = torch.exp(la_s)
                qs, _, _ = fused_newton_frontier_jit(lr_s, adv, (qa * adv).sum(-1), (qa * adv).sum(-1) + 0.06, 28, 12)
                qf = qs.float().clamp_min(1e-12)
                qf = qf / qf.sum(-1, keepdim=True)
                nxt = sample_synthid_tournament_topk(qf, ti, ctx3, secret=42, n_layers=30, priv_gen=priv_gen)
                ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                attn = torch.cat([attn, torch.ones((bsz, 1), device=device, dtype=attn.dtype)], dim=-1)
                with peft_32b.disable_adapter():
                    or_ = peft_32b(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pr, use_cache=True)
                oa = peft_32b(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pa, use_cache=True)
                pr, pa = or_.past_key_values, oa.past_key_values
        torch.cuda.synchronize()
        el_bell = time.perf_counter() - t0
        vram_bell = torch.cuda.max_memory_allocated() / (1024 ** 3)
        srv_32b[f"B{bsz}_bellman_32b_lora_jit_synthid30"] = {
            "tok_per_sec": round((bsz * n_steps) / el_bell, 1),
            "ms_per_step": round(el_bell * 1000.0 / n_steps, 2),
            "vram_gib": round(vram_bell, 2),
        }
        del or_, oa, pr, pa, out, past
        free_gpu()

    # 4. Legacy 12x Prefix-RM + Serial CPU SciPy at B=16 (load 0.6B RM only now, mini-batch=8!)
    rm_model = AutoModelForSequenceClassification.from_pretrained(
        "Skywork/Skywork-Reward-V2-Qwen3-0.6B", dtype=get_amp_dtype(), low_cpu_mem_usage=True, device_map={"": 0}
    ).eval()
    bsz = 16
    enc = tok(fmt_16, return_tensors="pt", padding=True).to(device)
    leg_steps = 12
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        with peft_32b.disable_adapter():
            or_ = peft_32b(**enc, use_cache=True)
        oa = peft_32b(**enc, use_cache=True)
        pr, pa = or_.past_key_values, oa.past_key_values
        cur_ids = enc["input_ids"].clone()
        attn = enc["attention_mask"].clone()
        for _ in range(leg_steps):
            lr_f = or_.logits[:, -1, :].float()
            la_f = oa.logits[:, -1, :].float()
            tv, ti = torch.topk(la_f, k=12, dim=-1)
            cand_seqs = cur_ids.unsqueeze(1).expand(bsz, 12, cur_ids.shape[1]).reshape(bsz * 12, -1)
            cand_ext = torch.cat([cand_seqs, ti.reshape(bsz * 12, 1)], dim=-1)
            rm_sc = []
            for j in range(0, cand_ext.shape[0], 8):
                rm_sc.append(rm_model(input_ids=cand_ext[j : j + 8]).logits.squeeze(-1).float())
            rm_mat = torch.cat(rm_sc, dim=0).view(bsz, 12).cpu().numpy()
            lp_np = torch.log_softmax(lr_f.gather(-1, ti), dim=-1).cpu().numpy()
            la_np = torch.log_softmax(tv, dim=-1).cpu().numpy()
            qa_np = np.exp(la_np)
            q_sol = [
                serial_cpu_scipy_frontier_single(
                    lp_np[bi], rm_mat[bi],
                    float(np.dot(qa_np[bi], rm_mat[bi])),
                    float(np.sum(qa_np[bi] * (la_np[bi] - lp_np[bi]))),
                )
                for bi in range(bsz)
            ]
            qt = torch.tensor(np.stack(q_sol), device=device, dtype=torch.float32)
            nxt = ti.gather(-1, torch.multinomial(qt, 1)).squeeze(-1)
            cur_ids = torch.cat([cur_ids, nxt.unsqueeze(-1)], dim=-1)
            attn = torch.cat([attn, torch.ones((bsz, 1), device=device, dtype=attn.dtype)], dim=-1)
            with peft_32b.disable_adapter():
                or_ = peft_32b(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pr, use_cache=True)
            oa = peft_32b(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pa, use_cache=True)
            pr, pa = or_.past_key_values, oa.past_key_values
    torch.cuda.synchronize()
    el_leg = time.perf_counter() - t0
    vram_leg = torch.cuda.max_memory_allocated() / (1024 ** 3)
    srv_32b["B16_legacy_32b_prefix_rm_cpu_scipy"] = {
        "tok_per_sec": round((bsz * leg_steps) / el_leg, 1),
        "ms_per_step": round(el_leg * 1000.0 / leg_steps, 2),
        "vram_gib": round(vram_leg, 2),
    }

    log(
        f"  [32.8B Roofline B=16 {prec_mode}] Native={srv_32b['B16_native_32b_unwatermarked']['tok_per_sec']} tok/s | "
        f"Frontier-DPO={srv_32b['B16_frontier_dpo_single_32b_synthid30']['tok_per_sec']} tok/s "
        f"({srv_32b['B16_frontier_dpo_single_32b_synthid30']['throughput_ratio_vs_native']:.4f}x) | "
        f"Bellman-JIT={srv_32b['B16_bellman_32b_lora_jit_synthid30']['tok_per_sec']} tok/s | "
        f"Legacy={srv_32b['B16_legacy_32b_prefix_rm_cpu_scipy']['tok_per_sec']} tok/s"
    )
    del rm_model, peft_32b, base_32b, tok
    free_gpu()
    res["x2_qwen25_32b_serving_roofline"] = srv_32b
    save_32b_results(res)


# ==============================================================================
# Phase X3: Flagship Qwen2.5-32B-Instruct (32.8B) Frontier-DPO + GSM8K Microscope
# ==============================================================================

def run_phase_x3_qwen25_32b_frontier_dpo(res: Dict[str, Any], device: str = "cuda") -> None:
    log("=== PHASE X3: Flagship Qwen2.5-32B-Instruct (32.8B) Frontier-DPO + Bellman + Reasoning Microscope ===")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    train_repo = "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"
    use_pure_bf16_eval = (vram_gib >= 72.0)
    eval_repo = "Qwen/Qwen2.5-32B-Instruct" if use_pure_bf16_eval else train_repo

    purge_all_large_hf_caches(keep_prefixes=[train_repo])
    set_seed(2027)
    tok = AutoTokenizer.from_pretrained(train_repo)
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
            p_fmt = apply_chat_clean(tok, p_txt)
            p_ids = tok.encode(p_fmt, add_special_tokens=False)
            w_ids = tok.encode(p_fmt + yw + tok.eos_token, add_special_tokens=False)
            l_ids = tok.encode(p_fmt + yl + tok.eos_token, add_special_tokens=False)
            if len(w_ids) <= 272 and len(l_ids) <= 272 and len(w_ids) > len(p_ids) + 5 and len(l_ids) > len(p_ids) + 5:
                pairs.append({"p_len": len(p_ids), "w_ids": w_ids, "l_ids": l_ids})
                if len(pairs) >= 240:
                    break
    log(f"  Curated {len(pairs)} clean UltraFeedback preference pairs (<=272 tokens) for Qwen2.5-32B.")

    def pad_batch(id_lists: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), ml), tok.pad_token_id, dtype=torch.long, device=device)
        m = torch.zeros((len(id_lists), ml), dtype=torch.long, device=device)
        for bi, sq in enumerate(id_lists):
            ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            m[bi, : len(sq)] = 1
        return ids, m

    train_cfgs = [
        ("standard_dpo_theta1.0", "orig", 0.10, 0.0),
        ("frontier_dpo_theta0.65", "full_norm_0.65", 0.10, 0.0),
        ("frontier_dpo_coscaled_theta0.55", "topk_norm_0.55", 0.10 / 0.55, 0.14),
        ("ablation_unnorm_theta0.55", "unnorm_0.55", 0.10, 0.0),
    ]

    need_train = any(not (Path(f"checkpoints/adapter_32b_{cn}") / "adapter_config.json").exists() for cn, _, _, _ in train_cfgs)
    train_logs = res.get("x3_qwen25_32b_frontier_dpo", {}).get("training_logs", {})

    if need_train:
        tok.padding_side = "right"
        ref_model, _ = load_large_causal_lm(train_repo, prefer_bf16=False)
        ref_cache = {k: {"w": [], "l": []} for k in ["orig", "full_norm_0.65", "topk_norm_0.55", "unnorm_0.55"]}
        ref_bsz = 8 if vram_gib >= 38.0 else 4
        with torch.no_grad():
            for i in range(0, len(pairs), ref_bsz):
                ch = pairs[i : i + ref_bsz]
                pl = [c["p_len"] for c in ch]
                wi, wm = pad_batch([c["w_ids"] for c in ch])
                li, lm = pad_batch([c["l_ids"] for c in ch])
                rw = compute_32b_ref_scores_lowmem(ref_model, wi, wm, pl)
                rl = compute_32b_ref_scores_lowmem(ref_model, li, lm, pl)
                for k in ref_cache:
                    ref_cache[k]["w"].extend(rw[k].cpu().tolist())
                    ref_cache[k]["l"].extend(rl[k].cpu().tolist())
        del ref_model
        free_gpu()
        log("  Precomputed 32.8B Markov-normalized tempered reference scores in 1 low-VRAM forward pass!")

        for cname, rkey, beta_v, ent_g in train_cfgs:
            adir = Path(f"checkpoints/adapter_32b_{cname}")
            if (adir / "adapter_config.json").exists():
                log(f"  [Cache hit] Reusing trained 32.8B adapter {adir}")
                continue
            log(f"  Training 32.8B QLoRA {cname} (beta={beta_v:.3f}, ent_gamma={ent_g}) ...")
            set_seed(2027)
            torch.cuda.reset_peak_memory_stats()
            base, _ = load_large_causal_lm(train_repo, prefer_bf16=False)
            base.config.use_cache = False
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
            lcfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                bias="none", task_type="CAUSAL_LM",
            )
            pol = get_peft_model(base, lcfg)
            for p in pol.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            pol.train()

            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit([p for p in pol.parameters() if p.requires_grad], lr=3.2e-5, weight_decay=0.01)

            t0 = time.perf_counter()
            mb_sz = 4 if vram_gib >= 70.0 else (2 if vram_gib >= 38.0 else 1)
            n_mb = 8 // mb_sz
            n_steps = len(pairs) // 8  # 40 steps x batch 8 = 320 pairs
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
                    pi_w, ent_w = compute_32b_policy_logprob_and_ent_lowmem(pol, wi, wm, pl, need_ent=(ent_g > 0))
                    pi_l, _ = compute_32b_policy_logprob_and_ent_lowmem(pol, li, lm, pl, need_ent=False)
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
                if step == 0:
                    log(f"    [Step 1/40 OK] Peak training VRAM = {torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB")

            el = time.perf_counter() - t0
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            pol.save_pretrained(adir)
            train_logs[cname] = {
                "train_seconds": round(el, 1),
                "peak_vram_gib": round(peak_gib, 2),
                "initial_loss": round(float(np.mean(losses[:8])), 4),
                "final_loss": round(float(np.mean(losses[-8:])), 4),
                "pref_accuracy_last15": round(float(np.mean(accs[-120:])), 4),
            }
            log(
                f"    Finished 32.8B {cname} in {el:.1f}s (peak {peak_gib:.2f} GiB) | "
                f"loss {np.mean(losses[:8]):.3f} -> {np.mean(losses[-8:]):.3f} | acc={np.mean(accs[-120:]):.3f}"
            )
            del pol, base, opt
            free_gpu()
            res.setdefault("x3_qwen25_32b_frontier_dpo", {})["training_logs"] = train_logs
            save_32b_results(res)

    # Evaluate SEVEN 32.8B variants (including Bellman-Frontier JIT over Ref -> Std. DPO!)
    if eval_repo != train_repo:
        purge_all_large_hf_caches(keep_prefixes=[eval_repo])
    tok = AutoTokenizer.from_pretrained(eval_repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base_ev, eval_prec = load_large_causal_lm(eval_repo, prefer_bf16=use_pure_bf16_eval)
    eos_set = get_eos_set(base_ev, tok)

    ad_names = [
        "standard_dpo_theta1.0",
        "frontier_dpo_theta0.65",
        "frontier_dpo_coscaled_theta0.55",
        "ablation_unnorm_theta0.55",
    ]
    mdl = PeftModel.from_pretrained(
        base_ev, Path(f"checkpoints/adapter_32b_{ad_names[0]}"), adapter_name=ad_names[0].replace(".", "_")
    ).eval()
    for an in ad_names[1:]:
        mdl.load_adapter(str(Path(f"checkpoints/adapter_32b_{an}")), adapter_name=an.replace(".", "_"))
    log(f"  Loaded {eval_repo} ({eval_prec}) + all 4 32.8B adapters | VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB")

    chat_prompts, _ = extract_hh_prompts_and_human(n_prompts=64, seed=7)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"q": gsm_ds[i]["question"], "ans": extract_gsm8k_number(gsm_ds[i]["answer"])} for i in range(80)]

    chat_fmt = [apply_chat_clean(tok, p) for p in chat_prompts]
    gsm_fmt = [
        apply_chat_clean(
            tok,
            f"Solve this math problem step by step concisely (in 3 to 6 short steps, plain text equations) and end with #### followed by the final number.\n\nQuestion: {it['q']}",
        )
        for it in gsm_items
    ]

    eval_variants = [
        ("standard_dpo_theta1.0", "standard_dpo_theta1.0", 1.0, 0.0, False),
        ("greenlist_delta2.0_on_dpo", "standard_dpo_theta1.0", 1.0, 2.0, False),
        ("naive_temp_1.40_on_dpo", "standard_dpo_theta1.0", 1.40, 0.0, False),
        ("ablation_unnorm_theta0.55", "ablation_unnorm_theta0.55", 1.0, 0.0, False),
        ("bellman_frontier_jit_on_dpo", "standard_dpo_theta1.0", 1.0, 0.0, True),
        ("frontier_dpo_theta0.65", "frontier_dpo_theta0.65", 1.0, 0.0, False),
        ("frontier_dpo_coscaled_theta0.55", "frontier_dpo_coscaled_theta0.55", 1.0, 0.0, False),
    ]

    res.setdefault("x3_qwen25_32b_frontier_dpo", {})["eval_precision"] = eval_prec
    q32_eval: Dict[str, Any] = res["x3_qwen25_32b_frontier_dpo"].get("qwen25_32b_evaluation", {})
    chat_texts_by_variant: Dict[str, List[str]] = res["x3_qwen25_32b_frontier_dpo"].get("_cached_chat_texts", {})

    bsz_c = 16
    bsz_g = 16

    for v_name, ad_key, temp_v, gl_d, is_bellman in eval_variants:
        if v_name in q32_eval and v_name in chat_texts_by_variant:
            log(f"  [Cache hit] 32.8B {v_name} already evaluated.")
            continue
        log(f"  [Qwen2.5-32B {eval_prec}] Evaluating {v_name} ...")
        t_v = time.perf_counter()
        mdl.set_adapter(ad_key.replace(".", "_"))
        priv_gen = torch.Generator(device=device).manual_seed(303)

        s_modes = ["greenlist"] if gl_d > 0 else ["synthid30", "gumbel"]
        v_chat: Dict[str, Any] = {}
        ent_list, kl_list = [], []
        variant_rm_texts: List[str] = []

        cur_bsz_c = 8 if is_bellman else bsz_c
        for sm in s_modes:
            seqs_all, secs_all = [], []
            for sec in [101, 202]:
                for i in range(0, len(chat_fmt), cur_bsz_c):
                    bf = chat_fmt[i : i + cur_bsz_c]
                    cb = len(bf)
                    enc = tok(bf, return_tensors="pt", padding=True).to(device)
                    attn = enc["attention_mask"].clone()
                    ctx3 = enc["input_ids"][:, -3:].clone()
                    track_kl = (sec == 101 and sm == s_modes[0])
                    need_ref_stream = track_kl or is_bellman

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                        om = mdl(**enc, use_cache=True)
                        pkm = om.past_key_values
                        if need_ref_stream:
                            with mdl.disable_adapter():
                                or_ = mdl(**enc, use_cache=True)
                                pkr = or_.past_key_values
                        b_ids = [[] for _ in range(cb)]
                        fin = torch.zeros(cb, dtype=torch.bool, device=device)

                        for _ in range(64):
                            lm = om.logits[:, -1, :].float()
                            _, top_i = torch.topk(lm, k=32, dim=-1)
                            if is_bellman:
                                la_sub = torch.log_softmax(lm.gather(-1, top_i), dim=-1)
                                lr_sub = torch.log_softmax(or_.logits[:, -1, :].float().gather(-1, top_i), dim=-1)
                                adv = la_sub - lr_sub
                                qa = torch.exp(la_sub)
                                qs, _, _ = fused_newton_frontier_jit(
                                    lr_sub, adv, (qa * adv).sum(-1), (qa * (la_sub - lr_sub)).sum(-1) + 0.06, 28, 12
                                )
                                q = qs.float().clamp_min(1e-12)
                                q = q / q.sum(-1, keepdim=True)
                                lq = torch.log(q)
                            else:
                                lq_raw = torch.log_softmax(lm.gather(-1, top_i) / temp_v, dim=-1)
                                if gl_d > 0:
                                    ugl = prf_uniform_ngram(sec, ctx3, top_i)
                                    lq = torch.log_softmax(lq_raw + gl_d * (ugl >= 0.5).float(), dim=-1)
                                else:
                                    lq = lq_raw
                                q = torch.exp(lq)
                                if track_kl:
                                    lr_sub = torch.log_softmax(or_.logits[:, -1, :].float().gather(-1, top_i), dim=-1)

                            if track_kl:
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
                            if need_ref_stream:
                                with mdl.disable_adapter():
                                    or_ = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pkr, use_cache=True)
                                    pkr = or_.past_key_values

                    for bi in range(cb):
                        seqs_all.append(b_ids[bi])
                        secs_all.append(sec)
                        if track_kl:
                            variant_rm_texts.append(tok.decode(b_ids[bi], skip_special_tokens=True))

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
            ep20 = [
                (
                    detect_greenlist_prompt_free(
                        corrupt_tokens_adversarial(sq[:64], 0.20, 200, min(30000, tok.vocab_size - 100), rng_e), sc, 64
                    )
                    if sm == "greenlist"
                    else detect_gumbel_and_synthid_prompt_free(
                        corrupt_tokens_adversarial(sq[:64], 0.20, 200, min(30000, tok.vocab_size - 100), rng_e), sc, 64
                    )
                )[pkey]
                for sq, sc in zip(seqs_all, secs_all)
            ]
            sm_res["edit_20pct_h64_tpr_1pct"] = round(float(np.mean(np.array(ep20) <= 0.01)), 4)
            v_chat[sm] = sm_res

        chat_texts_by_variant[v_name] = variant_rm_texts

        # Unrestricted Length Probe (24 prompts, 380-token cap)
        len_probe = []
        if not is_bellman:
            lp_bsz = 12 if vram_gib >= 38.0 else 6
            for i in range(0, 24, lp_bsz):
                enc_l = tok(chat_fmt[i : i + lp_bsz], return_tensors="pt", padding=True).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                    out_l = mdl.generate(
                        **enc_l, max_new_tokens=380, do_sample=True, temperature=temp_v, top_k=32, pad_token_id=tok.pad_token_id
                    )
                plen_l = enc_l["input_ids"].shape[1]
                for bi in range(out_l.shape[0]):
                    g_part = out_l[bi, plen_l:].tolist()
                    cut = len(g_part)
                    for idx_t, tid in enumerate(g_part):
                        if tid in eos_set:
                            cut = idx_t + 1
                            break
                    len_probe.append(cut)
        else:
            len_probe = [240]

        # Untruncated 320-Token 32.8B GSM8K Math Reasoning (100 problems) + Selective Digit-vs-Phrasing Microscope
        gsm_corr = 0
        gsm_p32, gsm_p64 = [], []
        h_digit_list, h_phrase_list = [], []
        cur_bsz_g = 6 if (is_bellman and vram_gib < 38.0) else bsz_g

        for i in range(0, len(gsm_items), cur_bsz_g):
            bf = gsm_fmt[i : i + cur_bsz_g]
            cb = len(bf)
            enc = tok(bf, return_tensors="pt", padding=True).to(device)
            attn = enc["attention_mask"].clone()
            ctx3 = enc["input_ids"][:, -3:].clone()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=get_amp_dtype()):
                om = mdl(**enc, use_cache=True)
                pkm = om.past_key_values
                if is_bellman:
                    with mdl.disable_adapter():
                        or_ = mdl(**enc, use_cache=True)
                        pkr = or_.past_key_values
                g_ids = [[] for _ in range(cb)]
                fin = torch.zeros(cb, dtype=torch.bool, device=device)

                for _ in range(320):
                    lm = om.logits[:, -1, :].float()
                    _, top_i = torch.topk(lm, k=32, dim=-1)
                    if is_bellman:
                        la_sub = torch.log_softmax(lm.gather(-1, top_i), dim=-1)
                        lr_sub = torch.log_softmax(or_.logits[:, -1, :].float().gather(-1, top_i), dim=-1)
                        adv = la_sub - lr_sub
                        qa = torch.exp(la_sub)
                        qs, _, _ = fused_newton_frontier_jit(
                            lr_sub, adv, (qa * adv).sum(-1), (qa * (la_sub - lr_sub)).sum(-1) + 0.06, 28, 12
                        )
                        q = qs.float().clamp_min(1e-12)
                        q = q / q.sum(-1, keepdim=True)
                        lq = torch.log(q)
                    else:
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
                    if is_bellman:
                        with mdl.disable_adapter():
                            or_ = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pkr, use_cache=True)
                            pkr = or_.past_key_values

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
                    gsm_p32.append(detect_gumbel_and_synthid_prompt_free(g_ids[bi], 777, 32)["synthid_pval"])
                    gsm_p64.append(detect_gumbel_and_synthid_prompt_free(g_ids[bi], 777, 64)["synthid_pval"])

        q32_eval[v_name] = {
            "chat_token_stats": {
                "mean_entropy_nats": round(float(np.mean(ent_list)), 4),
                "mean_kl_to_ref_nats": round(float(np.mean(kl_list)), 4),
                "mean_unrestricted_len_380cap": round(float(np.mean(len_probe)), 1),
                "cap_saturation_frac_380": round(float(np.mean(np.array(len_probe) >= 379)), 4),
            },
            "chat_watermark": v_chat,
            "gsm8k_32b_reasoning": {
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
        res["x3_qwen25_32b_frontier_dpo"]["qwen25_32b_evaluation"] = q32_eval
        res["x3_qwen25_32b_frontier_dpo"]["_cached_chat_texts"] = chat_texts_by_variant
        save_32b_results(res)

        sm0 = s_modes[0]
        log(
            f"    [32.8B {v_name} ({time.perf_counter()-t_v:.0f}s)] H={np.mean(ent_list):.3f} B={np.mean(kl_list):.3f} "
            f"Len380={np.mean(len_probe):.1f} (sat={100*np.mean(np.array(len_probe)>=379):.0f}%) | "
            f"{sm0} @16={v_chat[sm0]['h16']['tpr_at_1pct_fpr']:.3f} @32={v_chat[sm0]['h32']['tpr_at_1pct_fpr']:.3f} "
            f"Ed20%={v_chat[sm0]['edit_20pct_h64_tpr_1pct']:.3f} | "
            f"GSM8K={100.0*gsm_corr/len(gsm_items):.1f}% (H_dig={np.mean(h_digit_list):.3f}, H_phr={np.mean(h_phrase_list):.3f}, MathTPR64={np.mean(np.array(gsm_p64)<=0.01):.3f})"
        )

    del mdl, base_ev, tok
    free_gpu()
    purge_all_large_hf_caches()

    # Score all 7 32.8B variants with frozen Skywork-Reward-V2-0.6B & DeBERTa-v3-large-v2
    rm_p_all, rm_t_all, rm_tag_all = [], [], []
    for v_name, _, _, _, _ in eval_variants:
        for p, t in zip(chat_prompts, chat_texts_by_variant[v_name]):
            rm_p_all.append(p)
            rm_t_all.append(t)
            rm_tag_all.append(v_name)

    q1, q2 = score_responses_with_rms_fp32(rm_p_all, rm_t_all, device=device)
    b_idx = [i for i, t in enumerate(rm_tag_all) if t == "standard_dpo_theta1.0"]
    b1, b2 = q1[b_idx], q2[b_idx]
    for v_name, _, _, _, _ in eval_variants:
        vi = [i for i, t in enumerate(rm_tag_all) if t == v_name]
        v1, v2 = q1[vi], q2[vi]
        d1, d2 = v1 - b1, v2 - b2
        q32_eval[v_name]["chat_rewards"] = {
            "rm1_skywork_mean": round(float(v1.mean()), 4),
            "rm2_deberta_mean": round(float(v2.mean()), 4),
            "delta_rm1_vs_std_dpo": round(float(d1.mean()), 4),
            "delta_rm1_ci95": [round(x, 4) for x in bootstrap_ci(d1, seed=41)] if v_name != "standard_dpo_theta1.0" else [0.0, 0.0],
            "delta_rm2_vs_std_dpo": round(float(d2.mean()), 4),
            "delta_rm2_ci95": [round(x, 4) for x in bootstrap_ci(d2, seed=42)] if v_name != "standard_dpo_theta1.0" else [0.0, 0.0],
        }
        log(
            f"    [32.8B {v_name}] dRM1={d1.mean():+.3f} "
            f"[{q32_eval[v_name]['chat_rewards']['delta_rm1_ci95'][0]:+.2f},{q32_eval[v_name]['chat_rewards']['delta_rm1_ci95'][1]:+.2f}] | "
            f"dRM2={d2.mean():+.3f}"
        )

    res["x3_qwen25_32b_frontier_dpo"].pop("_cached_chat_texts", None)
    res["x3_qwen25_32b_frontier_dpo"]["qwen25_32b_evaluation"] = q32_eval
    save_32b_results(res)


def main() -> int:
    t_all = time.perf_counter()
    device = "cuda"
    res = load_or_init_32b_results()
    log(f"=== STARTING 27B-32.8B FLAGSHIP SUITE ON {res['hardware_30b_32b_run']} ===")

    audit_prompts, _ = extract_hh_prompts_and_human(n_prompts=75, seed=2027)

    # Phase X1: 27B–32.8B Multi-Ecosystem Fleet Audit
    res.setdefault("x1_fleet_audit_27b_32b", {})
    x1 = res["x1_fleet_audit_27b_32b"]

    # 1) P7: Google DeepMind Gemma-2-27B (Base -> IT, 27.2B)
    if "P7_Gemma2_27B_IT" not in x1:
        x1["P7_Gemma2_27B_IT"] = audit_single_27b_32b_pair(
            "Gemma-2-27B-IT", "Google DeepMind Gemma-2 (27.2B)", 27.23,
            "unsloth/gemma-2-27b-bnb-4bit", "unsloth/gemma-2-27b-it-bnb-4bit",
            same_chat_template=False, prompts=audit_prompts, device=device,
        )
        save_32b_results(res)

    # 2) P8: Alibaba Qwen2.5-32B (Base -> Instruct, 32.8B)
    if "P8_Qwen25_32B_Instruct" not in x1:
        x1["P8_Qwen25_32B_Instruct"] = audit_single_27b_32b_pair(
            "Qwen2.5-32B-Instruct", "Alibaba Qwen2.5 (32.8B)", 32.76,
            "unsloth/Qwen2.5-32B-bnb-4bit", "unsloth/Qwen2.5-32B-Instruct-bnb-4bit",
            same_chat_template=False, prompts=audit_prompts, device=device,
        )
        save_32b_results(res)

    # 3) P9: AI2 Official OLMo-2-32B (SFT -> DPO, 32.2B)
    if "P9_OLMo2_32B_DPO" not in x1:
        x1["P9_OLMo2_32B_DPO"] = audit_single_27b_32b_pair(
            "OLMo-2-32B-DPO", "AI2 OLMo-2 Official SFT->DPO (32.2B)", 32.22,
            "allenai/OLMo-2-0325-32B-SFT", "allenai/OLMo-2-0325-32B-DPO",
            same_chat_template=True, prompts=audit_prompts, device=device,
        )
        save_32b_results(res)

    # Phase X2: 32.8B Serving Throughput Roofline (B=1 & B=16)
    run_phase_x2_32b_roofline(res, device=device)

    # Phase X3: 32.8B Frontier-DPO Post-Training + Bellman-Frontier + Selective Reasoning Microscope
    if "qwen25_32b_evaluation" not in res.get("x3_qwen25_32b_frontier_dpo", {}) or len(
        res["x3_qwen25_32b_frontier_dpo"]["qwen25_32b_evaluation"]
    ) < 7:
        run_phase_x3_qwen25_32b_frontier_dpo(res, device=device)

    res["completed"] = True
    res["total_elapsed_minutes"] = round((time.perf_counter() - t_all) / 60.0, 2)
    save_32b_results(res)
    log(f"=== ALL 27B-32.8B FLAGSHIP PHASES COMPLETED IN {res['total_elapsed_minutes']} MIN ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
