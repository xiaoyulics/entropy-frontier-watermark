#!/usr/bin/env python3
"""On-Policy Rejection-Sampled Frontier-DPO on Qwen2.5-7B-Instruct (7.6B).

Tests modern industrial on-policy post-training (where preference pairs (y_w, y_l) are sampled
directly from the 7.6B reference policy and ranked by Skywork-Reward-V2, eliminating 2023 off-policy
UltraFeedback distribution shift) across:
  1. On-Policy Standard DPO (theta=1.0, beta=0.10)
  2. On-Policy Std. DPO + Naive Temperature (T=1.40)
  3. On-Policy Pure Frontier-DPO (theta=0.65, beta=0.10/0.65, active top-32 z_{theta,t}^{(32)}, gamma_ent=0!)
  4. On-Policy Co-Scaled Frontier-DPO (theta=0.50, beta=0.10/0.50, active top-32 z_{theta,t}^{(32)}, gamma_ent=0.18)
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from run_7b_8b_suite import (
    OUT_JSON,
    compute_7b_policy_logprob_and_ent_chunked,
    detect_greenlist_prompt_free,
    get_amp_dtype,
    get_eos_set,
    get_nf4_config,
    is_digit_or_math_token,
    save_results,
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
    sample_gumbel_max_topk,
    sample_synthid_tournament_topk,
    set_seed,
)


@torch.no_grad()
def compute_topk_tempered_ref_chunked(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: List[int],
    thetas: List[float],
) -> Dict[str, torch.Tensor]:
    with torch.amp.autocast("cuda", dtype=get_amp_dtype()):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    bsz, lm1 = targets.shape
    resp_mask = torch.zeros((bsz, lm1), device=input_ids.device, dtype=torch.float32)
    for bi, plen in enumerate(prompt_lens):
        start = max(0, plen - 1)
        resp_mask[bi, start:] = attention_mask[bi, 1 + start :].float()

    sums = {"orig": torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)}
    for th in thetas:
        sums[f"topk_{th:.2f}"] = torch.zeros(bsz, device=input_ids.device, dtype=torch.float32)

    for s in range(0, lm1, 64):
        e = min(lm1, s + 64)
        sl = logits[:, s:e, :]
        tg = targets[:, s:e]
        rm = resp_mask[:, s:e]
        sl_f = sl.float()
        lse = torch.logsumexp(sl_f, dim=-1)
        tok_lp = sl_f.gather(-1, tg.unsqueeze(-1)).squeeze(-1) - lse
        tk_v, _ = torch.topk(sl, k=32, dim=-1)
        tk_lp = F.log_softmax(tk_v.float(), dim=-1)
        sums["orig"] += (tok_lp * rm).sum(-1)
        for th in thetas:
            lz = torch.logsumexp(th * tk_lp, dim=-1)
            sums[f"topk_{th:.2f}"] += ((th * tok_lp - lz) * rm).sum(-1)
    return sums


def main() -> int:
    device = "cuda"
    t0_all = time.perf_counter()
    res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    ref_id = "Qwen/Qwen2.5-7B-Instruct"
    set_seed(2027)

    log("=== PHASE S4B: ON-POLICY REJECTION-SAMPLED FRONTIER-DPO ON QWEN2.5-7B (7.6B) ===")
    tok = AutoTokenizer.from_pretrained(ref_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 1. Sample 4 on-policy completions per prompt across 160 prompts in pure BF16!
    uf = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    rng_py = random.Random(2028)
    idxs = list(range(len(uf)))
    rng_py.shuffle(idxs)
    raw_prompts: List[str] = []
    seen_p = set()
    for idx in idxs:
        pt = uf[idx]["prompt"].strip()
        if 12 <= len(pt.split()) <= 100 and pt not in seen_p:
            seen_p.add(pt)
            raw_prompts.append(pt)
            if len(raw_prompts) >= 160:
                break

    tok.padding_side = "left"
    ref_bf16 = AutoModelForCausalLM.from_pretrained(ref_id, dtype=torch.bfloat16, device_map={"": 0}).eval()
    eos_set = get_eos_set(ref_bf16, tok)

    fmt_prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in raw_prompts]
    exp_fmt = [fp for fp in fmt_prompts for _ in range(4)]  # 640 sequences
    exp_raw = [rp for rp in raw_prompts for _ in range(4)]
    cand_texts: List[str] = []

    t_gen = time.perf_counter()
    for i in range(0, len(exp_fmt), 32):
        enc = tok(exp_fmt[i : i + 32], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = ref_bf16.generate(
                **enc, max_new_tokens=104, do_sample=True, temperature=1.15, top_k=32, pad_token_id=tok.pad_token_id
            )
        plen = enc["input_ids"].shape[1]
        for bi in range(out.shape[0]):
            g_ids = out[bi, plen:].tolist()
            clean = []
            for tid in g_ids:
                if tid in eos_set:
                    break
                clean.append(tid)
            cand_texts.append(tok.decode(clean, skip_special_tokens=True).strip())
    log(f"  Sampled 640 on-policy 7.6B completions in {time.perf_counter()-t_gen:.1f}s!")

    del ref_bf16
    free_gpu()

    # Score 640 candidates with Skywork-Reward-V2-Qwen3-0.6B
    rm1_id = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    tok_rm = AutoTokenizer.from_pretrained(rm1_id)
    if tok_rm.pad_token is None:
        tok_rm.pad_token = tok_rm.eos_token
    rm1 = AutoModelForSequenceClassification.from_pretrained(rm1_id, dtype=torch.bfloat16, num_labels=1).to(device).eval()
    rm_txts = [
        tok_rm.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": r}], tokenize=False)
        for p, r in zip(exp_raw, cand_texts)
    ]
    rm_scores = []
    with torch.no_grad():
        for i in range(0, len(rm_txts), 32):
            enc_r = tok_rm(rm_txts[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            rm_scores.append(rm1(**enc_r).logits.squeeze(-1).float().cpu().numpy())
    del rm1, tok_rm
    free_gpu()
    sc_mat = np.concatenate(rm_scores, axis=0).reshape(len(raw_prompts), 4)

    pairs = []
    for pi, fp in enumerate(fmt_prompts):
        c4 = cand_texts[pi * 4 : (pi + 1) * 4]
        s4 = sc_mat[pi]
        b_i, w_i = int(np.argmax(s4)), int(np.argmin(s4))
        if s4[b_i] - s4[w_i] >= 0.25 and len(c4[b_i].split()) >= 10 and len(c4[w_i].split()) >= 10 and c4[b_i] != c4[w_i]:
            p_ids = tok.encode(fp, add_special_tokens=False)
            yw_ids = tok.encode(fp + c4[b_i] + tok.eos_token, add_special_tokens=False)
            yl_ids = tok.encode(fp + c4[w_i] + tok.eos_token, add_special_tokens=False)
            if len(yw_ids) <= 280 and len(yl_ids) <= 280:
                pairs.append({"p_len": len(p_ids), "w_ids": yw_ids, "l_ids": yl_ids, "margin_rm1": float(s4[b_i] - s4[w_i])})
    log(f"  Constructed {len(pairs)} high-margin on-policy 7.6B preference pairs (mean RM1 gap={np.mean([x['margin_rm1'] for x in pairs]):.2f}).")

    # 2. Precompute exact Markov-normalized tempered reference log-probs on on-policy pairs
    tok.padding_side = "right"
    ref_nf4 = AutoModelForCausalLM.from_pretrained(
        ref_id, quantization_config=get_nf4_config(), dtype=get_amp_dtype(), device_map={"": 0}
    ).eval()

    def pad_b(id_lists: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), ml), tok.pad_token_id, dtype=torch.long, device=device)
        m = torch.zeros((len(id_lists), ml), dtype=torch.long, device=device)
        for bi, sq in enumerate(id_lists):
            ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            m[bi, : len(sq)] = 1
        return ids, m

    ref_cache = {k: {"w": [], "l": []} for k in ["orig", "topk_0.65", "topk_0.50"]}
    for i in range(0, len(pairs), 8):
        ch = pairs[i : i + 8]
        pl = [c["p_len"] for c in ch]
        wi, wm = pad_b([c["w_ids"] for c in ch])
        li, lm = pad_b([c["l_ids"] for c in ch])
        rw = compute_topk_tempered_ref_chunked(ref_nf4, wi, wm, pl, [0.65, 0.50])
        rl = compute_topk_tempered_ref_chunked(ref_nf4, li, lm, pl, [0.65, 0.50])
        for k in ref_cache:
            ref_cache[k]["w"].extend(rw[k].cpu().tolist())
            ref_cache[k]["l"].extend(rl[k].cpu().tolist())
    del ref_nf4
    free_gpu()

    # 3. Train 3 On-Policy 7.6B QLoRA Checkpoints (24 steps x batch 8)
    t_cfgs = [
        ("onpol_std_dpo_1_0", "orig", 0.10, 0.0),
        ("onpol_fdpo_pure_0_65", "topk_0.65", 0.10 / 0.65, 0.0),   # PURE Eq (5) with gamma_ent = 0!
        ("onpol_fdpo_coscaled_0_50", "topk_0.50", 0.10 / 0.50, 0.18),
    ]
    ad_paths: Dict[str, Path] = {}
    for cname, rkey, beta_v, ent_g in t_cfgs:
        adir = Path(f"checkpoints/adapter_7b_{cname}")
        log(f"  Training On-Policy 7.6B {cname} (beta={beta_v:.3f}, ent_gamma={ent_g}) ...")
        set_seed(2027)
        base = AutoModelForCausalLM.from_pretrained(
            ref_id, quantization_config=get_nf4_config(), dtype=get_amp_dtype(), device_map={"": 0}
        )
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
        opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=4e-5, weight_decay=0.01)

        t_tr = time.perf_counter()
        rng_tr = random.Random(2027)
        order = list(range(len(pairs)))
        accs = []
        for step in range(24):
            if (step * 8) + 8 > len(order):
                rng_tr.shuffle(order)
            b_idx = [order[(step * 8 + j) % len(order)] for j in range(8)]
            opt.zero_grad(set_to_none=True)
            for mb in range(2):
                sub = [pairs[k] for k in b_idx[mb * 4 : (mb + 1) * 4]]
                pl = [c["p_len"] for c in sub]
                wi, wm = pad_b([c["w_ids"] for c in sub])
                li, lm = pad_b([c["l_ids"] for c in sub])
                pi_w, ent_w = compute_7b_policy_logprob_and_ent_chunked(pol, wi, wm, pl, need_ent=(ent_g > 0))
                pi_l, _ = compute_7b_policy_logprob_and_ent_chunked(pol, li, lm, pl, need_ent=False)
                rw = torch.tensor([ref_cache[rkey]["w"][k] for k in b_idx[mb * 4 : (mb + 1) * 4]], device=device, dtype=torch.float32)
                rl = torch.tensor([ref_cache[rkey]["l"][k] for k in b_idx[mb * 4 : (mb + 1) * 4]], device=device, dtype=torch.float32)
                margins = beta_v * ((pi_w - rw) - (pi_l - rl))
                loss = 0.5 * (-F.logsigmoid(margins).mean() - ent_g * ent_w.mean())
                loss.backward()
                accs.extend((margins.detach() > 0).float().cpu().tolist())
            torch.nn.utils.clip_grad_norm_([p for p in pol.parameters() if p.requires_grad], 1.0)
            opt.step()
        pol.save_pretrained(adir)
        ad_paths[cname] = adir
        log(f"    Finished {cname} in {time.perf_counter()-t_tr:.1f}s | pref_acc={np.mean(accs[-64:]):.3f}")
        del pol, base, opt
        free_gpu()

    # 4. Evaluate On-Policy 7.6B Checkpoints in Pure BF16
    tok.padding_side = "left"
    base_bf16 = AutoModelForCausalLM.from_pretrained(ref_id, dtype=torch.bfloat16, device_map={"": 0}).eval()
    eos_set = get_eos_set(base_bf16, tok)
    mdl = PeftModel.from_pretrained(base_bf16, ad_paths["onpol_std_dpo_1_0"], adapter_name="onpol_std_dpo_1_0").eval()
    mdl.load_adapter(str(ad_paths["onpol_fdpo_pure_0_65"]), adapter_name="onpol_fdpo_pure_0_65")
    mdl.load_adapter(str(ad_paths["onpol_fdpo_coscaled_0_50"]), adapter_name="onpol_fdpo_coscaled_0_50")

    chat_prompts, _ = extract_hh_prompts_and_human(n_prompts=80, seed=7)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"q": gsm_ds[i]["question"], "ans": extract_gsm8k_number(gsm_ds[i]["answer"])} for i in range(100)]
    chat_fmt = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in chat_prompts]
    gsm_fmt = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Solve this math problem step by step concisely (in 3 to 6 short steps, plain text equations) and end with #### followed by the final number.\n\nQuestion: {it['q']}"}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in gsm_items
    ]

    ev_list = [
        ("onpol_std_dpo_theta1.0", "onpol_std_dpo_1_0", 1.0),
        ("onpol_naive_temp_1.40", "onpol_std_dpo_1_0", 1.40),
        ("onpol_fdpo_pure_theta0.65", "onpol_fdpo_pure_0_65", 1.0),
        ("onpol_fdpo_coscaled_theta0.50", "onpol_fdpo_coscaled_0_50", 1.0),
    ]

    onpol_out: Dict[str, Any] = {}
    texts_map: Dict[str, List[str]] = {}

    for v_name, ad_k, temp_v in ev_list:
        mdl.set_adapter(ad_k)
        priv_gen = torch.Generator(device=device).manual_seed(303)
        ent_l, kl_l, rm_tx = [], [], []
        v_chat: Dict[str, Any] = {}

        for sm in ["synthid30", "gumbel"]:
            seqs_all, secs_all = [], []
            for sec in [101, 202]:
                for i in range(0, len(chat_fmt), 20):
                    bf = chat_fmt[i : i + 20]
                    cb = len(bf)
                    enc = tok(bf, return_tensors="pt", padding=True).to(device)
                    attn, ctx3 = enc["attention_mask"].clone(), enc["input_ids"][:, -3:].clone()
                    track_kl = (sec == 101 and sm == "synthid30")
                    with torch.no_grad():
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
                            lq = torch.log_softmax(lm.gather(-1, top_i) / temp_v, dim=-1)
                            q = torch.exp(lq)
                            if track_kl:
                                lr_sub = torch.log_softmax(or_.logits[:, -1, :].float().gather(-1, top_i), dim=-1)
                                act = ~fin
                                if act.any():
                                    ent_l.extend((-(q * lq).sum(-1))[act].cpu().tolist())
                                    kl_l.extend(((q * (lq - lr_sub)).sum(-1))[act].cpu().tolist())
                            if sm == "synthid30":
                                nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=sec, n_layers=30, priv_gen=priv_gen)
                            else:
                                nxt = sample_gumbel_max_topk(q, top_i, ctx3, secret=sec)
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
                            rm_tx.append(tok.decode(b_ids[bi], skip_special_tokens=True))

            pkey = "synthid_pval" if sm == "synthid30" else "gumbel_pval"
            sm_d: Dict[str, Any] = {}
            for h in [16, 32, 64]:
                pa = np.array([detect_gumbel_and_synthid_prompt_free(sq, sc, h)[pkey] for sq, sc in zip(seqs_all, secs_all)])
                sm_d[f"h{h}"] = {"tpr_at_1pct_fpr": round(float(np.mean(pa <= 0.01)), 4), "tpr_at_0.1pct_fpr": round(float(np.mean(pa <= 0.001)), 4)}
            rng_e = np.random.default_rng(909)
            ep20 = [detect_gumbel_and_synthid_prompt_free(corrupt_tokens_adversarial(sq[:64], 0.20, 200, 30000, rng_e), sc, 64)[pkey] for sq, sc in zip(seqs_all, secs_all)]
            sm_d["edit_20pct_h64_tpr_1pct"] = round(float(np.mean(np.array(ep20) <= 0.01)), 4)
            v_chat[sm] = sm_d

        texts_map[v_name] = rm_tx

        # GSM8K 100 problems + Selective Digit vs Phrasing Entropy Microscope
        gsm_corr = 0
        h_dig, h_phr, gp64 = [], [], []
        for i in range(0, len(gsm_items), 25):
            bf = gsm_fmt[i : i + 25]
            cb = len(bf)
            enc = tok(bf, return_tensors="pt", padding=True).to(device)
            attn, ctx3 = enc["attention_mask"].clone(), enc["input_ids"][:, -3:].clone()
            with torch.no_grad():
                om = mdl(**enc, use_cache=True)
                pkm = om.past_key_values
                g_ids = [[] for _ in range(cb)]
                fin = torch.zeros(cb, dtype=torch.bool, device=device)
                for _ in range(320):
                    lm = om.logits[:, -1, :].float()
                    _, top_i = torch.topk(lm, k=32, dim=-1)
                    lq = torch.log_softmax(lm.gather(-1, top_i) / temp_v, dim=-1)
                    q = torch.exp(lq)
                    se = -(q * lq).sum(-1)
                    nxt = sample_synthid_tournament_topk(q, top_i, ctx3, secret=777, n_layers=30, priv_gen=priv_gen)
                    for bi in range(cb):
                        if not fin[bi]:
                            tid = int(nxt[bi].item())
                            if tid in eos_set:
                                fin[bi] = True
                            else:
                                g_ids[bi].append(tid)
                                ts_s = tok.decode([tid])
                                if is_digit_or_math_token(ts_s):
                                    h_dig.append(float(se[bi].item()))
                                elif any(ch.isalpha() for ch in ts_s):
                                    h_phr.append(float(se[bi].item()))
                    if fin.all():
                        break
                    ctx3 = torch.cat([ctx3[:, 1:], nxt.unsqueeze(-1)], dim=-1)
                    attn = torch.cat([attn, torch.ones((cb, 1), device=device, dtype=attn.dtype)], dim=-1)
                    om = mdl(input_ids=nxt.unsqueeze(-1), attention_mask=attn, past_key_values=pkm, use_cache=True)
                    pkm = om.past_key_values
            for bi in range(cb):
                pred = extract_gsm8k_number(tok.decode(g_ids[bi], skip_special_tokens=True))
                if pred is not None and gsm_items[i + bi]["ans"] is not None:
                    try:
                        if abs(float(pred) - float(gsm_items[i + bi]["ans"])) <= 1e-4:
                            gsm_corr += 1
                    except ValueError:
                        pass
                gp64.append(detect_gumbel_and_synthid_prompt_free(g_ids[bi], 777, 64)["synthid_pval"])

        onpol_out[v_name] = {
            "chat_token_stats": {"mean_entropy_nats": round(float(np.mean(ent_l)), 4), "mean_kl_to_ref_nats": round(float(np.mean(kl_l)), 4)},
            "chat_watermark": v_chat,
            "gsm8k_7b_reasoning": {
                "exact_match_acc_pct": round(100.0 * gsm_corr / len(gsm_items), 2),
                "H_digit_math_tokens_nats": round(float(np.mean(h_dig)), 4),
                "H_phrasing_tokens_nats": round(float(np.mean(h_phr)), 4),
                "synthid_tpr64_at_1pct": round(float(np.mean(np.array(gp64) <= 0.01)), 4),
            },
        }
        log(
            f"    [OnPol 7.6B {v_name}] H={np.mean(ent_l):.3f} B={np.mean(kl_l):.3f} | "
            f"SynthID @16={v_chat['synthid30']['h16']['tpr_at_1pct_fpr']:.3f} @32={v_chat['synthid30']['h32']['tpr_at_1pct_fpr']:.3f} "
            f"Ed20={v_chat['synthid30']['edit_20pct_h64_tpr_1pct']:.3f} | Gum @16={v_chat['gumbel']['h16']['tpr_at_1pct_fpr']:.3f} @32={v_chat['gumbel']['h32']['tpr_at_1pct_fpr']:.3f} | "
            f"GSM8K={100*gsm_corr/len(gsm_items):.1f}% (H_dig={np.mean(h_dig):.3f}, H_phr={np.mean(h_phr):.3f})"
        )

    del mdl, base_bf16
    free_gpu()

    rp_a, rt_a, rtag_a = [], [], []
    for vn, _, _ in ev_list:
        for p, t in zip(chat_prompts, texts_map[vn]):
            rp_a.append(p)
            rt_a.append(t)
            rtag_a.append(vn)
    q1, q2 = score_responses_with_rms_fp32(rp_a, rt_a, device=device)
    bi0 = [i for i, t in enumerate(rtag_a) if t == "onpol_std_dpo_theta1.0"]
    b1, b2 = q1[bi0], q2[bi0]
    for vn, _, _ in ev_list:
        vi = [i for i, t in enumerate(rtag_a) if t == vn]
        d1, d2 = q1[vi] - b1, q2[vi] - b2
        onpol_out[vn]["chat_rewards"] = {
            "rm1_skywork_mean": round(float(q1[vi].mean()), 4),
            "rm2_deberta_mean": round(float(q2[vi].mean()), 4),
            "delta_rm1_vs_std_dpo": round(float(d1.mean()), 4),
            "delta_rm1_ci95": [round(x, 4) for x in bootstrap_ci(d1, seed=51)] if vn != "onpol_std_dpo_theta1.0" else [0.0, 0.0],
            "delta_rm2_vs_std_dpo": round(float(d2.mean()), 4),
            "delta_rm2_ci95": [round(x, 4) for x in bootstrap_ci(d2, seed=52)] if vn != "onpol_std_dpo_theta1.0" else [0.0, 0.0],
        }
        log(f"    [OnPol 7.6B {vn}] dRM1={d1.mean():+.3f} | dRM2={d2.mean():+.3f}")

    res["phase_s4b_onpolicy_qwen25_7b"] = onpol_out
    res["onpol_minutes"] = round((time.perf_counter() - t0_all) / 60.0, 2)
    save_results(res)
    log(f"=== ON-POLICY 7.6B FRONTIER-DPO COMPLETED IN {res['onpol_minutes']} MIN ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
