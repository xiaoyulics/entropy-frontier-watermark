<p align="center">
  <img src="assets/hero_banner.svg" width="100%" alt="Watermarking Post-Trained Language Models on the Entropy Frontier"/>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.22262"><img src="https://img.shields.io/badge/arXiv-2612.22262-B31B1B?style=flat-square" alt="arXiv:2612.22262"/></a>
  <a href="#1-why-post-training-collapses-watermarks"><img src="https://img.shields.io/badge/Theory-Two--Scalar_Entropy_Frontier-184E87?style=flat-square" alt="Theory"/></a>
  <a href="#2-two-reward-model-free-production-engines"><img src="https://img.shields.io/badge/Engines-Frontier--DPO_%26_Bellman--Frontier-15685A?style=flat-square" alt="Engines"/></a>
  <a href="#3-multi-scale-05b328b-empirical-findings"><img src="https://img.shields.io/badge/Scale-0.5B_to_32.8B_(4_Model_Families)-8E5515?style=flat-square" alt="Scale"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.9%2B_%7C_PyTorch_TorchScript-2C3E50?style=flat-square" alt="Python"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-4A5568?style=flat-square" alt="License"/></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.22262"><b>Paper (arXiv)</b></a> &nbsp;·&nbsp;
  <a href="#-5-second-quickstart"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="#1-why-post-training-collapses-watermarks"><b>Core Problem &amp; Quotient</b></a> &nbsp;·&nbsp;
  <a href="#2-two-reward-model-free-production-engines"><b>Frontier-DPO &amp; Bellman-Frontier</b></a> &nbsp;·&nbsp;
  <a href="#3-multi-scale-05b328b-empirical-findings"><b>0.5B–32.8B Results</b></a> &nbsp;·&nbsp;
  <a href="#4-python-api--reproducibility-suite"><b>Python API &amp; CLI</b></a> &nbsp;·&nbsp;
  <a href="#5-deployment-guide--physical-boundaries"><b>Deployment &amp; Limits</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

---

> **At a Glance** — Distortion-free watermarks (`SynthID-Text`, `Gumbel-max`) preserve exact LLM output distributions, yet their statistical detection power is bounded above by next-token Shannon entropy $`\bar{H}(q)`$—a resource compressed down to **`0.40 nats/tok`** during preference and reasoning post-training. We prove that **`70.6%–81.7%`** of $`30`$-layer `SynthID-Text` watermark loss across $`1\text{B}`$–$`32.8\text{B}`$ models is an avoidable artifact of standard $`\theta = 1`$ KL-regularized alignment, characterize the **contextual entropy frontier** $`\bar{H}^\star(R, B)`$ via a two-scalar convex dual, and compile it into **(1) `Frontier-DPO`** (one merged checkpoint running at **`98.7%–99.0%` native serving speed** while sustaining **`84.0%–95.0%` `GSM8K`**) and **(2) `Bellman-Frontier`** (a training-free **`3.6 µs/context`** TorchScript GPU dual decoder requiring **zero** external reward-model calls).

<p align="center">
  <img src="assets/architecture_sketchnote.png" width="98%" alt="System Overview: Post-Training Entropy Collapse, Frontier-DPO, Bellman-Frontier, and Prompt-Free Provenance"/>
</p>

---

## ⚡ 5-Second Quickstart

Run the self-contained analytical walkthrough, bottleneck profiler, TorchScript GPU/CPU `DualSolve`, 30-layer `SynthID-Text` generation/verification, and `Frontier-DPO` / online `RLVR` $`k_3`$ step out of the box:

```bash
git clone https://github.com/xiaoyulics/entropy-frontier-watermark.git
cd entropy-frontier-watermark
pip install -e .

# 1. Run the 5-part end-to-end interactive demonstration (~4 seconds on CPU or GPU)
python3 scripts/quickstart_demo.py

# 2. Run the theorem unit-test suite (dual optimality, tree mass = 1, 0.9330^M contraction, detectors)
python3 tests/test_entropy_frontier.py

# 3. Reproduce all 11 vector PDF figures directly from the verified 0.5B–32.8B JSON logs
python3 scripts/reproduce_figures.py
```

---

## 1. Why Post-Training Collapses Watermarks

### The $`\theta = 1`$ Alignment Lock-In

For any distortion-free coupling $`\kappa(y \mid x, \Xi)`$ satisfying $`\mathbb{E}_\Xi[\kappa(\cdot \mid x, \Xi)] = q_x`$, per-token log-likelihood-ratio evidence against the wrong-key null $`P_0 = \nu \otimes q`$ obeys the fundamental ceiling (Lemma 2.1):

```math
W(\kappa) \;:=\; D_{\mathrm{KL}}(P_1 \,\|\, P_0) \;=\; \mathbb{E}_X\big[I(\Xi; Y \mid X)\big] \;\le\; \bar{H}(q).
```

Why does standard post-training (`RLHF`, `DPO`, `GRPO`, `ARGS`) collapse $`\bar{H}(q)`$ so aggressively? Minimizing KL divergence $`\bar{B}(q) = \mathbb{E}_X[D_{\mathrm{KL}}(q_X \,\|\, p_X)]`$ subject to expected reward $`\bar{R}(q) \ge R`$ selects the $`\theta = 1`$ exponential tilt $`q_R(y \mid x) \propto p_x(y)^1 e^{\lambda_R r(x,y)}`$. Consequently, for **any two equally rewarded phrasing choices** $`r(x, y_1) = r(x, y_2)`$:

```math
\frac{q_R(y_1 \mid x)}{q_R(y_2 \mid x)} \;=\; \frac{p_x(y_1)}{p_x(y_2)}.
```

Standard alignment suppresses low-reward tokens as intended, yet **locks in $`100\%`$ of arbitrary pretraining frequency skew** among indifferent phrasings—starving $`16`$–$`32`$ token replies of watermark capacity. Meanwhile, existing production workarounds fail along at least one critical axis:

| Mechanism Family | Quotient Coordinates $`(\theta, \mu)`$ | Tied-Reward Odds $`\frac{q(y_1)}{q(y_2)}`$ | Math / Code Margin | Policy Gap $`G_{\mathrm{policy}}`$ | Serving Cost & Speed |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Reference / SFT Base** | $`(1,\, 0)`$ | $`\rho_x := \frac{p_x(y_1)}{p_x(y_2)}`$ | Unaligned | $`0`$ ($`R = \bar{R}(p)`$) | $`1\times`$ model · `100%` (low utility) |
| **2. Standard DPO / RLHF / ARGS** | $`(1,\, \lambda_R)`$ | $`\rho_x`$ *(100% skew)* | $`+\lambda_R g`$ | $`\gt 0`$ ($`B \gt B_{\min}`$) | $`1\times`$ (`100%`); +RM (`8%–14%` ARGS) |
| **3. Contrastive / Proxy-Tuning** | $`(1,\, \alpha\lambda_R)`$ | $`\rho_x`$ *(sharper)* | $`+\alpha\lambda_R g`$ | $`\gt 0`$ (compresses $`\bar{H}`$) | $`2\times`$ fwd passes · `42%–55%` |
| **4. Post-Hoc Temperature ($`T \gt 1`$)** | $`(1/T,\, \lambda_R/T)`$ | $`\rho_x^{1/T}`$ | $`+(\lambda_R/T)g`$ **↓** | Erodes reward $`R`$ | $`1\times`$ · **blunts reasoning accuracy** |
| **5. Green-List Logit Bias (`KGW`)** | Biased ($`\bar{Q} \neq q`$) | Distorted | $`-\delta`$ shift | Breaks $`\mathbb{E}_\Xi[\kappa]=q`$ | Collapses to **`1%` TPR@32** at `32.8B` |
| **6. Best-of-$`k`$ Rejection (`BoN-k`)** | $`\notin \{q_{\theta,\mu}\}`$ | Ordinal rank cliff | Non-Gibbs | `0.13–0.91` nats/tok | $`k\times`$ KV-cache + RM · $`\approx 1/k`$ speed |
| **7. Entropy Frontier (Ours)** | $`(\theta^\star,\, \mu^\star)`$, $`\theta^\star \in (0,1)`$ | $`\rho_x^{\theta^\star}`$ *(flattened)* | $`+\mu^\star g`$ **(intact)** | **`0` (Pareto-optimal)** | **`98.7%–99.0%` native (`Frontier-DPO`)** |

---

### Core Theory in Four Pillars

<p align="center">
  <img src="assets/frontier_overview.png" width="96%" alt="Frontier Geometry, Steep Square-Root Surge, and 1.5B-32.8B GSM8K vs Watermark Detection Pareto"/>
</p>

**1. Two-Scalar Convex Dual Collapse & Square-Root Capacity Surge (Theorem 3.1)**

Maximizing $`\bar{H}(q)`$ over all contextual policies satisfying $`\bar{R}(q) \ge R`$ and $`\bar{B}(q) \le B`$ collapses $`D = |\mathcal{X}|K`$ probabilities via strong duality to **two global shadow prices $`(u, v) \in \mathbb{R}_{\ge 0}^2`$**, selecting the tempered Gibbs law:

```math
q_{\theta^\star, \mu^\star}(y \mid x) \;=\; \frac{p_x(y)^{\theta^\star}\exp\big(\mu^\star r(x,y)\big)}{Z_{\theta^\star, \mu^\star}(x)}, \qquad \theta^\star = \frac{v^\star}{1 + v^\star} \in (0, 1), \quad \mu^\star = \frac{u^\star}{1 + v^\star} \ge 0.
```

Because KL divergence is locally quadratic around $`q_R`$ while entropy rises linearly along reward-neutral prior-flattening directions, the frontier exhibits an **infinite initial slope** $`\bar{H}^\star(R, B) - \bar{H}(q_R) = \Theta\!\big(\sqrt{B - B_{\min}(R)}\big)`$—recovering large watermark capacity from a tiny $`+0.03`$–$`0.08`$ nat KL allowance.

**2. Additive Bottleneck Profiler & Tight $`\big(\frac{2+\sqrt{3}}{4}\big)^M`$ Tournament Crossover (Theorems 3.1(iv) & 3.8)**

Any feasible policy–sampler pair $`(q, \kappa)`$ obeys the exact decomposition:

```math
\bar{H}^\star(R, B) - W(\kappa) \;=\; \underbrace{\big(\bar{H}^\star(R, B) - \bar{H}(q)\big)}_{G_{\mathrm{policy}}(q)\;\text{(outer alignment loss)}} \;+\; \underbrace{\big(\bar{H}(q) - W(\kappa)\big)}_{G_{\mathrm{coupling}}(\kappa)\;\text{(inner sampler loss)}}.
```

Modeling $`M`$-layer `SynthID-Text` as a bounded simplex martingale over pairwise Bhattacharyya impurity $`B_{\mathrm{pair}}(q)`$ proves that every tournament layer contracts inner coupling loss at the tight universal factor $`\rho_{\mathrm{tour}} = \frac{2+\sqrt{3}}{4} \approx 0.9330`$:

```math
G_{\mathrm{coupling}}(\kappa_{\mathrm{SynthID}, M}) \;\le\; 2\left(\frac{2+\sqrt{3}}{4}\right)^{\!M}\mathbb{E}_X\big[B_{\mathrm{pair}}(q_X)\big] \;\le\; (K - 1)\left(\frac{2+\sqrt{3}}{4}\right)^{\!M}.
```

At production depth $`M = 30`$ ($`0.9330^{30} \approx 0.125`$), inner couplings already harvest $`87.8\%`$–$`89.8\%`$ of available token entropy—proving mathematically why **outer policy sharpening ($`G_{\mathrm{policy}}`$) dominates post-training watermark loss**.

**3. Why Reasoning Survives: Selective Action-Multiplicity Ceiling (Theorem 3.5)**

Under expected reward shortfall $`s_x`$, Fano grouping bounds context entropy via $`\tau`$-near-optimal action multiplicity $`m_{\tau,x} = |\{y \in \mathcal{V}_x : r(x,y) \gt r^\star_x - \tau\}|`$ by $`\log m_{\tau,x} + O(s_x/\tau)`$. Unique-answer arithmetic digits and code syntax ($`j_x = 1`$, large reward margin $`g_x`$) stay locked near zero entropy under $`\mu^\star g_x`$, whereas open-ended phrasing steps ($`m_{\tau,x} \ge 2`$) expand toward $`\log m_{\tau,x}`$.

**4. $`2\times 2`$ Covariance-Gram Newton Complexity & Runtime Pinsker Certificate (Theorem 3.7)**

The dual Hessian $`\nabla^2 \Psi(u,v)`$ is an exact $`2\times 2`$ covariance Gram matrix ($`\succ 0`$ whenever $`\log p_x`$ and $`r`$ are non-collinear), enabling $`O(|\mathcal{X}|K)`$-work damped Cramér–Newton convergence in $`\le 14`$ steps with an exact runtime primal guarantee:

```math
\mathbb{E}_{X}\!\big[\|q_{u,v,X} - q^\star_X\|_{\mathrm{TV}}\big] \;\le\; \sqrt{\frac{\Psi(u,v) - \bar{H}^\star(R, B)}{2(1 + v)}}.
```

<details>
<summary><b>📐 View Complete Four-Stage Theoretical Proof-Dependency DAG (Figure 5)</b></summary>
<br/>
<p align="center">
  <img src="assets/proof_dependency_dag.png" width="98%" alt="Four-Stage Theoretical Proof-Dependency DAG"/>
</p>
</details>

---

## 2. Two Reward-Model-Free Production Engines

### Engine A — `Frontier-DPO` & Online `Frontier-RLVR` (Single Merged Checkpoint · `98.7%–99.0%` Native Speed)

Naively raising sequence probabilities $`\pi_{\mathrm{ref}}(y \mid x)^\theta`$ destroys variable-length autoregressive normalization ($`\sum_y \pi_{\mathrm{ref}}(y \mid x)^\theta \neq 1`$), re-introducing intractable sequence partition functions and severe verbosity inflation. **Theorem 3.3** resolves this by defining the **step-normalized tempered Markov reference**:

```math
\tilde{\pi}_{\mathrm{ref},\theta}^{\mathrm{tok}}(y_t \mid h_t) \;:=\; \frac{\pi_{\mathrm{ref}}(y_t \mid h_t)^\theta}{z_{\theta,t}(h_t)}, \qquad z_{\theta,t}(h_t) \;:=\; \sum_{v \in \mathcal{V}} \pi_{\mathrm{ref}}(v \mid h_t)^\theta.
```

- **Exact Unit Tree Mass**: $`\sum_{y} \tilde{\pi}_{\mathrm{ref},\theta}^{\mathrm{tok}}(y \mid x) = 1`$ across arbitrary variable-length stopping times—eliminating length drift!
- **Partition-Canceling `Frontier-DPO`**: Substituting $`\tilde{\pi}_{\mathrm{ref},\theta}^{\mathrm{tok}}`$ for $`\pi_{\mathrm{ref}}`$ inside DPO cancels sequence partitions into **one standard merged checkpoint** with zero extra inference parameters or KV-cache overhead.
- **Unbiased Nonnegative Online `RLVR / GRPO` $`k_3`$ Penalty (Proposition C.1)**: Replacing $`\pi_{\mathrm{ref}}`$ in the token ratio $`\tilde{\rho}_t = \tilde{\pi}_{\mathrm{ref},\theta}^{\mathrm{tok}} / \pi_\phi`$ makes $`\psi(\tilde{\rho}_t) = \tilde{\rho}_t - 1 - \log\tilde{\rho}_t \ge 0`$ pointwise nonnegative and unbiased for $`\nabla_\phi[\theta D_{\mathrm{KL}}(\pi_\phi \| \pi_{\mathrm{ref}}) - (1-\theta)H(\pi_\phi)]`$.

### Engine B — `Bellman-Frontier` Decoding (Training-Free Frozen Weights · `3.6 µs/context` GPU Kernel)

When model weights are frozen, `Bellman-Frontier` extracts implicit token-level Bellman advantages $`\widehat{A}_t(v) = \ell_{\mathrm{align},t}(v) - \ell_{\mathrm{ref},t}(v)`$ directly from aligned and reference logits—requiring **zero external reward-model calls**—and solves the $`2\times 2`$ dual per context in **`3.61 µs`** via our TorchScript-compiled `fused_newton_frontier_jit` kernel (**`738.5×` faster** than CPU `SciPy`, TV error $`\le 2.1 \times 10^{-8}`$).

---

## 3. Multi-Scale `0.5B–32.8B` Empirical Findings

We evaluate nine open-weight checkpoint pairs across **four model ecosystems** (`OLMo-2 1B/7B/32B`, `Qwen2.5 0.5B/1.5B/7B/32B`, `Meta-Llama-3.1 8B`, and `Gemma-2 27B`) using prompt-free $`4`$-gram deduplicated `SynthID-Text` ($`M=30`$) and `Gumbel-max` detectors with exact finite-sample Type-I FPR control.

<p align="center">
  <img src="assets/fleet_audit_roofline.png" width="96%" alt="1B-32.8B Fleet Entropy Collapse, Policy-Gap Share, and Native Serving Speed Roofline"/>
</p>

### 3.1 Cross-Scale Fleet Bottleneck Audit (`14,000` Real Dialogue Contexts)

| Model Checkpoint & Scale | Deployed Entropy $`\bar{H}(q)`$ | Frontier Ceiling $`\bar{H}^\star`$ (`+0.06` KL) | `SynthID-30` Evidence $`W(\kappa)`$ | Inner Coupling Gap $`G_{\mathrm{coupling}}`$ | **Outer Policy-Gap Share** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `OLMo-2-1B-DPO` (`1.0B`) | `1.000` nats | `1.293` nats | `0.879` nats | `0.122` nats | **`70.6%`** |
| `OLMo-2-32B-DPO` (`32.2B`, 1-stage) | `0.824` nats | `1.076` nats | `0.732` nats | `0.092` nats | **`73.2%`** |
| `OLMo-2-7B-DPO` (`7.3B`) | `0.665` nats | `0.886` nats | `0.595` nats | `0.071` nats | **`75.8%`** |
| `Qwen2.5-32B-Instruct` (`32.8B`) | `0.579` nats | `0.752` nats | `0.517` nats | `0.062` nats | **`73.6%`** |
| `Qwen2.5-7B-Instruct` (`7.6B`) | `0.528` nats | `0.681` nats | `0.470` nats | `0.058` nats | **`72.5%`** |
| `Meta-Llama-3.1-8B-Instruct` (`8.0B`) | `0.473` nats | `0.603` nats | `0.420` nats | `0.053` nats | **`71.2%`** |
| `Gemma-2-27B-IT` (`27.2B`, multi-stage) | **`0.404` nats** | `0.589` nats | `0.363` nats | `0.041` nats | **`81.7%`** |

### 3.2 Single-Checkpoint `Frontier-DPO` & Selective Reasoning Microscope (`1.5B` → `7.6B` → `32.8B`)

<p align="center">
  <img src="assets/robustness_math_microscope.png" width="96%" alt="Short-Text Detection Curves and 7.6B/32.8B Selective GSM8K Reasoning Token Microscope"/>
</p>

| Scale & Mechanism (`Qwen2.5` Family) | Serving Speed (% Native) | Chat Entropy $`\bar{H}`$ | `GSM8K` Exact-Match | Digit / Phrasing Entropy ($`H_{\mathrm{dig}} / H_{\mathrm{phr}}`$) | `SynthID-30` TPR@16 (1% FPR) | `SynthID-30` TPR@32 (1% FPR) | `Gumbel-Max` TPR@32 (1% FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7.6B` Standard DPO ($`\theta = 1.0`$) | `100%` | `0.594` | `85.0%` | `0.039 / 0.193` | `10.6%` | `29.4%` | `36.3%` |
| `7.6B` + Green-List ($`\delta = 2.0`$, biased) | `99.1%` | `0.576` | `82.0%` | `0.045 / 0.190` | `3.8%` | `9.4%` | — |
| `7.6B` + Naive Temp. ($`T = 1.40`$) | `100%` | `0.910` | `80.0%` ↓ | `0.067 / 0.314` | `27.5%` | `68.8%` | `69.4%` |
| **`7.6B` Frontier-DPO ($`\theta = 0.65`$)** | **`98.7%`** | **`0.690`** | **`82.0%`** | **`0.051 / 0.217`** | **`16.3%`** | **`47.5%`** | **`53.8%`** |
| **`7.6B` Co-Scaled F-DPO ($`\theta = 0.55`$)** | **`98.7%`** | **`0.842`** | **`84.0%`** | **`0.070 / 0.305`** | **`25.6%`** | **`60.6%`** | **`71.9%`** |
| `32.8B` Standard DPO ($`\theta = 1.0`$) | `100%` | `0.513` | `93.3%` | `0.051 / 0.266` | `11.5%` | `26.0%` | `32.3%` |
| `32.8B` + Green-List ($`\delta = 2.0`$, biased) | `99.2%` | `0.532` | `96.7%` | `0.045 / 0.253` | `0.0%` | `1.0%` | — |
| `32.8B` + Naive Temp. ($`T = 1.40`$, $`-0.43^\ast`$ RM1) | `100%` | `0.795` | `93.3%` | `0.073 / 0.412` | `31.3%` | `58.3%` | `57.3%` |
| **`32.8B` Frontier-DPO ($`\theta = 0.65`$)** | **`99.0%`** | **`0.649`** | **`93.3%`** | **`0.070 / 0.375`** | **`21.9%`** | **`53.1%` (2.0×)** | **`42.7%`** |
| **`32.8B` Co-Scaled F-DPO ($`\theta = 0.55`$)** | **`99.0%`** | **`0.752`** | **`95.0%`** | **`0.084 / 0.434`** | **`25.0%`** | **`62.5%` (2.4×)** | **`62.5%`** |

> [!TIP]
> **Single-24GB-GPU `32.8B` Post-Training Engineering (`experiments/run_27b_32b_suite.py`)**: By precomputing step-normalized tempered reference log-probs $`\log \tilde{\pi}_{\mathrm{ref},\theta}^{\mathrm{tok}}`$ in one streaming pass, unloading $`\pi_{\mathrm{ref}}`$ from VRAM, and applying 32-token checkpointed `lm_head` slicing (`checkpointed_chunk_logprobs`) with 4-bit NF4 `QLoRA`, full `Qwen2.5-32B` `Frontier-DPO` trains cleanly inside **`19.1–21.1 GiB`** on a single NVIDIA L4 GPU.

---

## 4. Python API & Reproducibility Suite

### Minimal Python Usage (`entropy_frontier`)

```python
import torch
from entropy_frontier import (
    bellman_frontier_step,
    detect_watermarks_prompt_free,
    frontier_dpo_loss,
    online_rlvr_k3_penalty,
    profile_policy_and_coupling_gaps,
    tempered_markov_logprobs_from_logits,
)

# --- A. Training-Free Bellman-Frontier Decoding + 30-Layer SynthID-Text ---
secret_key = 20261215
prefix_3gram = torch.tensor([[101, 2054, 2003]], dtype=torch.int64)
next_tok, info = bellman_frontier_step(
    ref_logits, align_logits, prefix_3gram,
    secret=secret_key, delta_b=0.06, top_k=32, sampler="synthid", n_layers=30,
)

# --- B. Prompt-Free Black-Box 4-Gram Watermark Verification ---
verdict = detect_watermarks_prompt_free(generated_token_ids, secret=secret_key)
print(f"Unique 4-grams: {verdict['n_unique']} | SynthID p-value: {verdict['synthid_pval']:.2e}")

# --- C. Single-Checkpoint Frontier-DPO & Online RLVR/GRPO k_3 Regularizer ---
ref_chosen_tilde, _   = tempered_markov_logprobs_from_logits(ref_logits_ch, chosen_ids, theta=0.55)
ref_rejected_tilde, _ = tempered_markov_logprobs_from_logits(ref_logits_rj, rejected_ids, theta=0.55)
loss, stats = frontier_dpo_loss(
    policy_chosen_logps.sum(-1), policy_rejected_logps.sum(-1),
    ref_chosen_tilde.sum(-1),    ref_rejected_tilde.sum(-1),
    beta=0.10,
)
k3_reg = online_rlvr_k3_penalty(policy_chosen_logps, ref_chosen_tilde)  # >= 0 pointwise & unbiased
```

### Reproducing All Verifications, Benchmarks, Figures & GPU Suites

```bash
# 1. Verify all Stage 2/3 theorems numerically in FP64 & BF16 (dual optimality, tree mass=1, Fano ceiling)
python3 scripts/verify_theorems.py --json-out results/theorem_verification.json

# 2. Microbenchmark TorchScript 2x2 Cramér–Newton DualSolve vs. CPU SciPy across |X| in {1..4096}
python3 scripts/benchmark_dual_solver.py --top-k 32

# 3. Regenerate all 11 vector PDF figures (Figures 1, 3, 4 + 8 Appendix figures) into figures/
python3 scripts/reproduce_figures.py

# 4. Run full GPU LLM experiment suites (requires `pip install -e ".[llm]"` on 24GB+ NVIDIA L4/A100/H100)
python3 experiments/run_1b_1p5b_suite.py       # 0.5B–1.5B audit, roofline & Qwen2.5-1.5B Frontier-DPO
python3 experiments/run_7b_8b_suite.py         # 7B–8B audit (OLMo-2, Qwen2.5, Llama-3.1) & 7.6B Frontier-DPO
python3 experiments/run_27b_32b_suite.py       # 27B–32.8B audit (Gemma-2-27B, Qwen2.5-32B, OLMo-2-32B) & 32.8B QLoRA
python3 experiments/run_onpolicy_7b_ablation.py # On-policy 7.6B preference pairs & theta sensitivity sweep
```

### Repository Structure

```text
entropy-frontier-watermark/
├── assets/                          # Vector SVG banner & 240-DPI showcase plots
├── src/entropy_frontier/            # Core installable Python package
│   ├── solver.py                    # TorchScript 2x2 Cramér–Newton DualSolve & Pinsker TV certificate
│   ├── watermark.py                 # 64-bit SplitMix PRF, SynthID-Text (M=30), Gumbel-max & 4-gram detectors
│   ├── profiler.py                  # Policy Gap vs. Coupling Gap Profiler & ((2+sqrt(3))/4)^M bounds
│   ├── frontier_dpo.py              # Step-normalized Markov prior, Frontier-DPO, 32-tok slicing & RLVR k_3
│   └── bellman_decoding.py          # Training-free Bellman-Frontier autoregressive step
├── scripts/                         # Fast CPU/GPU demos, theorem verifiers & figure reproduction
│   ├── quickstart_demo.py           # 5-second end-to-end walkthrough
│   ├── verify_theorems.py           # Machine-precision numerical theorem falsification suite
│   ├── benchmark_dual_solver.py     # TorchScript DualSolve vs. SciPy microbenchmark
│   └── reproduce_figures.py         # One-command reproduction of all 11 vector PDF figures
├── experiments/                     # Multi-scale 0.5B–32.8B HuggingFace / QLoRA GPU suites
├── results/                         # Verified empirical evaluation logs (0.5B–32.8B)
└── tests/test_entropy_frontier.py   # Automated unit test suite
```

---

## 5. Deployment Guide & Physical Boundaries

- **When to deploy `Frontier-DPO` (Recommended Default)**: Whenever post-training or lightweight LoRA/QLoRA adaptation is available. Merges into **one standard checkpoint** running at `98.7%–99.0%` native throughput ($`1\times`$ VRAM, compatible out of the box with `vLLM`, `FlashAttention`, `PagedAttention`, and speculative decoding); start with conservative $`\theta \in [0.60, 0.70]`$ (`Quality-First`) or $`\theta \in [0.50, 0.55]`$ (`Short-Text Provenance`).
- **When to deploy `Bellman-Frontier`**: When auditing third-party models or serving strictly frozen weights where base/reference logits (or a shared base + LoRA adapter) are accessible without retraining (`3.6 µs/ctx` dual overhead, zero external RM calls).
- **Information-Theoretic Boundaries**:
  1. *Purely deterministic steps ($`j_x = 1`$ throughout)*: If every token of a narrow output (e.g., bare JSON numbers or deterministic arithmetic) admits a single valid continuation, any reward-preserving policy satisfies $`\bar{H}(q) \approx 0`$, so distortion-free detection fundamentally requires $`\Omega(1/\bar{H})`$ tokens (Proposition C.3).
  2. *Reusable finite discrete secret without PRF assumptions*: A truly static $`b`$-bit secret reused across unbounded text without computational pseudorandomness is bounded globally by $`b \log 2`$ nats (Table 10, Proposition C.2).
  3. *Whole-sentence neural paraphrasing*: Expanding token-level phrasing entropy boosts survival under $`10\%`$–$`30\%`$ token edits, while full generative rewriting motivates semantic-quotient couplings on top of frontier-trained checkpoints.

---

## Citation

If you find our theoretical framework, GPU dual solver, or empirical findings useful, please cite:

```bibtex
@article{gao2026entropyfrontier,
  title   = {Watermarking Post-Trained Language Models on the Entropy Frontier},
  author  = {Gao, Zheng and Li, Xiaoyu and Xu, Feng and Li, Xun and Jiang, Jiaojiao and Sui, Yulei and Xing, Zhenchang},
  journal = {arXiv preprint arXiv:2612.22262},
  year    = {2026},
  eprint  = {2612.22262},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url     = {https://arxiv.org/abs/2612.22262},
  note    = {Zheng Gao and Xiaoyu Li contributed equally}
}
```

## License

Released under the [MIT License](LICENSE).
