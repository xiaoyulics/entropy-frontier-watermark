"""Entropy Frontier Watermarking for Post-Trained Language Models.

Official package implementing:
  - TorchScript-compiled 2x2 Cramér–Newton GPU DualSolve (`fused_newton_frontier_jit`)
  - Exact multi-context dual solver & Pinsker primal TV certificates (`solve_global_frontier_dual`)
  - Policy Gap vs. Coupling Gap Fleet Profiler (`profile_policy_and_coupling_gaps`)
  - Single-checkpoint `Frontier-DPO` & online `Frontier-RLVR` k_3 regularizer
  - Training-free `Bellman-Frontier` decoding
  - Bit-exact 64-bit SplitMix 4-gram `SynthID-Text` (M=30) & `Gumbel-max` samplers and detectors
"""
from .bellman_decoding import bellman_frontier_step
from .frontier_dpo import (
    checkpointed_chunk_logprobs,
    frontier_dpo_loss,
    online_rlvr_k3_penalty,
    tempered_markov_logprobs_from_logits,
)
from .profiler import (
    TOURNAMENT_CONTRACTION_RATE,
    estimate_synthid_evidence_nats,
    pairwise_bhattacharyya_impurity,
    profile_policy_and_coupling_gaps,
)
from .solver import (
    fused_newton_frontier_jit,
    solve_global_frontier_dual,
    tempered_gibbs_policy,
)
from .watermark import (
    corrupt_tokens_adversarial,
    detect_watermarks_prompt_free,
    prf_uniform_ngram,
    sample_gumbel_max_topk,
    sample_synthid_tournament_topk,
)

__version__ = "1.0.0"

__all__ = [
    "TOURNAMENT_CONTRACTION_RATE",
    "bellman_frontier_step",
    "checkpointed_chunk_logprobs",
    "corrupt_tokens_adversarial",
    "detect_watermarks_prompt_free",
    "estimate_synthid_evidence_nats",
    "frontier_dpo_loss",
    "fused_newton_frontier_jit",
    "online_rlvr_k3_penalty",
    "pairwise_bhattacharyya_impurity",
    "prf_uniform_ngram",
    "profile_policy_and_coupling_gaps",
    "sample_gumbel_max_topk",
    "sample_synthid_tournament_topk",
    "solve_global_frontier_dual",
    "tempered_gibbs_policy",
    "tempered_markov_logprobs_from_logits",
]
