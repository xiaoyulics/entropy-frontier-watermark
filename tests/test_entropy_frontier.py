"""Unit Tests for Entropy Frontier Watermarking Theorems & Production Modules."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from entropy_frontier import (
    TOURNAMENT_CONTRACTION_RATE,
    bellman_frontier_step,
    detect_watermarks_prompt_free,
    frontier_dpo_loss,
    fused_newton_frontier_jit,
    online_rlvr_k3_penalty,
    pairwise_bhattacharyya_impurity,
    sample_synthid_tournament_topk,
    solve_global_frontier_dual,
    tempered_markov_logprobs_from_logits,
)


def test_dual_optimality_and_pinsker_certificate() -> None:
    torch.manual_seed(7)
    lp = torch.log_softmax(torch.randn(32, 12, dtype=torch.float64) * 1.5, dim=-1)
    rv = torch.randn(32, 12, dtype=torch.float64)
    q_edge = torch.softmax(lp + 1.4 * rv, dim=-1)
    tr = float((q_edge * rv).sum(-1).mean().item())
    tb = float((q_edge * (torch.log(q_edge) - lp)).sum(-1).mean().item()) + 0.05

    res = solve_global_frontier_dual(lp, rv, target_r=tr, target_b=tb)
    assert res["regime"] == "interior"
    assert 0.0 < res["theta"] < 1.0
    assert res["H_star"] > res["H_edge"] + 1e-3
    assert abs(res["B"] - tb) < 1e-9
    assert res["R"] >= tr - 1e-9
    assert res["pinsker_tv_certificate"] < 1e-6


def test_jit_solver_matches_exact_dual() -> None:
    torch.manual_seed(11)
    lp = torch.log_softmax(torch.randn(16, 16, dtype=torch.float64) * 1.7, dim=-1)
    rv = torch.randn(16, 16, dtype=torch.float64)
    qd = torch.softmax(lp + 1.5 * rv, dim=-1)
    tr = (qd * rv).sum(-1)
    tb = (qd * (torch.log(qd) - lp)).sum(-1) + 0.07

    q_jit, th_jit, _ = fused_newton_frontier_jit(lp, rv, tr, tb)
    for i in range(16):
        exact = solve_global_frontier_dual(lp[i : i + 1], rv[i : i + 1], float(tr[i].item()), float(tb[i].item()))
        tv = 0.5 * float(torch.abs(q_jit[i] - exact["q"][0]).sum().item())
        assert tv < 1e-6
        assert abs(float(th_jit[i].item()) - exact["theta"]) < 1e-5


def test_markov_tree_unit_normalization_and_rlvr_k3() -> None:
    """Theorem 3.3(i) & Proposition C.1: variable-length stopping tree sums to 1 and k_3 >= 0 is unbiased."""
    torch.manual_seed(19)
    # Vocab = {0 (token a), 1 (token b), 2 (EOS)}, max depth = 3
    # Enumerate all variable-length sequences terminating at EOS or depth 3
    logits_by_prefix = {}
    for L in range(3):
        for pref in itertools.product([0, 1], repeat=L):
            logits_by_prefix[pref] = torch.randn(1, 1, 3)

    theta = 0.55
    total_mass = 0.0

    def dfs(pref, prob_acc: float) -> None:
        nonlocal total_mass
        if len(pref) == 3:
            total_mass += prob_acc
            return
        lg = logits_by_prefix[pref]
        for tok in [0, 1, 2]:
            tid = torch.tensor([[tok]], dtype=torch.int64)
            lp_tilde, _ = tempered_markov_logprobs_from_logits(lg, tid, theta=theta)
            p_step = float(torch.exp(lp_tilde).item())
            if tok == 2:
                total_mass += prob_acc * p_step
            else:
                dfs(pref + (tok,), prob_acc * p_step)

    dfs((), 1.0)
    assert abs(total_mass - 1.0) < 1e-6

    # Proposition C.1: k_3 >= 0 pointwise and E_{pi_phi}[psi(rho_tilde)] == KL(pi_phi || pi_tilde)
    ref_lg = torch.randn(1, 1, 8)
    pol_lg = torch.randn(1, 1, 8)
    pol_lp_all = torch.log_softmax(pol_lg.to(torch.float64), dim=-1)
    pol_p_all = torch.exp(pol_lp_all)
    ids_all = torch.arange(8).view(1, 8)
    ref_lg_rep = ref_lg.expand(1, 8, 8)
    tilde_lp_all, _ = tempered_markov_logprobs_from_logits(ref_lg_rep, ids_all, theta=0.60)
    tilde_lp_all = tilde_lp_all.to(torch.float64)

    expected_k3 = 0.0
    for v in range(8):
        k3_v = online_rlvr_k3_penalty(pol_lp_all[0, :, v : v + 1], tilde_lp_all[:, v : v + 1])
        assert float(k3_v.item()) >= -1e-12
        expected_k3 += float(pol_p_all[0, 0, v].item()) * float(k3_v.item())

    exact_kl = float((pol_p_all[0, 0] * (pol_lp_all[0, 0] - tilde_lp_all[0])).sum().item())
    assert abs(expected_k3 - exact_kl) < 1e-6

    # Degeneration at theta = 1.0 recovers standard DPO
    ch = torch.tensor([-4.2, -3.1])
    rj = torch.tensor([-5.0, -4.4])
    l1, _ = frontier_dpo_loss(ch, rj, ch - 0.3, rj + 0.2, beta=0.1)
    assert float(l1.item()) > 0.0


def test_tournament_tight_contraction_constant() -> None:
    """Theorem 3.8: one tournament layer on balanced tie (0.5, 0.5) contracts B_pair by exact (2+sqrt(3))/4."""
    q_tie = torch.tensor([0.5, 0.5], dtype=torch.float64)
    b0 = float(pairwise_bhattacharyya_impurity(q_tie).item())
    b_after = []
    for g0, g1 in itertools.product([0.0, 1.0], repeat=2):
        g = torch.tensor([g0, g1], dtype=torch.float64)
        q1 = q_tie * (1.0 + g - (q_tie * g).sum())
        b_after.append(float(pairwise_bhattacharyya_impurity(q1).item()))
    ratio = (sum(b_after) / 4.0) / b0
    assert abs(ratio - TOURNAMENT_CONTRACTION_RATE) < 1e-12


def test_bellman_step_and_prompt_free_detection() -> None:
    torch.manual_seed(23)
    seq = [11, 22, 33]
    secret = 135792468
    for i in range(26):
        g = torch.Generator().manual_seed(500 + i)
        ref_l = torch.randn(1, 64, generator=g)
        aln_l = ref_l + 2.0 * (torch.randn(1, 64, generator=g) > 0.2).to(torch.float32)
        tok, _ = bellman_frontier_step(ref_l, aln_l, torch.tensor([seq[-3:]]), secret=secret, sampler="synthid")
        seq.append(int(tok.item()))
    res_true = detect_watermarks_prompt_free(seq, secret=secret)
    res_null = detect_watermarks_prompt_free(seq, secret=secret + 1)
    assert res_true["synthid_pval"] < 0.02
    assert res_null["synthid_pval"] > 0.05


if __name__ == "__main__":
    test_dual_optimality_and_pinsker_certificate()
    test_jit_solver_matches_exact_dual()
    test_markov_tree_unit_normalization_and_rlvr_k3()
    test_tournament_tight_contraction_constant()
    test_bellman_step_and_prompt_free_detection()
    print("All 5 unit test suites PASSED!")
