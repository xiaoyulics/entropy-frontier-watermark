#!/usr/bin/env python3
"""Microbenchmark: TorchScript Fused 2x2 Cramér–Newton DualSolve vs. CPU SciPy Solver.

Benchmarks per-context latency (microseconds/context) and maximum primal total-variation
discrepancy across batch sizes |X| in {1, 16, 64, 256, 1024, 4096}.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.optimize as sp_opt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from entropy_frontier import fused_newton_frontier_jit


def scipy_dual_reference_single(log_p_row: np.ndarray, r_row: np.ndarray, tr: float, tb: float) -> np.ndarray:
    """Reference CPU SciPy L-BFGS-B solver on the two-scalar convex dual Psi(u, v)."""
    def obj(uv: np.ndarray):
        u, v = float(uv[0]), float(uv[1])
        s = 1.0 + v
        sc = (v / s) * log_p_row + (u / s) * r_row
        m_max = np.max(sc)
        exp_s = np.exp(sc - m_max)
        z = np.sum(exp_s)
        q = exp_s / z
        lz = m_max + np.log(z)
        lq = sc - lz
        psi = s * lz - u * tr + v * tb
        gu = float(np.sum(q * r_row) - tr)
        gv = float(tb - np.sum(q * (lq - log_p_row)))
        return psi, np.array([gu, gv], dtype=np.float64)

    res = sp_opt.minimize(obj, x0=np.array([1.5, 1.0]), jac=True, method="L-BFGS-B", bounds=[(0.0, None), (1e-9, None)], options={"ftol": 1e-14, "gtol": 1e-12})
    u, v = float(res.x[0]), float(res.x[1])
    sc = (v / (1.0 + v)) * log_p_row + (u / (1.0 + v)) * r_row
    sc -= np.max(sc)
    q = np.exp(sc)
    return q / np.sum(q)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TorchScript GPU/CPU DualSolve vs. SciPy")
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}) | Candidate Slice K = {args.top_k}")
    print("-" * 78)
    print(f"{'Batch |X|':>10} | {'JIT DualSolve (us/ctx)':>23} | {'SciPy CPU (us/ctx)':>19} | {'Speedup':>9} | {'Max TV Diff':>12}")
    print("-" * 78)

    # Warmup JIT compilation
    lp_w = torch.log_softmax(torch.randn(16, args.top_k, device=device, dtype=torch.float64), dim=-1)
    rv_w = torch.randn(16, args.top_k, device=device, dtype=torch.float64)
    q_w = torch.softmax(lp_w + 1.6 * rv_w, dim=-1)
    tr_w = (q_w * rv_w).sum(-1)
    tb_w = (q_w * (torch.log(q_w) - lp_w)).sum(-1) + 0.06
    for _ in range(5):
        fused_newton_frontier_jit(lp_w, rv_w, tr_w, tb_w)
    if device == "cuda":
        torch.cuda.synchronize()

    for bsz in [1, 16, 64, 256, 1024, 4096]:
        lp = torch.log_softmax(torch.randn(bsz, args.top_k, device=device, dtype=torch.float64) * 1.8, dim=-1)
        rv = torch.randn(bsz, args.top_k, device=device, dtype=torch.float64)
        qd = torch.softmax(lp + 1.8 * rv, dim=-1)
        tr = (qd * rv).sum(-1)
        tb = (qd * (torch.log(qd) - lp)).sum(-1) + 0.06

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            q_jit, _, _ = fused_newton_frontier_jit(lp, rv, tr, tb)
        if device == "cuda":
            torch.cuda.synchronize()
        jit_us = (time.perf_counter() - t0) * 1e6 / (args.repeats * bsz)

        # Compare against SciPy on up to 64 contexts
        n_check = min(bsz, 64)
        lp_np = lp[:n_check].detach().cpu().numpy()
        rv_np = rv[:n_check].detach().cpu().numpy()
        tr_np = tr[:n_check].detach().cpu().numpy()
        tb_np = tb[:n_check].detach().cpu().numpy()
        t1 = time.perf_counter()
        q_sp = np.stack([scipy_dual_reference_single(lp_np[i], rv_np[i], float(tr_np[i]), float(tb_np[i])) for i in range(n_check)])
        sp_us = (time.perf_counter() - t1) * 1e6 / n_check

        tv_diff = 0.5 * np.max(np.sum(np.abs(q_jit[:n_check].detach().cpu().numpy() - q_sp), axis=-1))
        print(f"{bsz:10d} | {jit_us:23.2f} | {sp_us:19.1f} | {sp_us / max(jit_us, 1e-6):8.1f}x | {tv_diff:12.2e}")
    print("-" * 78)


if __name__ == "__main__":
    main()
