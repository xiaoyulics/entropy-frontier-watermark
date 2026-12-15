#!/usr/bin/env python3
"""TorchScript-Compiled Fused Batched GPU Newton Dual Solver (Zero Inner Loops)."""
from __future__ import annotations

from typing import Tuple
import torch


@torch.jit.script
def fused_newton_frontier_jit(
    log_p: torch.Tensor,     # [B, K]
    r: torch.Tensor,         # [B, K]
    target_r: torch.Tensor,  # [B]
    target_b: torch.Tensor,  # [B]
    n_bisect: int = 34,
    n_newton: int = 14,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lp = log_p.to(torch.float64)
    rv = r.to(torch.float64)
    tr = target_r.to(torch.float64)
    tb = target_b.to(torch.float64)
    bsz = lp.shape[0]

    # Single fused [2*B, K] pass for both lam_r (base=lp) and eta_r (base=0)
    base2 = torch.cat([lp, torch.zeros_like(lp)], dim=0)
    rv2 = torch.cat([rv, rv], dim=0)
    tr2 = torch.cat([tr, tr], dim=0)
    lp2 = torch.cat([lp, lp], dim=0)

    q0 = torch.softmax(base2, dim=-1)
    r0 = (q0 * rv2).sum(dim=-1)
    need = tr2 > (r0 + 1e-12)
    lo = torch.zeros(2 * bsz, dtype=torch.float64, device=lp.device)
    hi = torch.full((2 * bsz,), 32.0, dtype=torch.float64, device=lp.device)
    for _ in range(4):
        q_hi = torch.softmax(base2 + hi.unsqueeze(-1) * rv2, dim=-1)
        r_hi = (q_hi * rv2).sum(dim=-1)
        hi = torch.where((r_hi < tr2) & need & (hi < 1e5), hi * 4.0, hi)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        q_m = torch.softmax(base2 + mid.unsqueeze(-1) * rv2, dim=-1)
        r_m = (q_m * rv2).sum(dim=-1)
        lo = torch.where(r_m < tr2, mid, lo)
        hi = torch.where(r_m >= tr2, mid, hi)
    lam2 = torch.where(need, 0.5 * (lo + hi), torch.zeros_like(lo))
    sc2 = base2 + lam2.unsqueeze(-1) * rv2
    lq2 = sc2 - torch.logsumexp(sc2, dim=-1, keepdim=True)
    qo2 = torch.exp(lq2)
    bo2 = (qo2 * (lq2 - lp2)).sum(dim=-1)

    lam_r, eta_r = lam2[:bsz], lam2[bsz:]
    q_edge, q_sat = qo2[:bsz], qo2[bsz:]
    b_min, b_sat = bo2[:bsz], bo2[bsz:]

    is_edge = tb <= (b_min + 1e-10)
    is_sat = (~is_edge) & (tb >= (b_sat - 1e-10))

    frac = ((tb - b_min) / (b_sat - b_min).clamp_min(1e-11)).clamp(1e-6, 1.0 - 1e-6)
    th0 = (1.0 - torch.sqrt(frac)).clamp(1e-3, 1.0 - 1e-3)
    v = th0 / (1.0 - th0)
    u = (((1.0 - th0) * eta_r + th0 * lam_r) * (1.0 + v)).clamp_min(0.0)

    # Zero-inner-loop 6-point broadcasted line search (0.0 stay + 5 steps)
    alphas = torch.tensor([0.0, 1.0, 0.5, 0.25, 0.1, 0.02], dtype=torch.float64, device=lp.device)
    lp_b1k = lp.unsqueeze(1)
    rv_b1k = rv.unsqueeze(1)
    tr_b1 = tr.unsqueeze(1)
    tb_b1 = tb.unsqueeze(1)

    for _ in range(n_newton):
        s = 1.0 + v
        th = v / s
        m = u / s
        sc = th.unsqueeze(-1) * lp + m.unsqueeze(-1) * rv
        lz = torch.logsumexp(sc, dim=-1)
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
        huu = huu_r + reg
        hvv = hvv_r + reg
        det = (huu * hvv - huv * huv).clamp_min(1e-26)
        du_f = -(hvv * gu - huv * gv) / det
        dv_f = -(-huv * gu + huu * gv) / det

        at_u0 = (u <= 1e-13) & (gu > 0)
        du = torch.where(at_u0, -u, du_f)
        dv = torch.where(at_u0, -gv / hvv, dv_f)

        max_a = torch.ones_like(v)
        max_a = torch.where(dv < -1e-15, torch.minimum(max_a, 0.95 * v / (-dv).clamp_min(1e-15)), max_a)
        sa = max_a.unsqueeze(1) * alphas.unsqueeze(0)  # [B, 6]
        un = (u.unsqueeze(1) + sa * du.unsqueeze(1)).clamp_min(0.0)
        vn = (v.unsqueeze(1) + sa * dv.unsqueeze(1)).clamp_min(1e-12)
        sn = 1.0 + vn
        sc_n = (vn / sn).unsqueeze(-1) * lp_b1k + (un / sn).unsqueeze(-1) * rv_b1k
        gn = sn * torch.logsumexp(sc_n, dim=-1) - un * tr_b1 + vn * tb_b1
        best_idx = torch.argmin(gn, dim=-1, keepdim=True)
        u = torch.gather(un, 1, best_idx).squeeze(1)
        v = torch.gather(vn, 1, best_idx).squeeze(1)

    th = v / (1.0 + v)
    m = u / (1.0 + v)
    q_int = torch.softmax(th.unsqueeze(-1) * lp + m.unsqueeze(-1) * rv, dim=-1)
    q_out = torch.where(is_edge.unsqueeze(-1), q_edge, torch.where(is_sat.unsqueeze(-1), q_sat, q_int))
    th_out = torch.where(is_edge, torch.ones_like(th), torch.where(is_sat, torch.zeros_like(th), th))
    m_out = torch.where(is_edge, lam_r, torch.where(is_sat, eta_r, m))
    return q_out, th_out, m_out


if __name__ == "__main__":
    torch.manual_seed(42)
    lp = torch.log_softmax(torch.randn(128, 16, dtype=torch.float64) * 2.0, dim=-1)
    rv = torch.randn(128, 16, dtype=torch.float64)
    q_dpo = torch.softmax(lp + 1.5 * rv, dim=-1)
    tr = (q_dpo * rv).sum(-1)
    tb = (q_dpo * (torch.log(q_dpo) - lp)).sum(-1) + 0.08
    q_out, th, mu = fused_newton_frontier_jit(lp, rv, tr, tb)
    r_err = torch.clamp(tr - (q_out * rv).sum(-1), min=0.0).max().item()
    b_err = torch.clamp((q_out * (torch.log(q_out) - lp)).sum(-1) - tb, min=0.0).max().item()
    print(f"JIT Fused Newton OK! max R shortfall={r_err:.2e}, max B excess={b_err:.2e}")
