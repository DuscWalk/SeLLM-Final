"""Fused one-token update and readout (out of place by default; inference only)."""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(
    Q,
    K,
    V,
    G,
    B,
    S,
    Y,
    Next,
    DK: tl.constexpr,
    DV: tl.constexpr,
    TK: tl.constexpr,
    TV: tl.constexpr,
    DELTA: tl.constexpr,
):
    # One program owns TV value rows, including their full dot products.
    # Thus a state element is read once and there are no inter-tile reductions.
    bh = tl.program_id(0)
    cols = tl.arange(0, TK)
    rows = tl.program_id(1) * TV + tl.arange(0, TV)
    ij = (bh * DV + rows[:, None]) * DK + cols[None, :]
    mask = (cols[None, :] < DK) & (rows[:, None] < DV)
    s = tl.load(S + ij, mask, 0.0).to(tl.float32)
    key = tl.load(K + bh * DK + cols, cols < DK, 0.0).to(tl.float32)
    q = tl.load(Q + bh * DK + cols, cols < DK, 0.0).to(tl.float32)
    val = tl.load(V + bh * DV + rows, rows < DV, 0.0).to(tl.float32)
    beta = tl.load(B + bh).to(tl.float32)
    u = s * tl.exp(tl.load(G + bh).to(tl.float32))
    if DELTA:
        val = val - tl.sum(u * key[None, :], axis=1)
    new = u + (beta * val)[:, None] * key[None, :]
    tl.store(Next + ij, new, mask)
    tl.store(Y + bh * DV + rows, tl.sum(new * q[None, :], axis=1), rows < DV)


def decode(q, k, v, g, beta, state, *, delta=True, inplace=False):
    """Vectors [B,H,D], scalars [B,H], FP32 state [B,H,V,K]."""
    if (
        q.ndim != 3
        or k.shape != q.shape
        or g.shape != q.shape[:2]
        or beta.shape != g.shape
    ):
        raise ValueError("expected [B,H,K] q,k; [B,H] g,beta")
    if (
        v.ndim != 3
        or v.shape[:2] != g.shape
        or state.shape != (*g.shape, v.shape[-1], k.shape[-1])
    ):
        raise ValueError("expected [B,H,V] v and [B,H,V,K] state")
    if state.dtype != torch.float32 or q.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        raise ValueError("use FP32 state and FP32/BF16/FP16 vectors")
    if not q.is_cuda and os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("requires CUDA or TRITON_INTERPRET=1")
    for x in (q, k, v, g, beta, state):
        if (
            x.device != q.device
            or not x.is_floating_point()
            or (torch.is_grad_enabled() and x.requires_grad)
        ):
            raise ValueError("expected inference tensors on the same device")
    dk, dv = k.size(-1), v.size(-1)
    if not all(state.shape) or dk > 256 or state.numel() >= 2**31:
        raise ValueError("non-empty, K<=256 and int32-indexable tensors required")
    tv = 8
    y = torch.empty_like(v, memory_format=torch.contiguous_format)
    # Each program reads and writes exclusively its own complete rows. Aliasing
    # S and Next is safe; reject layouts that would require a temporary S.
    if inplace and not state.is_contiguous():
        raise ValueError("in-place decode requires contiguous state")
    nxt = (
        state
        if inplace
        else torch.empty_like(state, memory_format=torch.contiguous_format)
    )
    _decode[(g.numel(), triton.cdiv(dv, tv))](
        *(x.contiguous() for x in (q, k, v, g, beta, state)),
        y,
        nxt,
        DK=dk,
        DV=dv,
        TK=triton.next_power_of_2(dk),
        TV=tv,
        DELTA=delta,
        num_warps=2,
    )
    return y, nxt
