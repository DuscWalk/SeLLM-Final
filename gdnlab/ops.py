"""Gated DeltaNet from first principles. Time-major within a batch, state [B,H,V,K].

`g` is log(alpha) per token, NOT a cumulative sum. Q is unscaled. These
operators are differentiable and intentionally prioritize clarity over speed.
"""

import torch
from torch import Tensor


def _prepare(q, k, v, g, beta, state):
    if q.ndim != 4 or not all(q.shape) or q.shape != k.shape:
        raise ValueError("expected non-empty q, k: [B,T,H,K]")
    b, _, h, nk = q.shape
    if v.ndim != 4 or not v.size(-1) or v.shape[:-1] != q.shape[:-1]:
        raise ValueError("expected v: [B,T,H,V]")
    if g.shape != q.shape[:-1] or beta.shape != g.shape:
        raise ValueError("expected log decay and beta: [B,T,H]")
    shape = (b, h, v.size(-1), nk)
    if state is None:
        state = q.new_zeros(shape)
    if state.shape != shape:
        raise ValueError("expected initial state: [B,H,V,K]")
    tensors = q, k, v, g, beta, state
    if any(x.device != q.device or not x.is_floating_point() for x in tensors):
        raise ValueError("all inputs must be floating point on the same device")
    acc = (
        torch.float64
        if any(x.dtype == torch.float64 for x in tensors)
        else torch.float32
    )
    return tuple(x.to(acc) for x in tensors)


def step(q, k, v, g, beta, state, *, delta=True):
    """One step on [B,H,K/V] vectors; updates before reading. No input mutation."""
    u = state * g.exp()[..., None, None]
    error = v - (u * k.unsqueeze(-2)).sum(-1) if delta else v
    update = error * beta.unsqueeze(-1)
    state = u + update.unsqueeze(-1) * k.unsqueeze(-2)
    return (state * q.unsqueeze(-2)).sum(-1), state


def recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    delta=True,
) -> tuple[Tensor, Tensor]:
    """Sequential oracle; FP32 internal state for FP16/BF16/FP32 inputs."""
    dtype = v.dtype
    with torch.autocast(q.device.type, enabled=False):
        q, k, v, g, beta, state = _prepare(q, k, v, g, beta, state)
        outputs = []
        for args in zip(*(x.unbind(1) for x in (q, k, v, g, beta)), strict=True):
            y, state = step(*args, state, delta=delta)
            outputs.append(y)
        return torch.stack(outputs, 1).to(dtype), state


def chunked(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    delta=True,
    chunk_size=32,
) -> tuple[Tensor, Tensor]:
    """Block triangular solve, incl. nonzero initial state and a partial tail.

    See docs/chunk-notes.md. Fusing the RHS avoids forming a matrix inverse.
    Calling inside autocast must not demote the solve or the state update.
    """
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("expected positive chunk size")
    dtype = v.dtype
    with torch.autocast(q.device.type, enabled=False):
        *inputs, state = _prepare(q, k, v, g, beta, state)
        chunks = [x.transpose(1, 2).split(chunk_size, 2) for x in inputs]
        outputs = []
        for qc, kc, vc, gc, bc in zip(*chunks, strict=True):
            # [B,H,C,C]. Mask before exp: a strong decay makes the upper
            # triangle overflow, even if it would subsequently be zeroed.
            log_p = gc.cumsum(-1)
            p = log_p.exp().unsqueeze(-1)
            idx = torch.arange(gc.size(-1), device=gc.device)
            upper = idx[:, None] < idx[None, :]
            diff = log_p.unsqueeze(-1) - log_p.unsqueeze(-2)
            decay = diff.masked_fill(upper, -torch.inf).exp()
            write = bc.unsqueeze(-1)
            if delta:
                lower = torch.tril((kc @ kc.mT) * decay * write, diagonal=-1)
                rhs = write * (vc - (p * kc) @ state.mT)
                residual = torch.linalg.solve_triangular(
                    lower, rhs, upper=False, unitriangular=True
                )
            else:
                residual = write * vc
            outputs.append((p * qc) @ state.mT + ((qc @ kc.mT) * decay) @ residual)
            state = p[..., -1:, :] * state + residual.mT @ (
                decay[..., -1, :, None] * kc
            )
        return torch.cat(outputs, 2).transpose(1, 2).to(dtype), state
