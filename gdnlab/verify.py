"""Deterministic operator comparisons. CPU entry points never run a model."""

from functools import partial
import itertools

import torch
import torch.nn.functional as F

from .ops import chunked, recurrent, step

NAMES = ("output", "state", "dq", "dk", "dv", "dg", "dbeta", "dstate0")


def relative(x, y):
    # Norm of the discrepancy, not a mean over unstable elementwise ratios.
    x, y = x.double(), y.double()
    return ((x - y).norm() / y.norm().clamp_min(1e-15)).item()


def tensors(t, dk, dv, *, device="cpu", dtype=torch.float64, seed=19, heads=3):
    rng = torch.Generator(device=device).manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=rng)

    shape = (2, t, heads)
    return (
        F.normalize(normal(*shape, dk), dim=-1),
        F.normalize(normal(*shape, dk), dim=-1),
        normal(*shape, dv),
        -normal(*shape).abs() / 20,
        normal(*shape).sigmoid(),
        normal(2, heads, dv, dk),
    )


def compare(op, args, *, delta=True):
    args = tuple(x.detach().requires_grad_() for x in args)
    ref = recurrent(*args, delta=delta)
    test = op(*args, delta=delta)
    rng = torch.Generator(device=ref[0].device).manual_seed(31)
    cotangent = [
        torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=rng) for x in ref
    ]

    def collect(out):
        return [*out, *torch.autograd.grad(out, args, cotangent)]

    result = {}
    for name, x, y in zip(NAMES, collect(test), collect(ref), strict=True):
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ArithmeticError(f"nonfinite {name}")
        result[name] = dict(
            max_abs=(x - y).abs().max().item(), relative_l2=relative(x, y)
        )
    return result


def verify_cpu():
    cases = []
    for c, delta in itertools.product((16, 32), (True, False)):
        for n in (1, c - 1, c, c + 1, 2 * c, 2 * c + 5):
            args = tensors(n, 11, 7)
            errors = compare(partial(chunked, chunk_size=c), args, delta=delta)
            if max(e["max_abs"] for e in errors.values()) > 1e-8:
                raise AssertionError(errors)
            cases.append(dict(block=c, length=n, delta=delta, errors=errors))
    return cases


def verify_adapter():
    """Independently check FLA's CPU reference in both directions and our kwargs."""
    from unittest.mock import patch
    from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule
    from .backend import fast

    def additive(q, k, v, g, scale, initial_state, output_final_state):
        assert scale == 1.0 and output_final_state
        y, s = recurrent(q, k, v, g, torch.ones_like(g), initial_state.mT, delta=False)
        return y, s.mT

    results = []
    with (
        patch(
            "fla.ops.gated_delta_rule.chunk_gated_delta_rule",
            naive_recurrent_gated_delta_rule,
        ),
        patch("fla.ops.simple_gla.chunk_simple_gla", additive),
    ):
        for d in (False, True):
            errors = compare(fast, tensors(69, 16, 32, dtype=torch.float32), delta=d)
            if max(e["relative_l2"] for e in errors.values()) > 1e-5:
                raise AssertionError(errors)
            results.append(dict(delta=d, errors=errors))
    return results


def verify_cuda(report, *, heads=4, rules=(False, True), include_fast=True):
    """Check the actual installed CUDA kernels, including their backward passes."""
    from .backend import fast
    from .decode import decode

    for d in rules:
        args = tensors(77, 64, 64, dtype=torch.float32, device="cuda", heads=heads)
        args = tuple(x.bfloat16() for x in args[:3]) + args[3:]
        single = tuple(x[:, 0] for x in args[:-1]) + (args[-1],)
        gold = step(*(x.float() for x in single), delta=d)
        y, state = decode(*single, delta=d)
        torch.testing.assert_close(state, gold[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y.float(), gold[0], rtol=0.005, atol=0.0001)
        report(
            "decode_check",
            delta=d,
            output=relative(y, gold[0]),
            state=relative(state, gold[1]),
        )
        if include_fast:
            errors = compare(fast, args, delta=d)
            report("fla_check", delta=d, errors=errors)
            if max(e["relative_l2"] for e in errors.values()) > 0.04:
                raise AssertionError("training backend mismatch")


@torch.inference_mode()
def verify_network(model, report):
    """GPU-only: compare independent full/prefix/stream paths and check causality."""
    from .model import Cache

    cfg = model.cfg
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(47)
    x = torch.randint(0, cfg.vocab, (2, 68), device="cuda", generator=rng)
    cache = [Cache() for _ in model.blocks]
    with torch.autocast("cuda", torch.bfloat16):
        whole = model(x)
        pre = model(x[:, :65], cache=cache)
        tail = torch.cat(
            [model(x[:, i : i + 1], cache=cache) for i in range(65, 68)], 1
        )
    e1, e2 = relative(pre, whole[:, :65]), relative(tail, whole[:, 65:])
    report(
        "cache_check",
        arch=cfg.arch,
        prefix=e1,
        decode=e2,
        cache_bytes=sum(c.nbytes() for c in cache),
    )
    if not e1 < 0.025 or not e2 < 0.08:
        raise AssertionError("cached prediction mismatch")
    model.train()
