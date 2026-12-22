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


def br_error(x, reference):
    """B-R §1.1: use the absolute gate for a near-zero reference."""
    if x.shape != reference.shape:
        raise AssertionError("B-R shape mismatch")
    if not torch.isfinite(x).all() or not torch.isfinite(reference).all():
        raise ArithmeticError("nonfinite backend comparison")
    ref = reference.double()
    diff = x.double() - ref
    norm = ref.norm().item()
    maximum = diff.abs().max().item()
    ratio = diff.norm().item() / max(norm, 1e-6)
    if maximum > 0.002 if norm <= 1e-6 else ratio > 0.02:
        raise AssertionError(f"B-R mismatch: {ratio=}, {maximum=}, {norm=}")
    return dict(max_abs=maximum, relative_l2=ratio)


def compare(op, args, *, delta=True, br=False):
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
        if br:
            result[name] = br_error(x, y)
            continue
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


def compare_swa(op, args, cotangent, window):
    """Independent graphs for BF16 kernel and explicit masked FP32 reference."""
    from .model import swa_reference

    args = tuple(x.detach().requires_grad_() for x in args)
    inputs = tuple(x.detach().float().requires_grad_() for x in args)
    actual = op(*args, window)
    ref = swa_reference(*inputs, window)
    errors = {"output": br_error(actual, ref)}
    gradients = torch.autograd.grad(actual, args, cotangent)
    gold = torch.autograd.grad(ref, inputs, cotangent.float())
    for name, x, y in zip(("dq", "dk", "dv"), gradients, gold, strict=True):
        errors[name] = br_error(x, y)
    # Boundary-specific probes: one impulse in sequence zero, none in one.
    # A whole-tensor norm alone could hide a one-token left-boundary error.
    zeros = torch.zeros_like(actual)
    impulse = zeros.clone()
    impulse[0, 0] = 1
    out = op(zeros, zeros, impulse, window)
    torch.testing.assert_close(out[0, 0], impulse[0, 0])
    torch.testing.assert_close(
        out[0, window - 1].float(), impulse[0, 0].float() / window, rtol=0.02, atol=0
    )
    if out[1].count_nonzero() or out[0, window:].count_nonzero():
        raise AssertionError("cross-sequence or expired SWA key")
    return errors


def verify_swa_cuda(report, *, heads=4, head_dim=128, window=1024):
    """Exercise the actual packed kernel, not the model's fallback path."""
    from .model import _swa_varlen

    gen = torch.Generator(device="cuda").manual_seed(53)
    shape = (2, window + 5, heads, head_dim)

    def draw():
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    errors = compare_swa(_swa_varlen, (draw(), draw(), draw()), draw(), window)
    report("swa_check", window=window, backend="varlen_attn", errors=errors)


def verify_cuda(
    report,
    *,
    heads=4,
    head_dim=64,
    rules=(False, True),
    include_fast=True,
    br=False,
    hybrid_h1=False,
    on_rule_done=None,
):
    """Check the actual installed CUDA kernels, including their backward passes."""
    from .backend import fast
    from .decode import decode

    br = br or head_dim == 128 or hybrid_h1
    if hybrid_h1:
        verify_swa_cuda(report, heads=heads, head_dim=head_dim)
    for d in rules:
        args = tensors(
            77, head_dim, head_dim, dtype=torch.float32, device="cuda", heads=heads
        )
        args = tuple(x.bfloat16() for x in args[:3]) + args[3:]
        single = tuple(x[:, 0] for x in args[:-1]) + (args[-1],)
        gold = step(*(x.float() for x in single), delta=d)
        y, state = decode(*single, delta=d)
        if br:
            br_error(state, gold[1])
            br_error(y, gold[0])
        else:
            torch.testing.assert_close(state, gold[1], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(y.float(), gold[0], rtol=0.005, atol=0.0001)
        report(
            "decode_check",
            delta=d,
            output=relative(y, gold[0]),
            state=relative(state, gold[1]),
        )
        if include_fast:
            errors = compare(fast, args, delta=d, br=br)
            report("fla_check", delta=d, errors=errors)
            if not br and max(e["relative_l2"] for e in errors.values()) > 0.04:
                raise AssertionError("training backend mismatch")
        if on_rule_done is not None:
            on_rule_done()


@torch.inference_mode()
def verify_network(model, report):
    """GPU-only: compare independent full/prefix/stream paths and check causality."""
    from .model import Cache

    cfg = model.cfg
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(47)
    prefix = cfg.swa_window + 2 if cfg.arch == "hybrid_h1" else 65
    x = torch.randint(0, cfg.vocab, (2, prefix + 3), device="cuda", generator=rng)
    cache = [Cache() for _ in model.blocks]
    with torch.autocast("cuda", torch.bfloat16):
        whole = model(x)
        pre = model(x[:, :prefix], cache=cache)
        tail = torch.cat(
            [model(x[:, i : i + 1], cache=cache) for i in range(prefix, prefix + 3)], 1
        )
    if cfg.arch == "hybrid_h1":
        for c in cache[1::2]:
            if (
                c.position != x.size(1)
                or c.kv is None
                or any(z.size(2) != cfg.swa_window for z in c.kv)
            ):
                raise AssertionError("SWA cache eviction or RoPE offset mismatch")
    details = {}
    if cfg.layer_init_stream:
        e1 = br_error(pre, whole[:, :prefix])["relative_l2"]
        reference = whole[:, prefix:]
        if tail.shape != reference.shape:
            raise AssertionError("B-R shape mismatch")
        if not torch.isfinite(tail).all() or not torch.isfinite(reference).all():
            raise ArithmeticError("nonfinite B-R cached decode")
        e2 = relative(tail, reference)
        tail_max_abs = (tail.double() - reference.double()).abs().max().item()
        if not e2 < 0.05:
            raise AssertionError(f"B-R cached decode mismatch: {e2=}, {tail_max_abs=}")
        details["tail_max_abs"] = tail_max_abs
    else:
        e1, e2 = relative(pre, whole[:, :prefix]), relative(tail, whole[:, prefix:])
    report(
        "cache_check",
        arch=cfg.arch,
        prefix=e1,
        decode=e2,
        cache_bytes=sum(c.nbytes() for c in cache),
        **details,
    )
    if not cfg.layer_init_stream and (not e1 < 0.025 or not e2 < 0.08):
        raise AssertionError("cached prediction mismatch")
    model.train()
