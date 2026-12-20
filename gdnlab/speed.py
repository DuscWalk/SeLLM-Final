"""CUDA-only, synchronized single-call latency and cache/memory experiments."""

from dataclasses import replace
import gc
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from .decode import decode
from .model import Cache, Network
from .ops import step
from .train import memory, write_json
from .verify import relative

WARMUPS = 10
SAMPLES = 50
CONTEXTS = (128, 512, 2048, 8192)


def summarize_ms(samples):
    if not samples or not all(0 < x < float("inf") for x in samples):
        raise ValueError("expected positive finite samples")
    return dict(
        median_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
        raw_ms=samples,
    )


def measure(fn, guard, *, warmups=WARMUPS, repeats=SAMPLES):
    """Return first and warm wall latencies plus CUDA event intervals.

    Wall timings do not include event recording. Both loops synchronize each
    iteration: values are single-request latency, not batched throughput.
    """
    guard()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    fn()
    torch.cuda.synchronize()
    first = {"wall_ms": (perf_counter() - t) * 1000, **memory()}
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    wall = []
    for _ in range(repeats):
        t = perf_counter()
        fn()
        torch.cuda.synchronize()
        wall.append((perf_counter() - t) * 1e3)
    peak = memory()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    gpu = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        gpu.append(start.elapsed_time(end))
    return {
        "first": first,
        "wall": summarize_ms(wall),
        "cuda": summarize_ms(gpu),
        "base_allocated": base,
        "peak_increment": peak["allocated"] - base,
        **peak,
    }


def cache_bytes(cfg, batch, context):
    if cfg.arch == "softmax":
        size = 2 * batch * context * cfg.width * 2
    else:
        size = batch * cfg.heads * (cfg.width // cfg.heads) ** 2 * 4
    if cfg.arch != "softmax" or cfg.task == "recall":
        size += batch * 3 * cfg.width * 3 * 2
    return cfg.layers * size


def fork_cache(cache):
    # Each layer replaces tensors out of place. Shallow copies preserve identical
    # prefix/length across all measured calls; never grow an in-place KV cache.
    return [replace(c) for c in cache]


def operator_cases(seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    for d in (64, 128):
        for batch in (1, 8, 64, 256):

            def normal(*shape):
                return torch.randn(*shape, device="cuda", generator=rng)

            shape = (batch, 8)
            q, k = (normalize(normal(*shape, d), dim=-1).bfloat16() for _ in range(2))
            v = normal(*shape, d).bfloat16()
            g = -normal(*shape).abs() * 0.01
            beta = normal(*shape).sigmoid()
            s = normal(*shape, d, d)

            def eager():
                y, state = step(q.float(), k.float(), v.float(), g, beta, s)
                return y.bfloat16(), state

            def fused():
                return decode(q, k, v, g, beta, s)

            ref, actual = eager(), fused()
            e_out, e_state = (relative(x, y) for x, y in zip(actual, ref, strict=True))
            if not e_out < 0.005 or not e_state < 1e-5:
                raise AssertionError("fused decode mismatch")
            del actual, ref
            for name, fn in [("torch", eager), ("triton", fused)]:
                yield (
                    dict(
                        kind="operator",
                        arch=name,
                        batch=batch,
                        heads=8,
                        dim=d,
                        output_error=e_out,
                        state_error=e_state,
                    ),
                    fn,
                )


def network_cases(model, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    cfg = model.cfg
    for batch in (1, 8):
        for context in CONTEXTS:
            x = torch.randint(
                cfg.vocab, (batch, context + 1), device="cuda", generator=rng
            )
            prefix = x[:, :-1].contiguous()
            token = x[:, -1:].contiguous()

            def prefill(prefix=prefix):
                cache = [Cache() for _ in range(cfg.layers)]
                return model(prefix, queries=1, cache=cache), cache

            meta = dict(
                arch=cfg.arch,
                batch=batch,
                context=context,
                cache_bytes=cache_bytes(cfg, batch, context),
            )
            yield dict(kind="prefill", **meta), prefill
            cache = prefill()[1]
            if meta["cache_bytes"] != sum(c.nbytes() for c in cache):
                raise AssertionError("cache size or precision mismatch")

            def single(cache=cache, token=token):
                return model(token, queries=1, cache=fork_cache(cache))

            yield dict(kind="decode", **meta), single
            # Do not let a closure keep the last KV prefix alive while measuring
            # the next shape (it would inflate that prefill's allocator baseline).
            del cache, single, prefill, x, token, prefix


@torch.inference_mode()
def benchmark(plan, out, report, guard, commit):
    if len(plan.seeds) != 1:
        raise ValueError("one speed seed per run")
    seed = plan.seeds[0]
    cases = []

    def run_cases(it):
        for case, fn in it:
            result = measure(fn, guard)
            del fn
            cases.append({**case, **result})
            report(
                "speed",
                **case,
                wall_ms=result["wall"]["median_ms"],
                cuda_ms=result["cuda"]["median_ms"],
            )
            write_json(
                out / "speed.json", dict(warmups=WARMUPS, repeats=SAMPLES, cases=cases)
            )
        commit()

    run_cases(operator_cases(seed))
    for arch in plan.archs:
        guard()
        model = Network(plan.config(arch)).cuda().initialize(seed).eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            run_cases(network_cases(model, seed))
        del model
    return [dict(cases=len(cases), seed=seed)]
