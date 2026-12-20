"""GPU-only checkpoint diagnostics: paired pressure and counterfactual ablations."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import evaluate
from .probes import ASK, KEYS, NOISE, RESET, VALUES, WRITE, Condition, evaluation_probes
from .stress import diversity_grid, pressure_grid, pressure_probes
from .train import digest_file, restore_model, to_device, write_json


def partitions(x):
    return {
        "noise": x >= NOISE.start,
        "write": x == WRITE,
        "reset": x == RESET,
        "ask": x == ASK,
        "key": (x >= KEYS.start) & (x < KEYS.stop),
        "value": (x >= VALUES.start) & (x < VALUES.stop),
    }


def gates_summary(x, alpha_log, beta):
    """Mean across examples and tokens of each type, retaining layer and head."""
    if alpha_log.shape != beta.shape or alpha_log.shape[:2] != x.shape:
        raise ValueError("expected [B,T,H] gates")
    stats = {}
    for name, mask in partitions(x).items():
        if not mask.any():
            continue
        log = alpha_log[mask].astype("float64")
        stats[name] = dict(
            count=int(mask.sum()),
            alpha=np.exp(log).mean(axis=0).tolist(),
            log_alpha=log.mean(axis=0).tolist(),
            beta=beta[mask].mean(axis=0, dtype="float64").tolist(),
        )
    # Cumulative scalar survival from B's latest write THROUGH the query,
    # excluding B's value step. Delta correction and mixing are not included.
    is_b = x[:, :-2] == x[:, -1:]
    if not is_b.any(axis=1).all():
        raise ValueError("expected queried key in history")
    last = x.shape[1] - 3 - np.argmax(is_b[:, ::-1], axis=1)
    t = np.arange(x.shape[1])[None, :]
    after = t > last[:, None] + 1
    cumulative = (alpha_log * after[..., None]).sum(axis=1, dtype="float64")
    return dict(
        by_type=stats,
        mean_log_survival=cumulative.mean(axis=0).tolist(),
        mean_survival=np.exp(cumulative).mean(axis=0).tolist(),
    )


def gate_probe(model, keys, reset):
    condition = Condition(keys, 512, 0 if reset else 1, reset, 64)
    x = np.array(
        [p.b.tokens for p in evaluation_probes(condition, split="dev")], dtype=np.int64
    )
    traces = {}
    handles = []

    def save(name):
        def hook(module, inputs, out):
            traces[name] = out.float()

        return hook

    try:
        for i, block in enumerate(model.blocks):
            mixer = block.mix
            handles.append(mixer.beta.register_forward_hook(save((i, "beta"))))
            if mixer.gated:
                handles.append(mixer.forget.register_forward_hook(save((i, "g"))))
        model(to_device(x, "cuda"), queries=1)
    finally:
        for handle in handles:
            handle.remove()
    layers = []
    for i in range(len(model.blocks)):
        beta = traces[(i, "beta")].sigmoid()
        g = (
            -F.softplus(traces[(i, "g")])
            if (i, "g") in traces
            else torch.zeros_like(beta)
        )
        layers.append(gates_summary(x, g.cpu().numpy(), beta.cpu().numpy()))
    return dict(keys=keys, reset=reset, layers=layers)


@contextmanager
def disable(model, which):
    """Change the rule for inference only; always restore flags, even on failure."""
    if which not in ("none", "decay", "delta"):
        raise ValueError("bad switch")
    old = []
    try:
        for block in model.blocks:
            mixer = block.mix
            old.append((mixer, mixer.gated, mixer.delta))
            if which == "decay":
                mixer.gated = False
            if which == "delta":
                mixer.delta = False
        yield
    finally:
        for m, g, d in old:
            m.gated, m.delta = g, d


@torch.inference_mode()
def diagnose(plan, arch, seed, out, report, guard):
    start = perf_counter()
    stem = f"{arch}-{seed}"
    path = out.parent / plan.source / f"{stem}.pt"
    model = restore_model(path, plan.config(arch), seed, plan.steps).eval()

    def predict(x):
        guard()
        return model(to_device(x, "cuda"), queries=1)[:, 0].argmax(-1).tolist()

    diversity = plan.mode == "diversity"
    result = {"model": stem, "weight_sha256": digest_file(path)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Matched models, seed and ID, four branches per condition.
        result["pressure"] = evaluate(
            predict,
            split="test",
            grid=diversity_grid() if diversity else pressure_grid(),
            source=pressure_probes,
        )
        if not diversity and arch != "softmax":
            result["gates"] = [gate_probe(model, 32, reset) for reset in (False, True)]
            if arch == "gated_delta":
                grid = [
                    Condition(32, 512, 1, False, 128),
                    Condition(32, 2048, 1, False, 128),
                    Condition(32, 512, 0, True, 128),
                    Condition(32, 2048, 0, True, 128),
                ]
                result["interventions"] = {}
                for switch in ("none", "decay", "delta"):
                    with disable(model, switch):
                        result["interventions"][switch] = evaluate(
                            predict, split="dev", grid=grid
                        )
    suffix = "diversity" if diversity else "diagnostic"
    write_json(out / f"{stem}-{suffix}.json", result)
    summary = dict(
        model=stem,
        weight_sha256=result["weight_sha256"],
        seconds=perf_counter() - start,
        pressure_sha256=result["pressure"]["sha256"],
    )
    report("diagnosed", **summary)
    return summary
