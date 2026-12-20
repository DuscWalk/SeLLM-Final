"""Exploratory transfer from synthetic RESET to real story boundaries."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np

BINS = ("prefix", "edge", "1-4", "5-16", "17-64", "65+")
MODES = ("natural", "eos", "before")


def layout(x, y, eos=8191):
    """A label belongs to the closest in-window EOS at or BEFORE its input."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("expected aligned batch and sequence axes")
    col = np.arange(x.shape[1])[None, :]
    valid = y != -100
    markers = (x == eos) & valid
    latest = np.maximum.accumulate(np.where(markers, col, -1), axis=1)
    distance = col + 1 - latest
    group = np.select(
        (latest < 0, latest == 0, distance <= 4, distance <= 16, distance <= 64),
        (0, 1, 2, 3, 4),
        default=5,
    )
    markers[:, 0] = False
    before = np.zeros_like(markers)
    before[:, :-1] = markers[:, 1:]
    return group[valid], {"eos": markers, "before": before}


def counts(loss, groups):
    if loss.shape != groups.shape or not np.isfinite(loss).all():
        raise ValueError("invalid target losses")
    return np.bincount(groups, weights=loss, minlength=len(BINS))


@contextmanager
def gates(model, mode, masks, sums):
    """Accumulate natural α, or set g=−softplus(−10000)=0 at matched indices."""
    import torch
    import torch.nn.functional as F

    handles = []

    def edit(i):
        def hook(module, inputs, out):
            if mode == "natural":
                a = (-F.softplus(out.float())).exp()
                for key, mask in masks.items():
                    sums[key][i] += (a * mask[..., None]).sum(
                        (0, 1), dtype=torch.float64
                    )
                return None
            return out.masked_fill(masks[mode][..., None], -1e4)

        return hook

    try:
        for i, block in enumerate(model.blocks):
            handles.append(block.mix.forget.register_forward_hook(edit(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def boundary(plan, arch, seed, out, stories, report, guard):
    import torch
    import torch.nn.functional as F
    from contextlib import nullcontext
    from .train import digest_file, restore_model, to_device, write_json

    start = perf_counter()
    cfg = plan.config(arch)
    name = f"{arch}-{seed}"
    path = out.parent / plan.source / f"{name}.pt"
    model = restore_model(path, cfg, seed, plan.steps).eval()
    modes = MODES if arch == "gated_delta" else MODES[:1]
    total = np.zeros(len(BINS), dtype=np.int64)
    losses = {mode: np.zeros(len(BINS)) for mode in modes}
    sums = {
        k: torch.zeros((cfg.layers, cfg.heads), device="cuda", dtype=torch.float64)
        for k in MODES[1:]
    }
    markers = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y, n in stories.validation():
            guard()
            group, masks = layout(x, y)
            total += np.bincount(group, minlength=len(BINS))
            markers += int(masks["eos"].sum())
            if len(group) != n or masks["eos"].sum() != masks["before"].sum():
                raise ValueError("unmatched marker masks")
            tx, ty = to_device(x, "cuda"), to_device(y, "cuda").flatten()
            gpu_masks = {k: to_device(v, "cuda") for k, v in masks.items()}
            for mode in modes:
                with (
                    gates(model, mode, gpu_masks, sums)
                    if arch == "gated_delta"
                    else nullcontext()
                ):
                    logits = model(tx).flatten(0, 1).float()
                    ce = F.cross_entropy(logits, ty, reduction="none")
                    losses[mode] += counts(ce[:n].cpu().numpy(), group)
                    del logits, ce
    if total.sum() != len(stories.valid) - 1 or markers <= 0:
        raise ValueError("incomplete validation")
    record = dict(
        model=name,
        weight_sha256=digest_file(path),
        tokens=int(total.sum()),
        markers=markers,
        nll=float(losses["natural"].sum() / total.sum()),
        seconds=perf_counter() - start,
    )
    detail = dict(
        **record,
        bins=BINS,
        counts=total.tolist(),
        sums={k: v.tolist() for k, v in losses.items()},
    )
    if arch == "gated_delta":
        detail["alpha"] = {k: (v / markers).tolist() for k, v in sums.items()}
    write_json(out / f"{name}-boundary.json", detail)
    report("boundary", **record)
    return record
