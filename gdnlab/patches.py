"""Exploratory RESET localization. Only the worker calls the network, on CUDA."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from .probes import NOISE, RESET, UNKNOWN, VALUES, make_probe

# Each pair of worlds has the same history except for one token. Each question
# is answered in its own sequence. Donors always come from the natural run.
PATCHES = {
    "natural": (),
    "forget_1": ((0, "forget"),),
    "forget_23": ((1, "forget"), (2, "forget")),
    "beta_1": ((0, "beta"),),
}
# Fresh, disjoint follow-up: all 2^4 subsets of the first-layer state update.
# a = retention, b = write strength, k/v = post-convolution key and value.
FACTORS = {"natural": ()}
for _size in range(1, 5):
    for _parts in combinations("abkv", _size):
        FACTORS["".join(_parts)] = _parts
FIRST_ID = 10_000
FACTOR_ID = 20_000
SAMPLES = 256


def samples(first=FIRST_ID):
    inputs, targets, positions = [], [], []
    for i in range(first, first + SAMPLES):
        p = make_probe(i, split="dev", keys=32, length=512, changes=0, reset=True)
        reset = np.asarray((p.a.tokens, p.b.tokens), dtype=np.int64)
        t = p.b.tokens.index(RESET)
        noise = reset.copy()
        noise[:, t] = Random(f"patch:{i}").choice(NOISE)
        # B is always written before the marker, never afterwards. Repeated
        # B keys require the *last* pre-marker value, not the first one.
        last = np.flatnonzero(noise[1, :-2] == noise[1, -1])[-1]
        kept = int(noise[1, last + 1])
        if last >= t or kept not in VALUES or p.b.label != UNKNOWN:
            raise ValueError("bad RESET template")
        inputs.append((reset, noise))
        targets.append(((p.a.label, UNKNOWN), (p.a.label, kept)))
        positions.append(t)
    x, y = np.array(inputs), np.array(targets)
    h = sha256(x.astype("<u2").tobytes() + y.astype("<u2").tobytes())
    return x, y, np.array(positions), h.hexdigest()


def swap(values):
    """[id * world * query, head] => swap world, preserve ID, query and head."""
    return values.reshape(-1, 2, 2, values.shape[-1]).flip(1).reshape_as(values)


@contextmanager
def hooks(model, key, donors, rows, positions):
    """Capture or replace only the logits of a particular gate at the marker."""
    capture = key == "natural"
    targets = [k for ks in PATCHES.values() for k in ks] if capture else PATCHES[key]
    seen, handles = set(), []

    def edit(k):
        def hook(module, inputs, out):
            if k in seen:
                raise ValueError("expected one gate invocation per layer")
            seen.add(k)
            if capture:
                donors[k] = swap(out[rows, positions])
                return None
            patched = out.clone()
            patched[rows, positions] = donors[k]
            return patched

        return hook

    try:
        for layer, attr in targets:
            projection = getattr(model.blocks[layer].mix, attr)
            handles.append(projection.register_forward_hook(edit((layer, attr))))
        yield
        if seen != set(targets):
            raise ValueError("missing projection")
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def factor_hooks(model, key, donors, rows, positions):
    """Factorial swaps of first-layer state inputs, without changing Q or history.

    The FIR returns [B,3*width,T]. At one position we replace K or V channels
    only. SiLU and head normalization are local, so swapping before them equals
    swapping after them. The layer's unaltered embedding feeds the gate paths.
    """
    capture = key == "natural"
    targets = "abkv" if capture else FACTORS[key]
    mixer = model.blocks[0].mix
    seen, handles = set(), []

    def modify(key, values):
        if key in seen:
            raise ValueError("duplicate factor")
        seen.add(key)
        if capture:
            donors[key] = swap(values[rows, positions])
            return values
        result = values.clone()
        result[rows, positions] = donors[key]
        return result

    def conv(module, inputs, out):
        # Keep layout and all unselected channels exactly intact.
        result = out if capture else out.clone()
        parts = result.transpose(1, 2).chunk(3, dim=-1)
        for index, k in ((1, "k"), (2, "v")):
            if k in targets:
                value = modify(k, parts[index])
                if not capture:
                    parts[index].copy_(value)
        return result

    def gate(k):
        return lambda module, inputs, out: modify(k, out)

    try:
        if "k" in targets or "v" in targets:
            handles.append(mixer.conv.register_forward_hook(conv))
        for name, attr in (("a", "forget"), ("b", "beta")):
            if name in targets:
                handles.append(getattr(mixer, attr).register_forward_hook(gate(name)))
        yield
        if seen != set(targets):
            raise ValueError("missing state input")
    finally:
        for handle in handles:
            handle.remove()


def run_patch(plan, arch, seed, out, report, guard):
    import torch

    from .train import digest_file, restore_model, to_device, write_json

    start = perf_counter()
    name = f"{arch}-{seed}"
    path = out.parent / plan.source / f"{name}.pt"
    model = restore_model(path, plan.config(arch), seed, plan.steps).eval()
    factorial = plan.mode == "factor"
    x, y, times, digest = samples(FACTOR_ID if factorial else FIRST_ID)
    patch = factor_hooks if factorial else hooks
    predictions = {key: [] for key in (FACTORS if factorial else PATCHES)}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), 16):
            guard()
            tokens = to_device(x[i : i + 16].reshape(-1, 512), "cuda")
            positions = to_device(times[i : i + 16].repeat(4), "cuda")
            rows = torch.arange(len(tokens), device=tokens.device)
            donors = {}
            for key in predictions:
                with patch(model, key, donors, rows, positions):
                    answer = model(tokens, queries=1)[:, 0].argmax(-1)
                predictions[key].extend(answer.reshape(-1, 2, 2).tolist())
    info = dict(model=name, weight_sha256=digest_file(path), sha256=digest)
    write_json(
        out / f"{name}-{plan.mode}.json",
        dict(**info, targets=y.tolist(), answers=predictions),
    )
    summary = dict(**info, seconds=perf_counter() - start)
    report("patched", **summary)
    return summary
