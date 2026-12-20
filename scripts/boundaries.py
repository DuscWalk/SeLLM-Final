"""Decompose natural LM losses and compare equal-count single-token gate masks."""

import argparse
from pathlib import Path
import numpy as np

from gdnlab.boundary import BINS, MODES
from scripts.archive import load, require
from scripts.paired import table
from scripts.summary import read

BOUNDARY = ("boundary-17", "boundary-29-43")
# Independently counted on the local token stream, no model needed.
EXPECTED = (794221, 9386, 110173, 328007, 1273175, 3675631)


def verify(run, models):
    plan = run["request.json"]["plan"]
    require(plan["task"] == "lm" and plan["mode"] == "boundary", "wrong mode")
    rows, heads, errors = [], [], []
    for record in run["result.json"]["completed"]:
        name = record["model"]
        raw = run[name + "-boundary.json"]
        ref = models[name]
        require(all(raw[k] == v for k, v in record.items()), "record mismatch")
        require(
            plan["source"] == ref["run"]
            and raw["weight_sha256"] == ref["weight_sha256"],
            "wrong checkpoint",
        )
        require(
            tuple(raw["bins"]) == BINS
            and tuple(raw["counts"]) == EXPECTED
            and raw["tokens"] == sum(EXPECTED)
            and raw["markers"] == 27589,
            "different validation stream",
        )
        delta = abs(float(ref["nll"]) - raw["nll"])
        require(delta < 1e-4, f"{name}: replay NLL differs by {delta:.6g}")
        errors.append(delta)
        arch, seed = ref["arch"], int(ref["seed"])
        modes = MODES if arch == "gated_delta" else MODES[:1]
        require(set(raw["sums"]) == set(modes), "missing ablation")
        n = np.array([*EXPECTED, sum(EXPECTED)])
        nll = {}
        for mode in modes:
            total = np.array(raw["sums"][mode])
            require(
                total.shape == (len(BINS),)
                and np.all(np.isfinite(total) & (total > 0)),
                "invalid NLL sums",
            )
            nll[mode] = np.append(total, total.sum()) / n
            for i, k in enumerate((*BINS, "all")):
                rows.append(
                    dict(
                        arch=arch,
                        seed=seed,
                        disabled=mode,
                        bin=k,
                        tokens=n[i],
                        nll=nll[mode][i],
                        change=nll[mode][i] - nll["natural"][i],
                    )
                )
        require(abs(nll["natural"][-1] - raw["nll"]) < 1e-12, "bin aggregation")
        if arch == "gated_delta":
            matrices = {k: np.array(raw["alpha"][k]) for k in MODES[1:]}
            for mat in matrices.values():
                require(
                    mat.shape == (8, 8)
                    and np.all((mat >= 0) & (mat <= 1))
                    and mat.max() > 0,
                    "gate values",
                )
            for layer, head in np.ndindex(8, 8):
                heads.append(
                    dict(
                        seed=seed,
                        layer=layer + 1,
                        head=head + 1,
                        **{k: v[layer, head] for k, v in matrices.items()},
                    )
                )
    print(
        f"Replayed {len(errors)} checkpoints; largest |ΔNLL| vs. training validation: {max(errors):.3g}"
    )
    return rows, heads


def compute(root):
    models = {
        r["arch"] + "-" + r["seed"]: r
        for r in read(root / "training.csv")
        if r["group"] == "lm"
    }
    rows, heads = [], []
    for name in BOUNDARY:
        detail, gates = verify(load(root / "raw", name), models)
        rows.extend(detail)
        heads.extend(gates)
    require(len(rows) == 105 and len(heads) == 192, "missing observations")
    require({f"{r['arch']}-{r['seed']}" for r in rows} == set(models), "missing seeds")
    table(root / "boundary.csv", rows)
    table(root / "boundary_gates.csv", heads)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    compute(p.parse_args().root)
