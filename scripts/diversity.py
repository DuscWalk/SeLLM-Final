"""Score repeated writes and diverse writes, reusing the three matched load controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from gdnlab.stress import diversity_grid, pressure_grid, pressure_probes
from scripts.archive import require
from scripts.paired import (
    ARCHS,
    SEEDS,
    aggregate,
    comparisons,
    fixture,
    joint,
    pack,
    table,
    unpack,
    validate_answers,
    validate_grid,
)
from scripts.summary import aggregate_recall

NEW = "08f5c7e053edef9a92f52c600d464a2997ef06f886a925eecee42b3c30fe0dba"
FULL = "c83f82e39543641bb496222a1696248b39a7524ef6bebdc992a04200b06894d1"


def extract(path):
    data = {}
    for f in sorted(path.glob("*-diversity.json")):
        raw = json.loads(f.read_text())
        name = raw["model"]
        require(f.name == f"{name}-diversity.json", "model label")
        raw["pressure"] = validate_grid(raw["pressure"], diversity_grid(), "test", NEW)
        data[name] = raw
    return data


def align(data, base, full_grid):
    """Use the original predictions only where the actual histories match exactly."""
    index = {c.writes: i for i, c in enumerate(pressure_grid()) if c.keys == 32}
    new = {c: i for i, c in enumerate(diversity_grid())}
    require(set(data) == set(base), "missing diversity checkpoint")
    combined = {}
    for name, run in data.items():
        previous = base[name]
        require(
            run["model"] == name and run["weight_sha256"] == previous["weight_sha256"],
            "different diversity checkpoint",
        )
        require(len(run["pressure"]) == len(new), "unexpected diversity grid")
        combined[name] = [
            previous["pressure"][index[c.writes]]
            if c.original
            else run["pressure"][new[c]]
            for c in full_grid
        ]
    return combined


def contrasts(combined, grid):
    """Within-model differences: more minus fewer keys, or more minus fewer writes."""
    idx = {(c.writes, c.tail_keys): i for i, c in enumerate(grid)}
    pairs = [((w, 1), (w, min(w, 96))) for w in (32, 128, 384)] + [
        ((32, u), (384, u)) for u in (1, 8, 32)
    ]
    for start, end in pairs:
        for arch in ARCHS:
            diff = []
            for seed in SEEDS:
                rows = combined[f"{arch}-{seed}"]
                diff.append(joint(rows[idx[end]]) - joint(rows[idx[start]]))
            values = np.stack(diff)
            result = aggregate(values)
            lo, hi = result["sample_bootstrap_fixed_seeds"]
            yield dict(
                arch=arch,
                from_writes=start[0],
                from_tail_keys=start[1],
                to_writes=end[0],
                to_tail_keys=end[1],
                **{f"diff_{s}": d for s, d in zip(SEEDS, result["seeds"], strict=True)},
                mean=result["mean"],
                sd=result["sd"],
                sample_low=lo,
                sample_high=hi,
                gained=int((values == 1).sum()),
                lost=int((values == -1).sum()),
            )


def compute(root, paths=None):
    grid = diversity_grid(include_original=True)
    digest, labels = fixture(grid, source=pressure_probes)
    require(
        digest == FULL and fixture(diversity_grid(), source=pressure_probes)[0] == NEW,
        "diversity inputs changed",
    )
    rows, means, effects = [], [], []
    for i, (group, folder) in enumerate((("bind", root), ("nobind", root / "nobind"))):
        blob = folder / "diversity.json.gz"
        data = extract(paths[i]) if paths else unpack(blob)
        merged = align(data, unpack(folder / "diagnostics.json.gz"), grid)
        for answers in merged.values():
            validate_answers(answers, labels)
        block, _, _ = comparisons(merged, grid)
        rows.extend(dict(group=group, **r) for r in block)
        means.extend(dict(group=group, **r) for r in aggregate_recall(block))
        effects.extend(dict(group=group, **r) for r in contrasts(merged, grid))
        if paths:
            pack(blob, data, sort_keys=False)
    table(root / "diversity.csv", rows)
    table(root / "diversity_summary.csv", means)
    table(root / "diversity_effects.csv", effects)
    print(
        f"Verified {len(rows)} write-diversity cells including 3 archived controls per checkpoint."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--inputs", type=Path, nargs=2, metavar=("BIND", "NOBIND"))
    args = parser.parse_args()
    compute(args.root, args.inputs)
