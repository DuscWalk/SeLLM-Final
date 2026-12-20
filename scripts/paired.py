"""Validate compact prediction rows and estimate pre-specified paired effects."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import json
import gzip
import statistics

import numpy as np

from gdnlab.probes import evaluation_grid, evaluation_probes
from gdnlab.evaluate import TEST_DIGEST, score

ARCHS = ("add", "gated_add", "delta", "gated_delta", "softmax")
SEEDS = (17, 29, 43)


def validate_grid(results, split="test"):
    """Check every label against the independent frozen generator and rescore."""
    grid = list(evaluation_grid())
    if len(results) != len(grid):
        raise ValueError("incomplete grid")
    for c, item in zip(grid, results, strict=True):
        if item["condition"] != asdict(c):
            raise ValueError("grid mismatch")
        for row, p in zip(
            item["answers"], evaluation_probes(c, split=split), strict=True
        ):
            if (p.a.label, p.b.label) != tuple(row[:2]) or (
                c.changes and row[4] != p.control_a.label
            ):
                raise ValueError("label mismatch")
            if not all(type(x) is int and 0 <= x < 512 for x in row):
                raise ValueError("invalid token id")
        if score(c, item["answers"]) != item["metrics"]:
            raise ValueError("metric mismatch")


def common_harm(rows, names):
    """Among examples where all named models get control B right, who loses B?"""
    pairs = [np.asarray(rows[name]) for name in names]
    if not pairs or any(a.ndim != 2 or a.shape[1] != 7 for a in pairs):
        raise ValueError("need rewrite rows")
    for p in pairs[1:]:
        if not np.array_equal(p[:, [0, 1, 4]], pairs[0][:, [0, 1, 4]]):
            raise ValueError("unpaired answers")
    eligible = np.logical_and.reduce([x[:, 6] == x[:, 1] for x in pairs])
    n = int(eligible.sum())
    return {
        name: (int((eligible & (x[:, 3] != x[:, 1])).sum()), n)
        for name, x in zip(names, pairs, strict=True)
    }


def joint(rows):
    x = np.asarray(rows)
    return ((x[:, 0] == x[:, 2]) & (x[:, 1] == x[:, 3])).astype(np.float64)


def contrast(by_seed):
    """Main difference and two-factor diagnostic contrasts. Signed fractions."""
    a, ga, d, gd = (joint(by_seed[name]) for name in ARCHS[:4])
    return {
        "gdn_minus_delta": gd - d,
        "delta_main": ((gd - ga) + (d - a)) / 2,
        "decay_main": ((gd - d) + (ga - a)) / 2,
        "interaction": (gd - d) - (ga - a),
    }


def aggregate(rows):
    """Rows [seed, sample]. Fixed seeds; resample identical examples across seeds."""
    rows = np.array(rows)
    means = rows.mean(axis=1).tolist()
    rng = np.random.default_rng(2301)
    averaged = rows.mean(axis=0)
    ids = rng.integers(0, len(averaged), size=(10000, len(averaged)))
    interval = np.quantile(averaged[ids].mean(-1), [0.025, 0.975]).tolist()
    return {
        "seeds": means,
        "mean": statistics.mean(means),
        "sd": statistics.stdev(means),
        "sample_bootstrap_fixed_seeds": interval,
    }


def table(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def extract(paths):
    data = {}
    for path in paths:
        for file in sorted(path.glob("*-test.json")):
            name = file.name.removesuffix("-test.json")
            if name in data:
                raise ValueError("multiple predictions for " + name)
            raw = json.loads(file.read_text())
            if raw["sha256"] != TEST_DIGEST or raw["split"] != "test":
                raise ValueError("not the frozen split")
            results = raw["conditions"]
            validate_grid(results)
            data[name] = [item["answers"] for item in results]
    return data


def compute(data, output):
    expected = {f"{a}-{s}" for a in ARCHS for s in SEEDS}
    if set(data) != expected:
        raise ValueError(
            f"missing or extra predictions: {expected.symmetric_difference(data)}"
        )
    all_rows = []
    paired = []
    primary = []
    for i, c in enumerate(evaluation_grid()):
        for s in SEEDS:
            rows = {a: data[f"{a}-{s}"][i] for a in ARCHS}
            common = common_harm(rows, ARCHS) if c.changes else None
            pair = common_harm(rows, ("delta", "gated_delta")) if c.changes else {}
            for a in ARCHS:
                row = dict(seed=s, arch=a, **asdict(c), **score(c, rows[a]))
                if common:
                    row["all5_harmed"], row["all5_eligible"] = common[a]
                if a in pair:
                    row["pair_harmed"], row["pair_eligible"] = pair[a]
                all_rows.append(row)
            effects = contrast(rows)
            paired.append(
                dict(seed=s, **asdict(c), **{k: v.mean() for k, v in effects.items()})
            )
            if i == 0:
                primary.append(effects)
    table(output / "recall.csv", all_rows)
    table(output / "contrasts.csv", paired)
    summary = {k: aggregate([row[k] for row in primary]) for k in primary[0]}
    (output / "primary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="If omitted, replay the compact release file",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    blob = args.output / "answers.json.gz"
    if args.paths:
        data = extract(args.paths)
        payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
        blob.write_bytes(gzip.compress(payload, mtime=0))
    else:
        data = json.loads(gzip.decompress(blob.read_bytes()))
        template = [
            [
                [p.a.label, p.b.label, *([p.control_a.label] if c.changes else [])]
                for p in evaluation_probes(c, split="test")
            ]
            for c in evaluation_grid()
        ]
        for name, answers in data.items():
            for truth, group in zip(template, answers, strict=True):
                for t, r in zip(truth, group, strict=True):
                    if t != [r[0], r[1], *r[4:5]]:
                        raise ValueError("label mismatch: " + name)
    print(json.dumps(compute(data, args.output), indent=2))


if __name__ == "__main__":
    main()
