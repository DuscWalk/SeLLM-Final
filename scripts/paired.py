"""Validate compact prediction rows and estimate pre-specified paired effects."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import json
import gzip
from hashlib import sha256
import statistics

import numpy as np

from gdnlab.probes import evaluation_grid, evaluation_probes
from gdnlab.evaluate import TEST_DIGEST, score, flatten, update_hash

ARCHS = ("add", "gated_add", "delta", "gated_delta", "softmax")
SEEDS = (17, 29, 43)


def fixture(grid, split="test", source=evaluation_probes):
    """Regenerate the labels and streaming input digest once per grid."""
    h = sha256()
    labels = []
    for c in grid:
        group = []
        for p in source(c, split=split):
            update_hash(h, flatten([p]))
            group.append(
                [p.a.label, p.b.label, *([p.control_a.label] if c.changes else [])]
            )
        if len(group) != c.samples:
            raise ValueError("incomplete generator")
        labels.append(group)
    return h.hexdigest(), labels


def validate_answers(answers, labels):
    for group, truth in zip(answers, labels, strict=True):
        for row, t in zip(group, truth, strict=True):
            if len(row) != (7 if len(t) == 3 else 4) or t != [*row[:2], *row[4:5]]:
                raise ValueError("label or row format mismatch")
            if not all(type(x) is int and 0 <= x < 512 for x in row):
                raise ValueError("invalid token id")


def validate_grid(raw, grid, split, digest):
    if raw["sha256"] != digest or raw["split"] != split:
        raise ValueError("not the frozen split")
    answers = []
    for c, item in zip(grid, raw["conditions"], strict=True):
        if item["condition"] != asdict(c):
            raise ValueError("grid mismatch")
        if score(c, item["answers"]) != item["metrics"]:
            raise ValueError("metric mismatch")
        answers.append(item["answers"])
    return answers


def pack(blob, data, *, sort_keys=True):
    payload = json.dumps(
        data, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False
    ).encode()
    blob.write_bytes(gzip.compress(payload, mtime=0))


def unpack(blob):
    return json.loads(gzip.decompress(blob.read_bytes()))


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
            data[name] = validate_grid(raw, evaluation_grid(), "test", TEST_DIGEST)
    return data


def comparisons(data, grid):
    expected = {f"{a}-{s}" for a in ARCHS for s in SEEDS}
    if set(data) != expected:
        raise ValueError(
            f"missing or extra predictions: {expected.symmetric_difference(data)}"
        )
    all_rows = []
    paired = []
    primary = []
    for i, c in enumerate(grid):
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
    return all_rows, paired, primary


def compute(data, output):
    digest, labels = fixture(evaluation_grid())
    if digest != TEST_DIGEST:
        raise ValueError("test inputs changed")
    for answers in data.values():
        validate_answers(answers, labels)
    all_rows, paired, primary = comparisons(data, evaluation_grid())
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
    data = extract(args.paths) if args.paths else unpack(blob)
    print(json.dumps(compute(data, args.output), indent=2))
    if args.paths:
        pack(blob, data)


if __name__ == "__main__":
    main()
