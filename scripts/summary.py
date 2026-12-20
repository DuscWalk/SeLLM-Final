"""Descriptive tables. Keep training-seed SD separate from sample uncertainty."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from gdnlab.probes import evaluation_grid
from gdnlab.stress import pressure_grid
from scripts.paired import SEEDS, aggregate, joint, table, unpack


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def groups(rows, names):
    data = defaultdict(list)
    for r in rows:
        data[tuple(r[k] for k in names)].append(r)
    for key, items in data.items():
        items.sort(key=lambda r: int(r["seed"]))
        if [int(x["seed"]) for x in items] != list(SEEDS):
            raise ValueError(f"incomplete seeds: {key}")
        yield dict(zip(names, key, strict=True)), items


def describe(row, metric, values):
    row[metric] = mean(values)
    row[metric + "_sd"] = stdev(values)


def aggregate_recall(rows):
    fields = ["arch", "keys", "length", "changes", "reset", "samples"]
    if "writes" in rows[0]:
        fields.append("writes")
    for row, items in groups(rows, fields):
        for k in (
            "joint_accuracy",
            "accuracy_a",
            "accuracy_b",
            "control_a_accuracy",
            "control_b_accuracy",
            "rewrite_accuracy",
            "stale_rate",
            "other_error_rate",
            "retention_accuracy",
        ):
            if items[0].get(k):
                describe(row, k, [float(r[k]) for r in items])
        for group, harmed in (
            ("harm", "harm_count"),
            ("pair", "pair_harmed"),
            ("all5", "all5_harmed"),
        ):
            eligible = group + "_eligible"
            if items[0].get(eligible):
                row[harmed] = sum(int(r[harmed]) for r in items)
                total = row[eligible] = sum(int(r[eligible]) for r in items)
                row[group + "_pooled"] = row[harmed] / total if total else None
        yield row


def effects(data, grid):
    for i, c in enumerate(grid):
        diff = np.stack(
            [
                joint(data[f"gated_delta-{s}"][i]) - joint(data[f"delta-{s}"][i])
                for s in SEEDS
            ]
        )
        stats = aggregate(diff)
        low, high = stats["sample_bootstrap_fixed_seeds"]
        yield dict(
            **asdict(c),
            **{f"diff_{s}": v for s, v in zip(SEEDS, stats["seeds"], strict=True)},
            mean=stats["mean"],
            sd=stats["sd"],
            sample_low=low,
            sample_high=high,
            gdn_only=int((diff == 1).sum()),
            delta_only=int((diff == -1).sum()),
        )


def aggregate_training(rows):
    for row, items in groups(rows, ["group", "arch"]):
        row["parameters"] = int(items[0]["parameters"])
        for metric in (
            "nll",
            "ppl",
            "total_seconds",
            "end_to_end_tokens_s",
            "steady_tokens_s",
            "allocated",
            "reserved",
        ):
            if items[0][metric]:
                describe(row, metric, [float(r[metric]) for r in items])
        yield row


def lm_diffs(rows):
    lookup = {(r["arch"], int(r["seed"])): r for r in rows if r["group"] == "lm"}
    for metric in ("nll", "ppl"):
        for ref in ("delta", "softmax"):
            differences = {
                f"diff_{s}": float(lookup["gated_delta", s][metric])
                - float(lookup[ref, s][metric])
                for s in SEEDS
            }
            yield dict(
                metric=metric,
                baseline=ref,
                **differences,
                mean=mean(differences.values()),
                sd=stdev(differences.values()),
            )


def compute(root):
    for prefix in (root, root / "nobind"):
        table(
            prefix / "recall_summary.csv",
            list(aggregate_recall(read(prefix / "recall.csv"))),
        )
        table(
            prefix / "paired_effects.csv",
            list(effects(unpack(prefix / "answers.json.gz"), evaluation_grid())),
        )
    data = {k: v["pressure"] for k, v in unpack(root / "diagnostics.json.gz").items()}
    table(
        root / "pressure_summary.csv",
        list(aggregate_recall(read(root / "pressure.csv"))),
    )
    table(root / "pressure_effects.csv", list(effects(data, pressure_grid())))
    train = read(root / "training.csv")
    table(root / "training_summary.csv", list(aggregate_training(train)))
    table(root / "lm_contrasts.csv", list(lm_diffs(train)))
    print(
        "Regenerated paired seed differences, descriptive intervals and pooled harm counts."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    compute(p.parse_args().root)
