"""Rule shortcuts on the dev split. Pure data replay, not a trained model."""

import argparse
import csv
from pathlib import Path

from gdnlab.evaluate import DEV_DIGEST, evaluate
from gdnlab.probes import ASK, KEYS, NOISE, RESET, UNKNOWN, VALUES, WRITE


def respond(tokens, rule):
    i = 0
    memory = {}
    last = UNKNOWN
    while i < len(tokens) - 2:
        if tokens[i] == WRITE:
            key, value = map(int, tokens[i + 1 : i + 3])
            if key not in KEYS or value not in VALUES:
                raise ValueError("invalid write")
            last = value
            if rule != "first" or key not in memory:
                memory[key] = value
            i += 3
        elif tokens[i] == RESET:
            if rule != "ignore_reset":
                memory.clear()
            i += 1
        elif tokens[i] in NOISE:
            i += 1
        else:
            raise ValueError("malformed history")
    if i != len(tokens) - 2 or tokens[i] != ASK:
        raise ValueError("missing query")
    return last if rule == "last_value" else memory.get(int(tokens[-1]), UNKNOWN)


def baselines():
    rows = []
    for rule in ("last_value", "first", "ignore_reset", "dictionary"):
        result = evaluate(
            lambda x: [respond(row.tolist(), rule) for row in x], split="dev"
        )
        assert result["sha256"] == DEV_DIGEST
        for cond in result["conditions"]:
            c = cond["condition"]
            m = cond["metrics"]
            if rule == "dictionary" and m["joint_accuracy"] != 1:
                raise AssertionError(c)
            rows.append(
                {
                    "rule": rule,
                    **c,
                    "accuracy_a": m.get("accuracy_a", m.get("rewrite_accuracy")),
                    "accuracy_b": m.get("accuracy_b", m.get("retention_accuracy")),
                    "joint": m["joint_accuracy"],
                    "stale": m.get("stale_rate"),
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/shortcuts.csv"))
    args = p.parse_args()
    rows = baselines()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[::36]:
        print(row)


if __name__ == "__main__":
    main()
