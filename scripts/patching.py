"""Score paired RESET/noise gate swaps. Exploratory, not part of the test set."""

import argparse
import json
from pathlib import Path

import numpy as np

from gdnlab.patches import FACTORS, FACTOR_ID, FIRST_ID, PATCHES, samples
from gdnlab.probes import UNKNOWN
from scripts.paired import SEEDS, pack, table, unpack


def natural_b_correct(natural, targets):
    if natural.shape != targets.shape:
        raise ValueError("unmatched baseline")
    return (natural[:, :, 1] == targets[:, :, 1]).all(axis=1)


def strict_flip(pred, targets):
    # A has the same target in both worlds. B must switch to the opposite label.
    return (pred == targets[:, ::-1, :]).all(axis=(1, 2))


def shared_transfers(bind, nobind):
    """Compare the same seed and ID where BOTH initializations knew B in both worlds."""
    rows = []
    _, targets, _, digest = samples(FACTOR_ID)
    for s in SEEDS:
        name = f"gated_delta-{s}"
        groups = bind[name], nobind[name]
        if any(
            g["sha256"] != digest or g["targets"] != targets.tolist() for g in groups
        ):
            raise ValueError("cannot pair different factorial histories")
        first, second = [g["answers"] for g in groups]
        eligible = natural_b_correct(
            np.asarray(first["natural"]), targets
        ) & natural_b_correct(np.asarray(second["natural"]), targets)
        for key in FACTORS:
            a = strict_flip(np.asarray(first[key]), targets) & eligible
            b = strict_flip(np.asarray(second[key]), targets) & eligible
            rows.append(
                dict(
                    seed=s,
                    patch=key,
                    shared_eligible=int(eligible.sum()),
                    bind_success=int(a.sum()),
                    nobind_success=int(b.sum()),
                    bind_only=int((a & ~b).sum()),
                    nobind_only=int((b & ~a).sum()),
                    both=int((a & b).sum()),
                )
            )
    return rows


def score_worlds(answers, targets, modes=PATCHES):
    if set(answers) != set(modes):
        raise ValueError("unexpected interventions")
    natural = np.asarray(answers["natural"])
    eligible = natural_b_correct(natural, targets)
    rows, transfers = [], []
    for key in modes:
        pred = np.asarray(answers[key])
        if (
            pred.shape != targets.shape
            or pred.dtype.kind not in "ui"
            or pred.min() < 0
            or pred.max() >= 512
        ):
            raise ValueError("invalid answers")
        a_ok = pred[:, :, 0] == targets[:, :, 0]
        both = eligible & strict_flip(pred, targets)
        transfers.append(
            dict(
                patch=key,
                samples=len(pred),
                eligible=int(eligible.sum()),
                both_flipped_a_correct=int(both.sum()),
            )
        )
        for w, world in enumerate(("reset", "noise")):
            b = pred[:, w, 1]
            unknown = b == UNKNOWN
            old = b == targets[:, 1, 1]
            rows.append(
                dict(
                    patch=key,
                    world=world,
                    samples=len(b),
                    accuracy_a=a_ok[:, w].mean(),
                    b_unknown=unknown.mean(),
                    b_old=old.mean(),
                    b_other=(~unknown & ~old).mean(),
                    joint_accuracy=(a_ok[:, w] & (b == targets[:, w, 1])).mean(),
                )
            )
    return rows, transfers


def compute(data, output, *, factorial=False):
    _, y, _, digest = samples(FACTOR_ID if factorial else FIRST_ID)
    if set(data) != {f"gated_delta-{s}" for s in SEEDS}:
        raise ValueError("need all three models")
    rows, totals = [], []
    for s in SEEDS:
        name = f"gated_delta-{s}"
        raw = data[name]
        if (
            raw["model"] != name
            or raw["sha256"] != digest
            or raw["targets"] != y.tolist()
        ):
            raise ValueError("patch fixture changed")
        detail, transfer = score_worlds(
            raw["answers"], y, FACTORS if factorial else PATCHES
        )
        rows.extend(dict(seed=s, **r) for r in detail)
        totals.extend(dict(seed=s, **r) for r in transfer)
    table(output / ("factorial.csv" if factorial else "patching.csv"), rows)
    table(output / ("factor_transfers.csv" if factorial else "transfers.csv"), totals)
    print(
        f"Verified {len(rows)} gate transplants / natural baselines on {len(y)} held-out dev histories."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--factorial", action="store_true")
    args = parser.parse_args()
    blob = args.output / ("factors.json.gz" if args.factorial else "patches.json.gz")
    suffix = "-factor.json" if args.factorial else "-patch.json"
    data = (
        {
            p.name.removesuffix(suffix): json.loads(p.read_text())
            for p in args.path.glob("*" + suffix)
        }
        if args.path
        else unpack(blob)
    )
    compute(data, args.output, factorial=args.factorial)
    if args.path:
        # Keep the worker's key order for byte-exact reconstruction.
        pack(blob, data, sort_keys=False)


if __name__ == "__main__":
    main()
