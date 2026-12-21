"""Regenerate and check the published numbers. Offline; no model, Torch or GPU."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from scripts import (
    boundaries,
    diagnose,
    diversity,
    measurements,
    oracles,
    paired,
    patching,
    summary,
)
from scripts.archive import require


def rebuild(root, output, *, history=False, streams=False, stories=None):
    # Copy only the inputs; never rely on checked-in summary tables or plot data.
    for src in sorted(root.rglob("*.json.gz")):
        dest = output / src.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    for d in (output, output / "nobind"):
        data = paired.unpack(d / "answers.json.gz")
        main = paired.compute(data, d)["gdn_minus_delta"]
        print(
            f"{d.relative_to(output)}: primary Δ (pp) = {100 * main['mean']:+.4f}; seeds: {main['seeds']}"
        )
        diagnose.compute(paired.unpack(d / "diagnostics.json.gz"), data, d)
        patching.compute(paired.unpack(d / "factors.json.gz"), d, factorial=True)
    patching.compute(paired.unpack(output / "patches.json.gz"), output)
    count = measurements.compute(
        output, output, history=history, streams=streams, stories=stories
    )
    boundaries.compute(output)
    summary.compute(output)
    diversity.compute(output)
    paired.table(output / "shortcuts.csv", oracles.baselines())
    return count


def compare(root, output, count):
    """CSV formatting can differ in newlines, but not rows, field names or values."""

    def paths(d):
        return {f.relative_to(d) for f in d.rglob("*.csv")} | {
            f.relative_to(d) for f in d.rglob("primary.json")
        }

    generated = paths(output)
    require(
        generated == paths(root), f"table inventory differs: {generated ^ paths(root)}"
    )
    for f in sorted(generated):
        original, rebuilt = root / f, output / f
        if f.suffix == ".csv":
            with original.open(newline="") as a, rebuilt.open(newline="") as b:
                for i, (left, right) in enumerate(
                    zip(csv.reader(a), csv.reader(b), strict=True), 1
                ):
                    require(
                        left == right, f"{f} row {i}: released and replayed data differ"
                    )
        else:
            require(
                json.loads(original.read_text()) == json.loads(rebuilt.read_text()),
                f"{f}: mismatch",
            )
    print(
        f"OK: {len(generated)} tables and summaries match. All {count} synthetic prediction files match GPU checksums byte for byte."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument(
        "--history", action="store_true", help="Require the original full Git history"
    )
    p.add_argument(
        "--streams",
        action="store_true",
        help="Also regenerate the synthetic training streams",
    )
    p.add_argument(
        "--stories",
        type=Path,
        help="Check every training target from a local token directory",
    )
    p.add_argument(
        "--figures", type=Path, help="Optional output directory (requires matplotlib)"
    )
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        output = Path(tmp)
        count = rebuild(
            args.root,
            output,
            history=args.history,
            streams=args.streams,
            stories=args.stories,
        )
        compare(args.root, output, count)
        if args.figures:
            from scripts.figures import render

            render(output, args.figures)


if __name__ == "__main__":
    main()
