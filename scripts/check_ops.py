"""Produce a machine-readable CPU-only operator report; --adapter needs fla-core."""

import argparse
import json
from pathlib import Path

import torch

from gdnlab.verify import NAMES, verify_adapter, verify_cpu


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    cases = verify_cpu()
    summary = {n: max(case["errors"][n]["max_abs"] for case in cases) for n in NAMES}
    print("FP64 max absolute error over", len(cases), "cases:", summary)
    report = {"torch": str(torch.__version__), "max_abs": summary, "cases": cases}
    if args.adapter:
        report["cpu_adapter"] = verify_adapter()
        print("FP32 CPU adapter passed (FLA naive recurrent + additive mock)")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
