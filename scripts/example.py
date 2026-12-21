"""Inspect one *stored* paired prediction. Standard library only, no model or GPU."""

import argparse
import gzip
from itertools import islice
import json
from pathlib import Path

from gdnlab.probes import (
    UNKNOWN,
    RESET,
    WRITE,
    evaluation_grid,
    evaluation_probes,
)
from gdnlab.stress import diversity_grid, pressure_grid, pressure_probes

ROOT = Path(__file__).resolve().parents[1] / "results"
NAMES = ("add", "gated_add", "delta", "gated_delta", "softmax")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    p.add_argument("--sample", type=int, default=0, help="zero-based test ID")
    p.add_argument("--keys", type=int, choices=(8, 32, 64), default=32)
    p.add_argument("--length", type=int, choices=(512, 1024, 2048))
    p.add_argument("--no-bind-init", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--edits", type=int, choices=(0, 1, 4), default=1)
    mode.add_argument("--reset", action="store_true")
    mode.add_argument(
        "--writes",
        type=int,
        choices=(0, 32, 128, 384),
        help="extra load (2048 tokens, one edit)",
    )
    p.add_argument(
        "--tail-keys",
        type=int,
        choices=(1, 8, 32, 96),
        help="distinct unrelated keys: requires --writes, 32 base keys",
    )
    a = p.parse_args(argv)
    if a.tail_keys is not None and (
        a.keys != 32 or a.writes is None or a.tail_keys > a.writes
    ):
        p.error("--tail-keys requires 32 base keys and at least that many extra writes")
    if a.writes is not None:
        if a.keys == 64 or a.length not in (None, 2048):
            p.error("load test uses 8/32 keys, 2048 tokens")
        a.length = 2048
    a.length = a.length or 512
    if a.reset:
        a.edits = 0
    return a


def token(x):
    return "UNKNOWN" if x == UNKNOWN else str(x)


def inspect(args):
    pressure = args.writes is not None
    grid, source = (
        (pressure_grid(), pressure_probes)
        if pressure
        else (evaluation_grid(), evaluation_probes)
    )
    restricted = args.tail_keys is not None and args.tail_keys < min(args.writes, 96)
    if restricted:
        grid = diversity_grid()
    i, c = next(
        (i, c)
        for i, c in enumerate(grid)
        if (c.keys, c.length, c.changes, c.reset, getattr(c, "writes", None))
        == (args.keys, args.length, args.edits, args.reset, args.writes)
        and (not restricted or c.tail_keys == args.tail_keys)
    )
    if not 0 <= args.sample < c.samples:
        raise ValueError(f"sample IDs in this condition: 0..{c.samples - 1}")
    probe = next(islice(source(c, split="test"), args.sample, None))
    key_a, key_b = probe.a.tokens[-1], probe.b.tokens[-1]
    events = []
    for t, sym in enumerate(probe.a.tokens[:-2]):
        if sym == RESET:
            events.append(f"{t}:RESET")
        if sym == WRITE:
            k, v = probe.a.tokens[t + 1 : t + 3]
            if k in (key_a, key_b):
                events.append(f"{t}:{'A' if k == key_a else 'B'}={v}")
    root = ROOT / "nobind" if args.no_bind_init else ROOT
    blob = root / ("diagnostics.json.gz" if pressure else "answers.json.gz")
    if restricted:
        blob = root / "diversity.json.gz"
    with gzip.open(blob) as f:
        data = json.load(f)
    lines = [
        f"Recorded predictions | seed {args.seed} | test ID {args.sample} | {c.length} tokens | {c.keys} base keys | bind={not args.no_bind_init}",
        f"A=key {key_a}, B=key {key_b}. Writes of interest (zero-based offset):",
        "  " + "   ".join(events),
    ]
    if pressure:
        lines.append(
            f"Plus {args.writes} unrelated writes in the tail; total length held fixed."
        )
    if args.tail_keys is not None:
        lines.append(f"Distinct unrelated keys: {args.tail_keys}.")
    truth = [probe.a.label, probe.b.label]
    if probe.control_a:
        truth.extend([probe.control_a.label, probe.control_b.label])
        diff = [
            i
            for i, (left, right) in enumerate(
                zip(probe.a.tokens, probe.control_a.tokens, strict=True)
            )
            if left != right
        ]
        if len(diff) != 1:
            raise ValueError("unpaired histories")
        lines.append(
            f"Control differs at position {diff[0]} only: {truth[2]} instead of {truth[0]}."
        )
    labels = ["A", "B", "ctrl A", "ctrl B"][: len(truth)]

    def row(name, items, comment):
        return f"{name:<14}" + "".join(f"{v:>9}" for v in items) + "    " + comment

    lines.append(row("model", labels, "outcome"))
    lines.append(row("expected", map(token, truth), "").rstrip())
    for name in NAMES:
        model = data[f"{name}-{args.seed}"]
        r = (model["pressure"] if pressure else model)[i][args.sample]
        if [*r[:2], *r[4:5]] != truth[:3]:
            raise ValueError("released label differs from regenerated fixture")
        pred = [*r[2:4], *r[5:]]
        errors = []
        if r[0] != r[2]:
            errors.append("stale A" if c.changes and r[2] == r[4] else "wrong A")
        if r[1] != r[3]:
            errors.append("B harmed" if c.changes and r[6] == r[1] else "wrong B")
        lines.append(row(name, map(token, pred), ", ".join(errors) or "both correct"))
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        print(inspect(parse()))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
