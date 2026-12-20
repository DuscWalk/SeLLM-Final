"""Verify the fixed-length pressure test, gate readouts and inference ablations."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from gdnlab.evaluate import score
from gdnlab.probes import Condition, evaluation_grid
from gdnlab.stress import pressure_grid, pressure_probes
from scripts.paired import (
    ARCHS,
    SEEDS,
    comparisons,
    fixture,
    pack,
    table,
    unpack,
    validate_answers,
    validate_grid,
)

PRESSURE = "e1d875aa03134699e513be0828694163b03e7acdd40d9046ae1e918ae3e114af"
SWITCH = "d64b12ece81f6045574b16cd2854ee5b641b74454038b5293de4df6a44038aab"
SWITCHES = ("none", "decay", "delta")
DEV = [Condition(32, t, int(not r), r, 128) for r in (False, True) for t in (512, 2048)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def extract(path):
    data = {}
    for file in sorted(path.glob("*-diagnostic.json")):
        raw = json.loads(file.read_text())
        name = raw["model"]
        require(file.name == f"{name}-diagnostic.json", "model label")
        raw["pressure"] = validate_grid(
            raw["pressure"], pressure_grid(), "test", PRESSURE
        )
        for k, v in raw.get("interventions", {}).items():
            raw["interventions"][k] = validate_grid(v, DEV, "dev", SWITCH)
        data[name] = raw
    return data


def mean(v, *, log=False):
    x = np.asarray(v)
    require(x.shape == (4,) and np.isfinite(x).all(), "expected four heads")
    require(np.max(x) <= 0 if log else (x.min() >= 0 and x.max() <= 1), "invalid gates")
    return float(x.mean())


def gate_rows(raw, arch, seed):
    require(len(raw) == 2, "expected with/without RESET")
    for reset, case in enumerate(raw):
        require(case["keys"] == 32 and case["reset"] is bool(reset), "gate condition")
        require(len(case["layers"]) == 3, "layer count")
        for layer, g in enumerate(case["layers"], start=1):
            values = g["by_type"]
            types = {"key", "value", "ask", "write", "noise"} | (
                {"reset"} if reset else set()
            )
            require(
                set(values) == types
                and sum(v["count"] for v in values.values()) == 64 * 512,
                "token partition",
            )
            row = dict(
                arch=arch,
                seed=seed,
                reset=bool(reset),
                layer=layer,
                survival=mean(g["mean_survival"]),
                log_survival=mean(g["mean_log_survival"], log=True),
            )
            for k in sorted(types):
                v = values[k]
                require(
                    v["count"] > 0 and (k not in {"ask", "reset"} or v["count"] == 64),
                    "token count",
                )
                for field in ("alpha", "beta", "log_alpha"):
                    row[f"{k}_{field}"] = mean(v[field], log=field.startswith("log"))
            if arch in ("add", "delta"):
                require(
                    row["survival"] == 1 and row["log_survival"] == 0, "ungated decay"
                )
            yield row


def compute(data, baseline, output):
    p_hash, p_labels = fixture(pressure_grid(), source=pressure_probes)
    s_hash, s_labels = fixture(DEV, split="dev")
    require(p_hash == PRESSURE and s_hash == SWITCH, "changed diagnostic inputs")
    plain = {
        c.keys: i
        for i, c in enumerate(evaluation_grid())
        if c.length == 2048 and c.changes == 1
    }
    require(set(data) == set(baseline), "incomplete diagnostics")
    pressure, gates, switches = {}, [], []
    for seed in SEEDS:
        for arch in ARCHS:
            name = f"{arch}-{seed}"
            raw = data[name]
            require(raw["model"] == name, "model id mismatch")
            answers = pressure[name] = raw["pressure"]
            validate_answers(answers, p_labels)
            for c, group in zip(pressure_grid(), answers, strict=True):
                if c.writes == 0:
                    require(
                        group == baseline[name][plain[c.keys]],
                        "zero-load replay differs from main test",
                    )
            if arch != "softmax":
                gates.extend(gate_rows(raw["gates"], arch, seed))
            if arch != "gated_delta":
                continue
            for switch in SWITCHES:
                groups = raw["interventions"][switch]
                validate_answers(groups, s_labels)
                for c, group in zip(DEV, groups, strict=True):
                    switches.append(
                        dict(seed=seed, disabled=switch, **asdict(c), **score(c, group))
                    )
    rows, effects, _ = comparisons(pressure, pressure_grid())
    table(output / "pressure.csv", rows)
    table(output / "pressure_contrasts.csv", effects)
    table(output / "gates.csv", gates)
    table(output / "interventions.csv", switches)
    print(
        f"Verified {len(rows)} pressure cells, {len(switches)} interventions, {len(gates)} layer summaries; exact zero-load replay."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Raw diagnostic artifact directory (optional)",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    blob = args.output / "diagnostics.json.gz"
    data = extract(args.path) if args.path else unpack(blob)
    compute(data, unpack(args.output / "answers.json.gz"), args.output)
    if args.path:
        # Keep the worker's key order for byte-exact reconstruction.
        pack(blob, data, sort_keys=False)


if __name__ == "__main__":
    main()
