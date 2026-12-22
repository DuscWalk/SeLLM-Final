"""One-command offline verification & replay for all B-R tables, CIs, and figures.

Usage:
    python -m scripts.replay_br
    python -m scripts.replay_br --figures docs/figures

Zero GPU, zero weights, zero raw corpus, zero cloud access required.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdnlab.model import Config, parameter_count  # noqa: E402
from gdnlab.stats_br import (  # noqa: E402
    multi_seed_bootstrap,
    paired_doc_bootstrap,
    paired_pressure_auc_bootstrap,
)
from gdnlab.sys_br import logical_cache_bytes  # noqa: E402

RESULTS = ROOT / "results" / "br"


def verify_parameter_counts() -> None:
    expected = {
        ("50m", "gated_delta", "none"): 49_991_800,
        ("50m", "delta", "none"): 49_971_240,
        ("50m", "gated_add", "none"): 49_991_800,
        ("50m", "softmax", "none"): 49_971_200,
        ("50m", "hybrid_h1", "none"): 49_981_500,
        ("50m", "gated_delta", "no_conv"): 49_930_360,
        ("50m", "gated_delta", "no_gate"): 47_370_360,
        ("50m", "gated_delta", "l1_norm"): 49_991_800,
        ("125m", "gated_delta", "none"): 125_214_936,
        ("125m", "softmax", "none"): 124_993_536,
        ("125m", "hybrid_h1", "none"): 125_104_236,
    }
    for (scale, arch, abl), count in expected.items():
        actual = parameter_count(Config.for_br(scale, arch, ablation=abl))
        assert actual == count, f"{scale} {arch} {abl}: {actual} != {count}"
    print(
        f"[PASS] Parameter counts verified across {len(expected)} B-R configurations."
    )


def verify_lm_primary_endpoint() -> dict:
    with gzip.open(RESULTS / "fineweb_test_docs.json.gz", "rb") as f:
        data = json.loads(f.read())
    saved = json.loads((RESULTS / "lm_primary_endpoint.json").read_text())
    tokens = np.array(data["tokens"], dtype=np.float64)
    seeds = (1101, 1202, 1303)
    gdn = np.array(
        [data["nll_sums"][f"gated_delta-{s}"] for s in seeds], dtype=np.float64
    )
    delta = np.array([data["nll_sums"][f"delta-{s}"] for s in seeds], dtype=np.float64)
    recomputed = multi_seed_bootstrap(gdn, delta, tokens, n_resamples=10000, seed=7401)
    sp = saved["primary"]
    assert recomputed["tier"] == sp["tier"] == "I"
    assert len(tokens) == sp["documents"] == 4206
    for k in ("mean", "variance", "sd", "ci_low", "ci_high"):
        assert isclose(recomputed[k], sp[k], abs_tol=1e-12), (k, recomputed[k], sp[k])
    for a, b in zip(recomputed["per_seed"], sp["per_seed"], strict=True):
        assert isclose(a, b, abs_tol=1e-12)
    for other in ("delta", "gated_add", "softmax", "hybrid_h1"):
        r = paired_doc_bootstrap(
            data["nll_sums"]["gated_delta-1101"],
            data["nll_sums"][f"{other}-1101"],
            tokens,
            n_resamples=10000,
            seed=7401,
        )
        s = saved["seed1101_pairs"][f"gated_delta-{other}"]
        for k in ("delta", "ci_low", "ci_high"):
            assert isclose(r[k], s[k], abs_tol=1e-12)
    print(
        f"[PASS] Primary LM endpoint replayed (4,206 docs, 10,000 resamples, seed 7401): "
        f"Δ={recomputed['mean']:+.6f} ± {recomputed['sd']:.6f}, "
        f"95% CI [{recomputed['ci_low']:+.6f}, {recomputed['ci_high']:+.6f}] → TIER {recomputed['tier']}."
    )
    return recomputed


def verify_recall_v2b_bootstrap() -> dict:
    with gzip.open(RESULTS / "recall_v2b_pressure_pairs.json.gz", "rb") as f:
        packed = json.loads(f.read())
    saved = json.loads((RESULTS / "recall_v2b_contrasts.json").read_text())
    seeds = ("4101", "4202", "4303")
    for key, s in saved.items():
        a, b = key.split("_minus_")
        ga = np.array([packed[a][sd] for sd in seeds], dtype=np.float64)
        gb = np.array([packed[b][sd] for sd in seeds], dtype=np.float64)
        r = paired_pressure_auc_bootstrap(ga, gb, n_resamples=10000, seed=7404)
        for field in ("mean", "sd", "equal_weight_mean_diff", "ci_low", "ci_high"):
            assert isclose(r[field], s[field], abs_tol=1e-12), (
                key,
                field,
                r[field],
                s[field],
            )
    main = saved["gated_delta_minus_delta"]
    print(
        f"[PASS] Recall v2b pressure AUC replayed (3 seeds × 512 pairs, seed 7404): "
        f"GDN − DeltaNet = {main['mean']:+.4f} ± {main['sd']:.4f}, "
        f"95% CI [{main['ci_low']:+.4f}, {main['ci_high']:+.4f}]."
    )
    return main


def verify_sys_125m() -> None:
    p = RESULTS / "sys_125m_cells.csv"
    if not p.exists():
        print("[SKIP] results/br/sys_125m_cells.csv not yet present.")
        return
    with p.open() as f:
        rows = list(csv.DictReader(f))
    steps_map = {"prefill": 0, "decode_1": 1, "decode_128": 128}
    for r in rows:
        cfg = Config.for_br("125m", r["arch"])
        expected = logical_cache_bytes(
            cfg, int(r["batch"]), int(r["length"]) + steps_map[r["op"]]
        )
        assert int(r["logical_cache_bytes"]) == expected, (
            r["arch"],
            r["batch"],
            r["length"],
            r["op"],
        )
    passed = sum(r["status"] == "ok" for r in rows)
    na = sum(r["status"] == "na" for r in rows)
    failed = sum(r["status"] == "failed" for r in rows)
    print(
        f"[PASS] 125M E0–E3 system profile verified: {len(rows)} cells (ok={passed}, na={na}, failed={failed})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures", type=Path, help="optional directory to regenerate all B-R figures"
    )
    args = parser.parse_args()
    verify_parameter_counts()
    verify_lm_primary_endpoint()
    verify_recall_v2b_bootstrap()
    verify_sys_125m()
    if args.figures is not None:
        from scripts.figures_br import generate_all

        made = generate_all(args.figures)
        print(f"[PASS] Regenerated {len(made)} figures into {args.figures}.")


if __name__ == "__main__":
    main()
