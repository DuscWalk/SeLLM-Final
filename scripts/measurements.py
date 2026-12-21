"""Rebuild measured CUDA and training tables from the portable archives, on CPU."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from gdnlab.data import TOKENS, Stories, curriculum, recall_batch
from gdnlab.evaluate import TEST_DIGEST, score
from gdnlab.probes import evaluation_grid
from scripts.archive import fingerprint, history_digest, load, require
from scripts.diagnose import DEV, PRESSURE, SWITCH
from gdnlab.stress import diversity_grid, pressure_grid
from scripts.diversity import NEW as DIVERSITY
from scripts.boundaries import BOUNDARY
from scripts.paired import ARCHS, SEEDS, table, unpack

LM = ("softmax", "delta", "gated_delta")
TRAIN = ("recall-123", "nobind-123", "lm-17", "lm-29-43")
EVAL = {
    "test-123": "answers.json.gz",
    "test-nobind": "nobind/answers.json.gz",
    "diag-123": "diagnostics.json.gz",
    "diagnose-nobind": "nobind/diagnostics.json.gz",
    "patch-123": "patches.json.gz",
    "factor-123": "factors.json.gz",
    "factor-nobind": "nobind/factors.json.gz",
    "keys-bind": "diversity.json.gz",
    "keys-nobind": "nobind/diversity.json.gz",
}
PILOTS = ("pilot-a02", "pilot-b02", "learn-a01")
SPEED = "speed-a01"


def same(x, y):
    require(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12), f"{x} != {y}")


def timing(rows):
    require(len(rows) == 50 and all(0 < x < math.inf for x in rows), "invalid timings")
    return float(np.median(rows)), float(np.percentile(rows, 95))


def latency(data):
    """Recompute both percentiles of every series, and verify analytical cache sizes."""
    expected = set(
        product(["operator"], ["torch", "triton"], [1, 8, 64, 256], [64, 128])
    )
    expected.update(product(["prefill", "decode"], LM, [1, 8], [128, 512, 2048, 8192]))
    require((data["warmups"], data["repeats"]) == (10, 50), "speed protocol")
    out = []
    for case in data["cases"]:
        kind, arch, b = case["kind"], case["arch"], case["batch"]
        n = case.get("context", case.get("dim"))
        key = (kind, arch, b, n)
        require(key in expected, f"unexpected or duplicate {key}")
        expected.remove(key)
        if kind == "operator":
            require(
                case["heads"] == 8
                and 0 <= case["output_error"] < 0.005
                and 0 <= case["state_error"] < 1e-5,
                "operator mismatch",
            )
        else:
            # Eight layers; KV is BF16. FP32 matrix state plus BF16 FIR history.
            size = (
                8
                * b
                * (
                    2 * 512 * n * 2
                    if arch == "softmax"
                    else 8 * 64 * 64 * 4 + 9 * 512 * 2
                )
            )
            require(case["cache_bytes"] == size, "cache accounting")
        require(
            0 < case["base_allocated"] <= case["allocated"] <= case["reserved"],
            "memory accounting",
        )
        require(
            case["peak_increment"] == case["allocated"] - case["base_allocated"],
            "peak memory increment",
        )
        row = {k: v for k, v in case.items() if not isinstance(v, dict)}
        row.update({"first_" + k: v for k, v in case["first"].items()})
        for name in ("wall", "cuda"):
            values = case[name]
            for k, got in zip(
                ("median_ms", "p95_ms"), timing(values["raw_ms"]), strict=True
            ):
                same(got, values[k])
                row[f"{name}_{k}"] = got
        out.append(row)
    require(not expected, "missing benchmark cases")
    return out


def cuda_checks(runs):
    out = []
    for rid in PILOTS[:2]:
        for event in runs[rid]["events.jsonl"]:
            kind = event["event"]
            if kind not in ("fla_check", "cache_check", "decode_check"):
                continue
            row = dict(
                run=rid, check=kind, arch=event.get("arch"), delta=event.get("delta")
            )
            if kind == "fla_check":
                values = {k: v["relative_l2"] for k, v in event["errors"].items()}
                require(len(values) == 8 and max(values.values()) < 0.04, "FLA errors")
            elif kind == "cache_check":
                values = {k: event[k] for k in ("prefix", "decode")}
                require(
                    values["prefix"] < 0.025 and values["decode"] < 0.08, "cache errors"
                )
            else:
                values = {k: event[k] for k in ("state", "output")}
                require(
                    values["state"] < 1e-5 and values["output"] < 0.005, "decode errors"
                )
            out.append({**row, **values})
    require(len(out) == 14, "GPU checks")
    return out


@lru_cache(maxsize=None)
def expected_steps(task, seed):
    if task == "lm":
        return [(1024, TOKENS)] * 3052
    stages = [curriculum(seed, i) for i in range(1024)]
    return [(s.length, TOKENS // s.length * s.queries) for s in stages]


def stream_digest(task, seed, stories=None):
    """Replay IDs, targets and shuffle order; no model is created or executed."""
    h = sha256()
    corpus = Stories(stories, seed) if task == "lm" else None
    if corpus is not None:
        require(
            corpus.manifest == json.loads(Path("configs/stories.json").read_text()),
            "unexpected corpus",
        )
    for i in range(len(expected_steps(task, seed))):
        for x in corpus.batch(i) if corpus else recall_batch(seed, i):
            h.update(np.ascontiguousarray(x, dtype="<u2"))
    return h.hexdigest()


def train_tables(run):
    req, result = run["request.json"], run["result.json"]
    p = req["plan"]
    task = p["task"]
    lm = task == "lm"
    n = 3052 if lm else 1024
    require(
        (p["mode"], p["steps"], p["lr"], p["validation_every"])
        == ("train", n, 0.0015 if lm else 0.002, 256),
        "training schedule",
    )
    require(p["init"] == (req["id"] != "nobind-123"), "wrong initialization flag")
    tag = "lm" if lm else "bind" if p["init"] else "nobind"
    headers, curves = [], []
    first, dev = {}, defaultdict(list)
    for e in run["events.jsonl"]:
        if e["event"] == "dev":
            dev[e["model"]].append(e)
        elif e["event"] == "first":
            first[e["model"]] = e
    for entry in result["completed"]:
        model = entry["model"]
        arch, seed = model.split("-")
        seed = int(seed)
        prefix = dict(group=tag, arch=arch, seed=seed, run=req["id"])
        require(req["parameter_counts"][arch] == entry["parameters"], "parameter check")
        require(
            run["manifest"][model + ".pt"]["sha256"] == entry["weight_sha256"],
            "saved weight hash",
        )
        steps = run[model + ".jsonl"]
        require(
            [s["step"] for s in steps] == list(range(1, n + 1)), "non-contiguous steps"
        )
        require(
            [(s["length"], s["targets"]) for s in steps] == expected_steps(task, seed),
            "length or supervision changed",
        )
        require(
            entry["train_tokens"] == TOKENS * n
            and entry["targets"] == sum(s["targets"] for s in steps),
            "token count",
        )
        require(
            all(
                0 <= s["loss"] < math.inf
                and 0 <= s["grad_norm"] < math.inf
                and 0 < s["seconds"] < math.inf
                for s in steps
            ),
            "invalid update",
        )
        require(
            entry["final_loss"] == steps[-1]["loss"]
            and entry["final_accuracy"] == steps[-1]["accuracy"],
            "last step",
        )
        seconds = [s["seconds"] for s in steps]
        steady = entry["steady"]
        warm = seconds[11:]
        same(first[model]["seconds"], seconds[0])
        same(entry["train_seconds"], sum(seconds))
        same(entry["end_to_end_tokens_s"], n * TOKENS / entry["total_seconds"])
        same(steady["seconds"], sum(warm))
        same(steady["tokens_s"], len(warm) * TOKENS / sum(warm))
        same(steady["median_ms"], 1000 * np.median(warm))
        same(steady["p95_ms"], 1000 * np.percentile(warm, 95))
        require(
            steady["steps"] == len(warm)
            and entry["total_seconds"] >= sum(seconds)
            and 0 < entry["allocated"] <= entry["reserved"],
            "training accounting",
        )
        require(
            [e["step"] for e in dev[model]] == [*range(256, n, 256), n],
            "missing dev validation",
        )
        for e in dev[model]:
            m, step = e["metrics"], e["step"]
            row = dict(
                **prefix,
                step=step,
                train_tokens=step * TOKENS,
                update_seconds=sum(seconds[:step]),
                validation_s=m["seconds"],
            )
            if lm:
                require(
                    m["tokens"] == (6190593 if step == n else 131072),
                    "wrong validation stream",
                )
                same(m["ppl"], math.exp(m["nll"]))
                row.update(nll=m["nll"], ppl=m["ppl"], validation_tokens=m["tokens"])
            else:
                require(
                    m["split"] == "dev"
                    and m["sha256"]
                    == "3c553b41cdddeff068ab33b8e98cd7f3e6479091ab9f11b96f6f609f2d9e6b23",
                    "wrong recall dev fixture",
                )
                for name, cond in zip(
                    ("recall8", "edit32", "reset8"), m["conditions"], strict=True
                ):
                    row[name] = cond["metrics"]["joint_accuracy"]
            curves.append(row)
        headers.append(
            dict(
                **prefix,
                **{k: v for k, v in entry.items() if k not in ("steady", "model")},
                first_seconds=seconds[0],
                **{f"steady_{k}": v for k, v in steady.items()},
                **({k: m[k] for k in ("nll", "ppl", "tokens")} if lm else {}),
            )
        )
    return headers, curves


def rebuild(rows, grid, split, digest):
    conditions = [
        dict(condition=asdict(c), metrics=score(c, r), answers=r)
        for c, r in zip(grid, rows, strict=True)
    ]
    return dict(split=split, sha256=digest, conditions=conditions)


def check_prediction_bytes(run, name, data, mode):
    """Reconstruct each original GPU JSON from compact arrays and generated scores."""
    suffix = "diagnostic" if mode == "diagnose" else mode
    file = f"{name}-{suffix}.json"
    if mode == "test":
        raw = rebuild(data, evaluation_grid(), "test", TEST_DIGEST)
        raw["seconds"] = run["evaluation_s"][file]
    elif mode in ("diagnose", "diversity"):
        raw = dict(data)
        grid, digest = (
            (diversity_grid(), DIVERSITY)
            if mode == "diversity"
            else (pressure_grid(), PRESSURE)
        )
        raw["pressure"] = rebuild(data["pressure"], grid, "test", digest)
        if "interventions" in data:
            raw["interventions"] = {
                k: rebuild(v, DEV, "dev", SWITCH)
                for k, v in data["interventions"].items()
            }
    else:
        raw = data
    text = (
        json.dumps(raw, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    require(
        fingerprint(text.encode()) == run["manifest"][file],
        f"reconstructed {file} differs from GPU manifest",
    )


def verify_evaluation(run, training, data):
    p = run["request.json"]["plan"]
    ref = training["request.json"]
    require(
        ref["id"] == p["source"]
        and all(p[k] == ref["plan"][k] for k in ("task", "steps", "init", "seeds")),
        "checkpoint source changed",
    )
    records = run["result.json"]["completed"]
    require(
        len(records) == len(data) and {r["model"] for r in records} == set(data),
        "incomplete checkpoint grid",
    )
    for r in records:
        name = r["model"]
        digest = training["manifest"][name + ".pt"]["sha256"]
        require(r["weight_sha256"] == digest, f"different checkpoint: {name}")
        check_prediction_bytes(run, name, data[name], p["mode"])
        if p["mode"] == "test":
            require(r["test_sha256"] == TEST_DIGEST, "unexpected split")
            require(
                score(next(evaluation_grid()), data[name][0]) == r["primary"],
                "primary differs from GPU result",
            )
        else:
            require(data[name]["weight_sha256"] == digest, "diagnostic checkpoint")
            if p["mode"] == "diversity":
                require(r["pressure_sha256"] == DIVERSITY, "diversity grid")
            elif p["mode"] == "diagnose":
                require(r["pressure_sha256"] == PRESSURE, "pressure grid")
            else:
                require(
                    p["mode"] in ("patch", "factor")
                    and r["sha256"] == data[name]["sha256"],
                    "patch grid",
                )


def check_streams(headers, streams=False, stories=None):
    seen = defaultdict(set)
    cells = []
    for r in headers:
        group, seed = r["group"], r["seed"]
        task = "lm" if group == "lm" else "recall"
        seen[task, seed].add(r["data_sha256"])
        cells.append((group, seed, r["arch"]))
    expected = [*product(["bind", "nobind"], SEEDS, ARCHS), *product(["lm"], SEEDS, LM)]
    require(sorted(cells) == sorted(expected), "training matrix")
    for (task, seed), digests in seen.items():
        require(
            len(digests) == 1, f"{task}-{seed}: data order differs between variants"
        )
        if (streams and task == "recall") or (stories and task == "lm"):
            require(
                stream_digest(task, seed, stories) in digests, "replayed stream differs"
            )
    require(len({next(iter(v)) for v in seen.values()}) == 6, "reused shuffle seed")


def compute(root, output, *, streams=False, stories=None, history=False):
    runs = {
        n: load(root / "raw", n)
        for n in PILOTS + TRAIN + tuple(EVAL) + (SPEED,) + BOUNDARY
    }
    records = []
    for rid, d in runs.items():
        req, result = d["request.json"], d["result.json"]
        p = req["plan"]
        env = result["env"]
        if history:
            require(
                history_digest(req["git"]) == req["source_sha256"],
                "source tree changed",
            )
        require(
            "A100" in env["device"]
            and (rid in PILOTS or env["gpu_bytes"] >= 70 * 2**30),
            "wrong GPU",
        )
        if p["task"] == "lm":
            require(
                req["stories"] == json.loads(Path("configs/stories.json").read_text()),
                "tokenizer or split changed",
            )
        records.append(
            dict(
                run=rid,
                mode=p["mode"],
                task=p["task"],
                git=req["git"],
                source_sha256=req["source_sha256"],
                **env,
                started=result["started"],
                ended=result["ended"],
                elapsed_s=result["seconds"],
                timeout_s=req["seconds"],
            )
        )
    prediction_count = 0
    for name, file in EVAL.items():
        d = runs[name]
        data = unpack(root / file)
        plan = d["request.json"]["plan"]
        require(
            plan["init"] == (not file.startswith("nobind/")), "wrong initialization"
        )
        verify_evaluation(d, runs[plan["source"]], data)
        prediction_count += len(data)
    headers, curves = [], []
    for name in TRAIN:
        hdr, c = train_tables(runs[name])
        headers.extend(hdr)
        curves.extend(c)
    check_streams(headers, streams, stories)
    require(
        sum(h["train_tokens"] for h in headers) == 2 * 503316480 + 900071424,
        "position budget",
    )
    table(output / "runs.csv", records)
    table(output / "training.csv", headers)
    table(output / "learning.csv", curves)
    table(output / "speed.csv", latency(runs[SPEED]["speed.json"]))
    table(output / "gpu_checks.csv", cuda_checks(runs))
    print(
        f"Verified {len(headers)} final trainings, {len(curves)} validations, 6 streams, {prediction_count} synthetic checkpoint uses, 64 timing series."
    )
    return prediction_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument(
        "--history",
        action="store_true",
        help="Also audit the SHA-256 of each historical revision",
    )
    p.add_argument(
        "--streams",
        action="store_true",
        help="Also regenerate every synthetic training batch",
    )
    p.add_argument(
        "--stories",
        type=Path,
        help="Also replay all shuffled LM batches from this token directory",
    )
    args = p.parse_args()
    compute(
        args.root,
        args.root,
        streams=args.streams,
        stories=args.stories,
        history=args.history,
    )


if __name__ == "__main__":
    main()
