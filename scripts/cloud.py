"""Offline by default. --execute starts a single, fixed-time, ephemeral Modal job."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from gdnlab.model import (
    ARCHS,
    BR_LM_ARCHS,
    BR_SIZES,
    LM_ARCHS,
    RECALL_SCALES,
    parameter_count,
)
from gdnlab.train import BR_LM_STEPS, PILOT_STEPS, Plan, SEEDS, digest_file, write_json

VOLUME = "sellm-gdn-v1"
PACKAGES = (
    "torch==2.11.0",
    "numpy==2.4.4",
    "triton==3.6.0",
    "fla-core==0.6.2",
    "einops==0.8.2",
    "packaging==26.0",
)


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "pilot",
            "learn",
            "train",
            "test",
            "diagnose",
            "diversity",
            "patch",
            "factor",
            "boundary",
            "speed",
            "sys_125m",
            "eval_br",
            "eval_recall_v2",
            "get",
            "upload",
        ),
    )
    p.add_argument("--task", choices=("recall", "lm"))
    p.add_argument("--scale", type=str.lower, choices=BR_SIZES)
    p.add_argument(
        "--shapes", nargs="+", metavar="BxL", help="sys_125m: e.g. 1x2048 8x4096"
    )
    p.add_argument(
        "--reps",
        action="append",
        metavar="OP:WARMUP,WALL,EVENT",
        help="sys_125m: override counts per operation, e.g. prefill:5,20,20",
    )
    variants = ("no_conv", "no_gate", "l1_norm")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ablation", choices=("none", *variants))
    group.add_argument("--ablations", nargs="+", choices=variants)
    p.add_argument(
        "--targets-file", type=Path, help="JSON array of final B-R checkpoints"
    )
    p.add_argument("--retrieval-file", type=Path, help="frozen B-R retrieval recipe")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--resume-from")
    p.add_argument("--checkpoint-every", type=int)
    p.add_argument("--corpus", help="B-R corpus directory relative to the volume root")
    p.add_argument("--id", required=True, help="Unique run ID, never overwritten")
    p.add_argument("--gpu", choices=("A100-40GB", "A100-80GB", "H100!"))
    p.add_argument(
        "--hourly", type=float, help="Total estimated USD per GPU hour including host"
    )
    p.add_argument("--seconds", type=int)
    p.add_argument("--archs", nargs="+", choices=ARCHS + ("hybrid_h1",))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--source", default="")
    p.add_argument("--validation-every", type=int)
    p.add_argument("--no-bind-init", action="store_true")
    p.add_argument(
        "--weights", action="store_true", help="also download final checkpoints"
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="opt into remote access and paid computation",
    )
    a = p.parse_args(argv)
    if a.seconds is None:
        a.seconds = 3600 if a.mode == "sys_125m" else 600
    if a.mode == "sys_125m":
        if a.scale != "125m" or a.task not in (None, "lm") or a.corpus or a.source:
            p.error("sys_125m requires --scale 125m and synthetic inputs")
    elif a.shapes or a.reps:
        p.error("--shapes and --reps require sys_125m")
    if a.retrieval_only and (a.mode != "eval_br" or not a.retrieval_file):
        p.error("--retrieval-only requires eval_br and --retrieval-file")
    if a.retrieval_file and a.mode != "eval_br":
        p.error("--retrieval-file requires eval_br")
    if a.mode in ("eval_br", "eval_recall_v2"):
        lm = a.mode == "eval_br"
        if (
            a.scale not in (("50m",) if lm else RECALL_SCALES)
            or (lm and a.gpu != "A100-80GB")
            or a.targets_file is None
            or a.task not in (None, "lm" if lm else "recall")
        ):
            p.error(
                f"{a.mode} requires a matching --scale, A100-80GB and --targets-file PATH"
            )
        if (
            a.archs
            or a.seeds
            or a.source
            or a.steps is not None
            or a.lr is not None
            or a.ablation not in (None, "none")
        ):
            p.error(
                f"{a.mode} uses only the checkpoint specifications in --targets-file"
            )
    elif a.targets_file:
        p.error("--targets-file requires eval_br or eval_recall_v2")
    if a.ablations:
        if (a.mode, a.scale) != ("pilot", "50m"):
            p.error("--ablations requires pilot --scale 50m")
        if len(set(a.ablations)) != len(a.ablations):
            p.error("duplicate --ablations")
        if a.archs and a.archs != ["gated_delta"]:
            p.error("--ablations requires gated_delta")
        a.ablation = a.ablations[0]
    if a.scale:
        if a.mode not in (
            "pilot",
            "train",
            "eval_br",
            "eval_recall_v2",
            "sys_125m",
        ) or a.gpu not in (
            None,
            "A100-80GB",
        ):
            p.error("B-R requires pilot, train, evaluation or sys_125m on A100-80GB")
        a.gpu = "A100-80GB"
        a.task = a.task or ("recall" if a.scale in RECALL_SCALES else "lm")
        a.ablation = a.ablation or "none"
        if a.task == "recall" and a.corpus is not None:
            p.error("synthetic data has no LM corpus")
        if a.resume_from is not None or a.checkpoint_every is not None:
            if a.mode != "train" or (
                a.checkpoint_every is not None and a.checkpoint_every < 1
            ):
                p.error("expected B-R training and a positive checkpoint interval")
        for path in (a.resume_from, a.corpus):
            if path is not None and (
                not path or Path(path).is_absolute() or ".." in Path(path).parts
            ):
                p.error("expected a volume-relative path")
        if a.scale in RECALL_SCALES:
            if a.validation_every not in (None, 128):
                p.error("recall_v2 requires dev every 128 steps")
            a.validation_every = 128
    elif any(
        v is not None for v in (a.ablation, a.resume_from, a.checkpoint_every, a.corpus)
    ):
        p.error("B-R options require --scale")
    a.gpu = a.gpu or "A100-40GB"
    a.task = a.task or "recall"
    if a.validation_every is None:
        a.validation_every = 256
    for label in (a.id, a.source or a.id):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,63}", label):
            p.error("use 3–64 lowercase letters, hyphens, digits for run IDs")
    if not 90 <= a.seconds <= 10800 or (a.mode == "pilot" and a.seconds > 600):
        p.error("timeout must be 90–10800 s; at most 600 s for pilots")
    if a.mode not in ("get", "upload") and a.execute and not a.hourly:
        p.error("supply the live --hourly rate incl. CPU and memory before executing")
    if a.hourly is not None and not (math.isfinite(a.hourly) and a.hourly > 0):
        p.error("rate must be positive and finite")
    return a


def request_for(a):
    if a.mode in ("get", "upload"):
        return {"action": a.mode, "id": a.id}
    choices = ARCHS if a.task == "recall" else LM_ARCHS
    seeds = (101,) if a.mode in ("pilot", "learn") else SEEDS
    if a.mode == "speed":
        seeds = (17,)
    steps = PILOT_STEPS if a.mode == "pilot" else (1024 if a.task == "recall" else 3052)
    lr = 0.002 if a.task == "recall" else 0.0015
    br = {}
    if getattr(a, "scale", None):
        br = dict(scale=a.scale, ablation=a.ablation)
        if a.mode in ("eval_br", "eval_recall_v2"):
            if a.mode == "eval_br":
                from gdnlab.eval_br import validate_targets
            else:
                from gdnlab.eval_recall_v2 import validate_targets
            targets = json.loads(a.targets_file.read_bytes())
            validate_targets(targets)
            if a.retrieval_only:
                targets = [t for t in targets if t["run_retrieval"]]
                validate_targets(targets)
            choices = tuple(dict.fromkeys(t["arch"] for t in targets))
            seeds = tuple(dict.fromkeys(t["seed"] for t in targets))
            steps = BR_LM_STEPS if a.mode == "eval_br" else 3072
        elif a.mode == "sys_125m":
            from gdnlab import sys_br

            choices, seeds, steps = sys_br.ARCHS, (sys_br.WEIGHT_SEED,), 1
        elif a.scale == "125m":
            choices = ("softmax", "gated_delta", "hybrid_h1")
            if a.mode != "pilot" or not set(a.archs or ()) <= set(choices):
                raise ValueError("125M is restricted to P3 probes")
            seeds = (9003,)
        elif a.scale in RECALL_SCALES:
            seeds = (9002,) if a.mode == "pilot" else (4101, 4202, 4303)
            if a.mode == "train":
                steps = 3072
        elif a.ablation != "none":
            choices = ("gated_delta",)
            seeds = (9002,) if a.mode == "pilot" else (1101,)
            if a.mode == "train":
                steps = 2441
        else:
            choices = BR_LM_ARCHS if a.mode == "pilot" else ("gated_delta", "delta")
            seeds = (9001,) if a.mode == "pilot" else (1101, 1202, 1303)
            if a.mode == "train":
                steps = 12207
                if not set(a.archs or ()) <= set(choices):
                    seeds = (1101,)
        if a.ablation != "none" and a.scale != "50m":
            raise ValueError("ablations require 50M")
        if a.seeds and not set(a.seeds) <= set(seeds):
            raise ValueError("unexpected seed for B-R configuration")
        if a.lr is not None and a.lr != lr:
            raise ValueError("B-R learning rate is frozen")
        if a.steps is not None and a.steps > steps:
            raise ValueError("B-R step cap exceeded")
        if a.resume_from and (
            len(a.archs or choices) != 1 or len(a.seeds or seeds) != 1
        ):
            raise ValueError("resume exactly one architecture and seed")
    plan = Plan(
        a.mode,
        a.task,
        tuple(a.archs or choices),
        tuple(a.seeds or seeds),
        a.steps if a.steps is not None else steps,
        lr if a.lr is None else a.lr,
        not (br or a.no_bind_init),
        a.source,
        a.validation_every,
        **br,
    )
    if (
        a.gpu == "H100!"
        and plan.mode in ("train", "pilot", "learn")
        and any(arch != "softmax" for arch in plan.archs)
    ):
        raise ValueError(
            "Pinned FLA/Triton 3.6 gated backward is unsupported on Hopper. Use A100."
        )
    src = sorted(Path("gdnlab").glob("*.py")) + [Path("scripts/cloud.py")]
    h = sha256()
    for path in src:
        h.update(path.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    req = dict(
        id=a.id,
        gpu=a.gpu,
        seconds=a.seconds,
        plan=asdict(plan),
        python="3.13",
        packages=PACKAGES,
        git=revision.stdout.strip() or "source-archive",
        source_sha256=h.hexdigest(),
        parameter_counts={
            arch: parameter_count(plan.config(arch)) for arch in plan.archs
        },
    )
    if br:
        if a.mode in ("eval_br", "eval_recall_v2"):
            req["targets"] = targets
        if a.mode == "eval_br":
            if a.retrieval_only:
                req["retrieval_only"] = True
            if a.retrieval_file or any(t["run_retrieval"] for t in targets):
                from gdnlab.retrieval_br import materialize

                recipe = a.retrieval_file or Path("configs/br_retrieval_1k2k.json")
                req["retrieval"] = json.loads(recipe.read_bytes())
                materialize(req["retrieval"])
        if a.ablations:
            req["ablations"] = list(a.ablations)
        if a.mode == "sys_125m":
            req.update(sys_br.options(a.shapes, a.reps))
        elif a.task == "lm" and not a.retrieval_only:
            req["corpus"] = a.corpus or "fineweb-edu"
        if a.resume_from is not None:
            req["resume_from"] = a.resume_from
        if a.checkpoint_every is not None:
            req["checkpoint_every"] = a.checkpoint_every
    elif a.task == "lm":
        req["stories"] = json.loads(Path("configs/stories.json").read_text())
    return req


def app_for(req):
    import modal

    app = modal.App("sellm-gdn-" + req["id"])
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version=req["python"])
        .pip_install(*req["packages"])
        .env({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"})
        .run_commands(
            'python -c "import torch, triton, numpy, einops; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; from fla.ops.simple_gla import chunk_simple_gla"'
        )
        .add_local_python_source("gdnlab")
    )

    @app.function(
        image=image,
        env={"TRITON_CACHE_DIR": "/tmp/gdn-kernels"},
        gpu=req["gpu"],
        volumes={"/exp": volume},
        cpu=(2.0, 2.0),
        memory=(8192, 8192),
        min_containers=0,
        max_containers=1,
        scaledown_window=2,
        retries=0,
        timeout=req["seconds"],
        startup_timeout=120,
        single_use_containers=True,
        serialized=True,
        include_source=False,
    )
    def worker(spec):
        from gdnlab.worker import run

        return run("/exp", spec, volume.commit)

    return app, worker, volume


def fetch(volume, run_id, weights=False, expected=None, base=Path("artifacts")):
    root = base / run_id
    root.mkdir(parents=True, exist_ok=True)
    data = b"".join(volume.read_file(f"{run_id}/files.json"))
    files = json.loads(data)
    if expected is not None and files != expected:
        raise ValueError("remote manifest differs from function result")
    if not {"request.json", "result.json", "events.jsonl"} <= set(files):
        raise ValueError("missing required outputs")
    for name, metadata in files.items():
        if not re.fullmatch(
            r"[a-z0-9_-]+\.(?:json|jsonl|pt|resume(?:\.prev)?\.pt|from-[0-9]+\.jsonl)",
            name,
        ):
            raise ValueError(f"unexpected artifact name {name}")
        if name.endswith(".pt") and not weights:
            continue
        path = root / name
        if path.exists() and digest_file(path) == metadata["sha256"]:
            continue
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            for chunk in volume.read_file(f"{run_id}/{name}"):
                f.write(chunk)
        if (
            tmp.stat().st_size != metadata["bytes"]
            or digest_file(tmp) != metadata["sha256"]
        ):
            raise ValueError("download integrity error")
        tmp.replace(path)
    (root / "files.json").write_bytes(data)
    return json.loads((root / "result.json").read_text())


def upload(volume):
    root = Path("data/stories")
    info = json.loads((root / "manifest.json").read_text())
    if info != json.loads(Path("configs/stories.json").read_text()):
        raise ValueError("tokenizer or split differs")
    for split in ("train", "valid"):
        if digest_file(root / f"{split}.bin") != info[split]["sha256"]:
            raise ValueError("corrupt data")
    with volume.batch_upload(force=False) as batch:
        for name in ("train.bin", "valid.bin", "manifest.json"):
            batch.put_file(root / name, f"/stories/{name}")
    if json.loads(b"".join(volume.read_file("stories/manifest.json"))) != info:
        raise ValueError("upload incomplete")
    print("Uploaded manifest and two verified streams", flush=True)


def execute(a, req):
    import modal

    if a.mode == "upload":
        upload(modal.Volume.from_name(VOLUME, create_if_missing=True))
        return 0
    if a.mode == "get":
        info = fetch(modal.Volume.from_name(VOLUME), a.id, a.weights)
        print("Verified", a.id, info["status"])
        return int(info["status"] != "ok")
    root = Path("artifacts") / a.id
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "submitted.json", req)
    start = perf_counter()
    app, worker, volume = app_for(req)
    with modal.enable_output():
        with app.run(detach=False):
            call = worker.spawn(req)
            try:
                result = call.get(timeout=a.seconds + 145)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
    print(
        f"GDN_DONE {a.id} status={result['status']} client_elapsed_s={perf_counter() - start:.1f} worker_s={result['seconds']:.1f}",
        flush=True,
    )
    info = fetch(volume, a.id, a.weights, result["files"])
    print(
        "GDN_VERIFIED",
        a.id,
        len(result["files"]),
        "files listed; weights downloaded:",
        a.weights,
        flush=True,
    )
    return int(info["status"] != "ok")


def main(argv=None):
    a = cli(argv)
    req = request_for(a)
    print("GDN_PLAN", json.dumps(req, separators=(",", ":")), flush=True)
    if a.hourly and a.mode not in ("get", "upload"):
        print(
            "GDN_COST estimated execution + 150 s startup/cleanup reserve: $%.4f"
            % (a.hourly * (a.seconds + 150) / 3600),
            flush=True,
        )
    if not a.execute:
        print("DRY RUN: no cloud requests")
        return 0
    return execute(a, req)


if __name__ == "__main__":
    sys.exit(main())
