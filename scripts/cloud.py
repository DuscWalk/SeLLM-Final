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

from gdnlab.model import ARCHS, LM_ARCHS, parameter_count
from gdnlab.train import PILOT_STEPS, Plan, SEEDS, digest_file, write_json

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
            "get",
            "upload",
        ),
    )
    p.add_argument("--task", choices=("recall", "lm"), default="recall")
    p.add_argument("--id", required=True, help="Unique run ID, never overwritten")
    p.add_argument(
        "--gpu", choices=("A100-40GB", "A100-80GB", "H100!"), default="A100-40GB"
    )
    p.add_argument(
        "--hourly", type=float, help="Total estimated USD per GPU hour including host"
    )
    p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--archs", nargs="+", choices=ARCHS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--source", default="")
    p.add_argument("--validation-every", type=int, default=256)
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
    plan = Plan(
        a.mode,
        a.task,
        tuple(a.archs or choices),
        tuple(a.seeds or seeds),
        a.steps if a.steps is not None else steps,
        lr if a.lr is None else a.lr,
        not a.no_bind_init,
        a.source,
        a.validation_every,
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
    if a.task == "lm":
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
        if not re.fullmatch(r"[a-z0-9_-]+\.(json|jsonl|pt)", name):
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
