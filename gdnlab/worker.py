"""Bounded Modal worker. No accelerator access at import, no automatic retries."""

from dataclasses import asdict
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
from time import perf_counter
import traceback

import torch

from .data import Stories
from .train import Plan, digest_file, fit, test_checkpoint, write_json
from .verify import verify_cuda


def now():
    return datetime.now(timezone.utc).isoformat()


def hardware():
    props = torch.cuda.get_device_properties(0)
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        triton=importlib.metadata.version("triton"),
        fla=importlib.metadata.version("fla-core"),
        numpy=importlib.metadata.version("numpy"),
        cuda=torch.version.cuda,
        device=props.name,
        gpu_bytes=props.total_memory,
        precision="BF16 autocast, FP32 stored recurrent state and optimizer",
        torch_threads=torch.get_num_threads(),
    )


def run(root, request, commit):
    start = perf_counter()
    plan = Plan(**request["plan"])
    root = Path(root)
    out = root / request["id"]
    out.mkdir(exist_ok=False)
    write_json(out / "request.json", request)

    def elapsed():
        return perf_counter() - start

    def guard():
        if elapsed() >= request["seconds"] - 30:
            raise TimeoutError("approaching per-call budget: no more updates")

    def report(event, **kw):
        msg = dict(event=event, elapsed=elapsed(), **kw)
        line = json.dumps(msg, allow_nan=False, separators=(",", ":"))
        with (out / "events.jsonl").open("a") as log:
            log.write(line + "\n")
        print("GDN_EVENT " + line, flush=True)

    result = dict(started=now(), status="running", completed=[], plan=asdict(plan))
    try:
        torch.set_num_threads(2)
        result["env"] = hardware()
        report("environment", **result["env"])
        name = result["env"]["device"]
        if request["gpu"].split("-")[0].strip("!") not in name:
            raise ValueError(f"wrong device: {name}")
        if request["gpu"] == "A100-40GB" and result["env"]["gpu_bytes"] > 50 * 2**30:
            raise ValueError("unrequested A100-80GB upgrade")
        commit()
        guard()
        if plan.mode == "pilot":
            verify_cuda(report)
            commit()
        if plan.mode == "speed":
            from .speed import benchmark

            result["completed"] = benchmark(plan, out, report, guard, commit)
        else:
            for seed in plan.seeds:
                stories = None
                if plan.task == "lm":
                    stories = Stories(root / "stories", seed)
                    if stories.manifest != request["stories"]:
                        raise ValueError("unexpected TinyStories manifest")
                for arch in plan.archs:
                    guard()
                    gc.collect()
                    torch.cuda.empty_cache()
                    if plan.mode == "test":
                        entry = test_checkpoint(plan, arch, seed, out, report)
                    else:
                        entry = fit(plan, arch, seed, out, stories, report, guard)
                    result["completed"].append(entry)
                    write_json(out / "result.json", result)
                    commit()
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = (
            "oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error"
        )
        result["reason"] = traceback.format_exc()[-5000:]
        report("failed", kind=type(exc).__name__, message=str(exc)[:300])
    result.update(seconds=elapsed(), ended=now())
    write_json(out / "result.json", result)
    manifest = {
        p.name: dict(bytes=p.stat().st_size, sha256=digest_file(p))
        for p in out.iterdir()
        if p.is_file()
    }
    write_json(out / "files.json", manifest)
    commit()
    return dict(status=result["status"], seconds=elapsed(), files=manifest)
