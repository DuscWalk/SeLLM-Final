"""Bounded Modal worker. No accelerator access at import, no automatic retries."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import os
from time import perf_counter
import traceback

import torch

from .corpus import ShardedCorpus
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


def sync_tuning(local, shared, *, restore):
    """Transfer timing JSON only. Never persist or restore executable binaries."""
    count = 0
    src, dst = (shared, local) if restore else (local, shared)
    for item in src.glob("*/*.autotune.json"):
        name = item.relative_to(src).as_posix()
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_]+\.autotune\.json", name):
            continue
        if (dst / name).is_file():
            continue
        raw = item.read_bytes()
        if "configs_timings" not in json.loads(raw):
            continue
        (dst / name).parent.mkdir(exist_ok=True, parents=True)
        (dst / name).write_bytes(raw)
        count += 1
    return count


def _publish_files(out):
    manifest = {
        p.name: dict(bytes=p.stat().st_size, sha256=digest_file(p))
        for p in out.iterdir()
        if p.is_file() and p.name != "files.json"
    }
    write_json(out / "files.json", manifest)
    return manifest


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
        if request["gpu"] == "A100-80GB" and result["env"]["gpu_bytes"] < 70 * 2**30:
            raise ValueError("requested A100-80GB but received less memory")
        local = Path(os.getenv("TRITON_CACHE_DIR", "/tmp/gdn-kernels"))
        shared = root / "tuning" / request["gpu"].rstrip("!")
        result["tuning_restored"] = sync_tuning(local, shared, restore=True)
        commit()
        guard()
        if plan.mode == "pilot":
            rules = tuple(
                sorted(
                    {
                        a in ("delta", "gated_delta", "hybrid_h1")
                        for a in plan.archs
                        if a != "softmax"
                    }
                )
            )
            cfg = plan.config(plan.archs[0])
            checks = (
                dict(
                    br=True,
                    head_dim=cfg.width // cfg.heads,
                    hybrid_h1="hybrid_h1" in plan.archs,
                )
                if plan.scale
                else {}
            )
            verify_cuda(
                report,
                heads=cfg.heads,
                rules=rules,
                on_rule_done=lambda: (
                    sync_tuning(local, shared, restore=False),
                    commit(),
                ),
                **checks,
            )
        if plan.mode in ("eval_br", "eval_recall_v2", "sys_125m"):
            if plan.mode == "sys_125m":
                from .sys_br import benchmark as run_eval
            elif plan.mode == "eval_br":
                from .eval_br import run_lm_eval as run_eval
            else:
                from .eval_recall_v2 import run_recall_v2_eval as run_eval

            def persist(entry):
                result["completed"].append(entry)
                write_json(out / "result.json", result)
                # Make the completed subset immediately recoverable by fetch().
                _publish_files(out)
                commit()

            run_eval(plan, root, request, out, report, guard, on_complete=persist)
        elif plan.mode == "speed":
            from .speed import benchmark

            result["completed"] = benchmark(plan, out, report, guard, commit)
        else:
            for seed in plan.seeds:
                stories = None
                if plan.task == "lm" and plan.scale:
                    stories = ShardedCorpus(root / request["corpus"], seed)
                elif plan.task == "lm":
                    stories = Stories(root / "stories", seed)
                    if stories.manifest != request["stories"]:
                        raise ValueError("unexpected TinyStories manifest")
                variants = (
                    request.get("ablations")
                    if plan.mode == "pilot" and plan.scale == "50m"
                    else None
                )
                for arch in plan.archs:
                    for ab in variants or (plan.ablation,):
                        guard()
                        gc.collect()
                        torch.cuda.empty_cache()
                        if plan.mode == "boundary":
                            from .boundary import boundary

                            entry = boundary(
                                plan, arch, seed, out, stories, report, guard
                            )
                        elif plan.mode in ("patch", "factor"):
                            from .patches import run_patch

                            entry = run_patch(plan, arch, seed, out, report, guard)
                        elif plan.mode in ("diagnose", "diversity"):
                            from .diagnostics import diagnose

                            entry = diagnose(plan, arch, seed, out, report, guard)
                        elif plan.mode == "test":
                            entry = test_checkpoint(plan, arch, seed, out, report)
                        elif plan.scale:
                            resume = request.get("resume_from")
                            entry = fit(
                                replace(plan, ablation=ab) if variants else plan,
                                arch,
                                seed,
                                out,
                                stories,
                                report,
                                guard,
                                resume_from=root / resume if resume else None,
                                checkpoint_every=request.get("checkpoint_every"),
                            )
                        else:
                            entry = fit(plan, arch, seed, out, stories, report, guard)
                        result["completed"].append(entry)
                        write_json(out / "result.json", result)
                        commit()
        result["tuning_added"] = sync_tuning(local, shared, restore=False)
        result["status"] = "ok"
        if plan.mode == "sys_125m" and any(
            cell["status"] != "ok"
            for shape in result["completed"]
            for cell in shape["cells"]
        ):
            result["status"] = "partial"
    except Exception as exc:
        result["status"] = (
            "oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error"
        )
        result["reason"] = traceback.format_exc()[-5000:]
        report("failed", kind=type(exc).__name__, message=str(exc)[:300])
    result.update(seconds=elapsed(), ended=now())
    write_json(out / "result.json", result)
    manifest = _publish_files(out)
    commit()
    return dict(status=result["status"], seconds=elapsed(), files=manifest)
