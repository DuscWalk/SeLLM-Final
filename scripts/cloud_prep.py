"""Plan B-R preprocessing offline. Only --execute contacts Modal or downloads data."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import shutil
import sys
from time import perf_counter

from gdnlab.corpus import ShardedCorpus, canonical
from scripts import prepare_br_data as data, prepare_br_external as external

VOLUME = "sellm-gdn-v1"
STARTUP_TIMEOUT = 180
PYTHON = "3.13"
PACKAGES = {
    "numpy": "2.4.4",
    "pyarrow": "19.0.1",
    "tokenizers": "0.21.4",
    "huggingface-hub": "0.34.4",
}


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--id", required=True, help="unique run ID")
    p.add_argument("--seconds", type=int, default=2400)
    p.add_argument("--hourly", type=float, help="live USD/hour for 4 CPUs + 8 GiB")
    p.add_argument("--output-dir", default="fineweb-edu", help="volume-relative path")
    p.add_argument("--execute", action="store_true", help="opt into paid computation")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,63}", a.id):
        p.error("expected a 3–64 character lowercase run ID")
    if not 1 <= a.seconds <= 3600:
        p.error("timeout must be 1–3600 s")
    if any(
        not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part)
        for part in a.output_dir.split("/")
    ):
        p.error("expected a volume-relative output directory")
    if a.execute and a.hourly is None:
        p.error("--execute requires the live --hourly rate")
    if a.hourly is not None and not (math.isfinite(a.hourly) and a.hourly > 0):
        p.error("rate must be positive and finite")
    return a


def request_for(a):
    return dict(
        id=a.id,
        output_dir=a.output_dir,
        seconds=a.seconds,
        hourly=a.hourly,
        cpu=4.0,
        memory_mib=8192,
        gpu=None,
        startup_timeout=STARTUP_TIMEOUT,
        max_containers=1,
        retries=0,
        python=PYTHON,
        packages=PACKAGES,
        tokenizer_revision=data.TOKENIZER_REVISION,
        tokenizer_files=len(data.TOKENIZER_FILES),
        source_revision=data.SOURCE_REVISION,
        fineweb_files=len(data.SOURCES),
        external_files=len(external.SOURCES),
    )


def _download(source, repo_type, repo, revision, path):
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        repo_id=repo,
        repo_type=repo_type,
        revision=revision,
        filename=path,
        local_dir=source / revision,
        token=False,
    )


def run(req, volume, *, mount=Path("/exp"), source=Path("/tmp/br-src")):
    """Build and verify on the worker. Keep raw input and download caches off-volume."""
    output = mount / req["output_dir"]
    if not output.resolve().is_relative_to(mount.resolve()):
        raise ValueError("output outside volume")
    if (output / "manifest.json").exists():
        raise FileExistsError("corpus already published")
    started = previous = perf_counter()
    timings = {}

    def mark(step):
        nonlocal previous
        now = perf_counter()
        timings[step] = round(now - previous, 4)
        previous = now

    versions = {name: version(name) for name in PACKAGES}
    versions["python"] = platform.python_version()
    source.mkdir(parents=True)
    try:
        for name in data.TOKENIZER_FILES:
            _download(
                source,
                "model",
                "TinyLlama/TinyLlama_v1.1",
                data.TOKENIZER_REVISION,
                name,
            )
        tokenizer, info = data.load_tokenizer(source)
        mark("tokenizer")
        for spec in external.SOURCES.values():
            _download(source, "dataset", spec["repo"], spec["revision"], spec["path"])
        mark("external_download")
        ext = external.prepare(source, output / "external", tokenizer, info)
        for revision in {s["revision"] for s in external.SOURCES.values()}:
            shutil.rmtree(source / revision)
        mark("external_prepare")
        for name in data.SOURCES:
            _download(
                source,
                "dataset",
                "HuggingFaceFW/fineweb-edu",
                data.SOURCE_REVISION,
                name,
            )
        mark("fineweb_download")
        manifest = data.prepare(
            source, output / "external/external.json", output, tokenizer, info
        )
    finally:
        shutil.rmtree(source)
    mark("fineweb_prepare")

    corpus = ShardedCorpus(output, seed=1101, verify=True)
    samples = {}
    tokens_per_byte = {}
    for split, stats in manifest["splits"].items():
        first = next(corpus.iter_documents(split))
        samples[split] = tokenizer.decode(
            first.content.tolist(), skip_special_tokens=False
        )[:160]
        # Inter-document EOS markers have no corresponding source bytes.
        tokens_per_byte[split] = stats["content_tokens"] / stats["utf8_bytes"]
    mark("verify_and_decode")
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    if size >= 20 * 2**30:
        raise ValueError("corpus directory must be below 20 GiB")
    mark("storage")
    volume.commit()
    mark("commit")
    return dict(
        id=req["id"],
        output_dir=req["output_dir"],
        manifest=manifest,
        external=dict(
            subsets=ext["subsets"],
            excluded=len(ext["ids"]),
            wikitext_intersection_count=ext["wikitext_intersection_count"],
            encoding_sha256=ext["encoding_sha256"],
        ),
        tokens_per_byte=tokens_per_byte,
        samples=samples,
        versions=versions,
        step_seconds=timings,
        seconds=round(previous - started, 4),
        volume_bytes=size,
    )


def app_for(req):
    import modal

    app = modal.App("sellm-gdn-" + req["id"])
    volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
    image = (
        modal.Image.debian_slim(python_version=PYTHON)
        .pip_install(*(f"{name}=={v}" for name, v in PACKAGES.items()))
        .env({"HF_HOME": "/tmp/br-src/.hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        .add_local_python_source("gdnlab", "scripts")
    )

    @app.function(
        image=image,
        volumes={"/exp": volume},
        gpu=None,
        cpu=(4.0, 4.0),
        memory=(8192, 8192),
        max_containers=1,
        min_containers=0,
        retries=0,
        single_use_containers=True,
        serialized=True,
        include_source=False,
        timeout=req["seconds"],
        startup_timeout=STARTUP_TIMEOUT,
    )
    def worker(spec):
        from scripts.cloud_prep import run

        return run(spec, volume)

    return app, worker


def execute(req):
    root = Path("artifacts") / req["id"]
    root.mkdir(parents=True, exist_ok=False)
    (root / "submitted.json").write_bytes(canonical(req))
    app, worker = app_for(req)
    with app.run(detach=False):
        call = worker.spawn(req)
        try:
            report = call.get(timeout=req["seconds"] + STARTUP_TIMEOUT + 30)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
    (root / "prep_report.json").write_bytes(canonical(report))
    print(
        f"GDN_DONE {req['id']} worker_s={report['seconds']} bytes={report['volume_bytes']}"
    )
    return 0


def main(argv=None):
    a = cli(argv)
    req = request_for(a)
    if not a.execute:
        print(json.dumps(dict(dry_run=True, **req), sort_keys=True))
        return 0
    try:
        return execute(req)
    except Exception as exc:
        # Remote exceptions can include URLs or workspace identifiers.
        print(f"FAILED {a.id} {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
