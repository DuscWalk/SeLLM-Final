"""Archive verified numeric measurements only: no weights, provider logs or data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from scripts.paired import pack, unpack


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def history_digest(rev):
    """Recreate the submit-time source hash without checking out or running code."""
    require(re.fullmatch(r"[0-9a-f]{40}", rev), "bad revision")
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", rev, "gdnlab"], text=True
    ).splitlines()
    h = sha256()
    for path in sorted(p for p in paths if re.fullmatch(r"gdnlab/\w+\.py", p)) + [
        "scripts/cloud.py"
    ]:
        raw = subprocess.check_output(["git", "show", f"{rev}:{path}"])
        h.update(path.encode() + b"\0" + raw + b"\0")
    return h.hexdigest()


def decode(blob):
    files = blob["manifest"]
    parsed = {}
    for name, text in blob["records"].items():
        require(files[name] == fingerprint(text.encode()), f"altered {name}")
        parsed[name] = (
            [json.loads(x) for x in text.splitlines()]
            if name.endswith(".jsonl")
            else json.loads(text)
        )
    req, result = parsed["request.json"], parsed["result.json"]
    require(
        result["status"] == "ok" and req["plan"] == result["plan"], "incomplete run"
    )
    require(result["seconds"] < req["seconds"], "overrun")
    parsed["evaluation_s"] = blob.get("evaluation_s", {})
    parsed["manifest"] = files
    return parsed


def collect(path, output, history=False):
    files = json.loads((path / "files.json").read_text())
    records, seconds = {}, {}
    for name, meta in files.items():
        require(re.fullmatch(r"[a-z0-9_-]+\.(jsonl?|pt)", name), "bad filename")
        f = path / name
        if f.suffix == ".pt" and not f.is_file():
            continue
        raw = f.read_bytes()
        require(fingerprint(raw) == meta, f"{path.name}/{name}: integrity failure")
        # Predictions have a separate, deduplicated replay format. Store the
        # metric streams verbatim so their file hashes remain verifiable.
        if name in (
            "request.json",
            "result.json",
            "speed.json",
            "events.jsonl",
        ) or re.fullmatch(r"[a-z_]+-\d+(?:\.jsonl|-boundary\.json)", name):
            records[name] = raw.decode()
        elif name.endswith("-test.json"):
            seconds[name] = json.loads(raw)["seconds"]
    blob = dict(manifest=files, records=records)
    if seconds:
        blob["evaluation_s"] = seconds
    req = decode(blob)["request.json"]
    require(req["id"] == path.name, "run name mismatch")
    if (path / "submitted.json").exists():
        require(
            req == json.loads((path / "submitted.json").read_text()), "spec changed"
        )
    if history:
        require(
            history_digest(req["git"]) == req["source_sha256"],
            "submit-time sources differ from git",
        )
    output.mkdir(exist_ok=True, parents=True)
    dest = output / f"{path.name}.json.gz"
    pack(dest, blob)
    print(f"{path.name}: {len(records)} numeric records, {dest.stat().st_size:,} bytes")


def load(root, name):
    data = decode(unpack(root / f"{name}.json.gz"))
    require(data["request.json"]["id"] == name, "mislabeled archive")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--output", type=Path, default=Path("results/raw"))
    p.add_argument(
        "--history",
        action="store_true",
        help="Compare uploaded Python SHA-256 with its Git revision",
    )
    args = p.parse_args()
    for path in args.paths:
        collect(path, args.output, args.history)


if __name__ == "__main__":
    main()
