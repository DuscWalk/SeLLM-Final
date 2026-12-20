"""Reconstruct the compact TinyStories token streams using only public inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SOURCES = {
    "train": "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
    "valid": "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
}
LIMIT = 3052 * 32768 + 1
EOT = "<|endoftext|>"
EOS = 8191


def file_digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer():
    # Use a prefix (closed under earlier merges) of the public GPT-2 BPE ranks.
    # Neither training nor validation text is used to fit a vocabulary.
    import tiktoken

    base = tiktoken.get_encoding("gpt2")
    return tiktoken.Encoding(
        name="gpt2-prefix8191",
        pat_str=base._pat_str,
        mergeable_ranks={b: i for b, i in base._mergeable_ranks.items() if i < EOS},
        special_tokens={EOT: EOS},
        explicit_n_vocab=EOS + 1,
    )


def documents(f, split, block_size=1 << 20):
    # ...train ends 'Yo' / valid starts 'u ...' in a single unfinished story.
    # Require complete EOT-delimited documents and skip valid's leading fragment.
    carry = ""
    skip = split == "valid"
    while text := f.read(block_size):
        *parts, carry = (carry + text).split(EOT)
        for part in parts:
            if skip:
                skip = False
            elif part.strip():
                yield part


def encode(src, dst, split, enc, seen, limit=None):
    count = docs = overlap = 0
    digest = sha256()
    tmp = dst.with_suffix(".tmp")
    with src.open(encoding="utf8", newline="") as inp, tmp.open("wb") as out:
        for text in documents(inp, split):
            key = sha256(text.strip().encode()).digest()
            if split == "train":
                seen.add(key)
            elif key in seen:
                overlap += 1
                continue
            ids = enc.encode_ordinary(text) + [EOS]
            if limit is not None:
                ids = ids[: limit - count]
            raw = np.asarray(ids, dtype="<u2").tobytes()
            out.write(raw)
            digest.update(raw)
            count += len(ids)
            docs += 1
            if count == limit:
                break
    if not docs or (limit is not None and count != limit):
        raise ValueError("truncated input")
    tmp.replace(dst)
    return dict(
        tokens=count,
        documents_started=docs,
        excluded_train_duplicates=overlap,
        sha256=digest.hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/stories"))
    parser.add_argument(
        "--download", action="store_true", help="download missing sources (~2.25 GB)"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.source.mkdir(parents=True, exist_ok=True)
    seen = set()
    enc = tokenizer()
    manifest = {
        "revision": REVISION,
        "vocab": enc.n_vocab,
        "eos": EOS,
        "encoding": enc.name,
        "sources": SOURCES,
    }
    for split, expected in SOURCES.items():
        src = args.source / f"TinyStoriesV2-GPT4-{split}.txt"
        if args.download and not src.exists():
            url = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/{src.name}"
            tmp = src.with_suffix(".part")
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "-o", str(tmp), url], check=True
            )
            if file_digest(tmp) != expected:
                raise ValueError("download checksum mismatch")
            tmp.replace(src)
        if file_digest(src) != expected:
            raise ValueError(f"wrong {split} source")
        manifest[split] = encode(
            src,
            args.output / f"{split}.bin",
            split,
            enc,
            seen,
            LIMIT if split == "train" else None,
        )
        print(split, manifest[split], flush=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
