"""Stream pinned, already-local FineWeb-Edu files. No downloader or cloud client."""

import argparse
from contextlib import ExitStack
from hashlib import sha1, sha256
import json
from pathlib import Path
import platform
import re
import unicodedata

import numpy as np

from gdnlab.corpus import (
    EOS,
    SHARD_BYTES,
    TARGETS,
    VERSION,
    VOCAB,
    bucket,
    canonical,
    digest,
)

SOURCE_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SOURCES = {
    "sample/10BT/000_00000.parquet": "2df63e03a865d1045dcb477fcdd68635faf226ef",
    "sample/10BT/001_00000.parquet": "c2021c8c564a8a3fca7ba114afc9069bd0bcd2d2",
}
TOKENIZER_REVISION = "ff3c701f2424c7625fdefb9dd470f45ef18b02d6"
TOKENIZER_FILES = {
    "tokenizer.json": (1842767, "a6e931b92caff4c79c5c56282f1e89569a0ae558"),
    "tokenizer.model": (499723, "6c00c742ce03c627d6cd5b795984876fa49fa899"),
    "tokenizer_config.json": (776, "2ef41cbc275000b29afe157ba487f0530b8c26dc"),
}


def normalize(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="strict")
    if not isinstance(text, str):
        raise ValueError("expected text or UTF-8 bytes")
    return unicodedata.normalize(
        "NFC", text.replace("\r\n", "\n").replace("\r", "\n")
    ).strip()


def _metadata(path):
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest(path))


class _Writer:
    def __init__(self, root, split, target, size):
        self.root, self.split, self.size = root, split, size
        self.index = (root / f"{split}.jsonl").open("xb")
        self.out = None
        self.paths = []
        self.info = dict(
            target=target,
            tokens=0,
            documents=0,
            utf8_bytes=0,
            eos_count=0,
            content_tokens=0,
        )

    def close(self):
        self.index.close()
        if self.out is not None:
            self.out.close()

    def write(self, doc_id, position, nbytes, ids):
        info = self.info
        previous = info["tokens"]
        start = previous + bool(previous)
        end = start + len(ids)
        self.index.write(
            canonical(
                dict(
                    split=self.split,
                    doc_id=doc_id,
                    source=position,
                    utf8_bytes=nbytes,
                    start=start,
                    end=end,
                    separator=previous or None,
                )
            )
        )
        info["documents"] += 1
        info["tokens"] = end
        info["utf8_bytes"] += nbytes
        info["eos_count"] += bool(previous)
        info["content_tokens"] += len(ids)
        data = memoryview(
            (b"\x02\x00" if previous else b"") + ids.astype("<u2").tobytes()
        )
        while data:
            if self.out is None or self.out.tell() == self.size:
                if self.out is not None:
                    self.out.close()
                path = self.root / f"{self.split}-{len(self.paths):05}.bin"
                self.paths.append(path)
                self.out = path.open("xb")
            n = self.out.write(data[: self.size - self.out.tell()])
            data = data[n:]

    def manifest(self):
        if self.info["tokens"] < self.info["target"]:
            raise ValueError(f"insufficient {self.split} tokens")
        return dict(
            **self.info,
            index=_metadata(Path(self.index.name)),
            shards=[_metadata(p) for p in self.paths],
        )


def _encode(tokenizer, text):
    return checked_ids(tokenizer.encode(text, add_special_tokens=False))


def checked_ids(encoded):
    ids = np.asarray(getattr(encoded, "ids", encoded))
    if (
        ids.ndim != 1
        or not ids.size
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= VOCAB
    ):
        raise ValueError("empty encoding or out-of-vocabulary ID")
    return ids


def build_corpus(
    documents,
    tokenizer,
    root,
    *,
    exclude_ids=(),
    targets=None,
    shard_bytes=SHARD_BYTES,
    provenance=None,
    external_encoding_sha256=None,
):
    """Single pass in source order. Inject text/bytes or {text, source} records.

    The caller supplies an independent exclusion ID set before iteration. Only
    the last write publishes a manifest; partial output is never a valid build.
    """
    root = Path(root)
    targets = TARGETS if targets is None else targets
    if (
        targets.keys() != TARGETS.keys()
        or any(not 0 < targets[k] <= TARGETS[k] for k in TARGETS)
        or not 2 <= shard_bytes <= SHARD_BYTES
        or shard_bytes % 2
    ):
        raise ValueError("invalid split targets or shard size")
    exclude = set(exclude_ids)
    if any(not re.fullmatch("[a-f0-9]{64}", key) for key in exclude):
        raise ValueError("invalid external document ID")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("corpus already published")
    counts = dict(
        empty=0,
        duplicates=0,
        excluded=0,
        invalid_utf8=0,
        reserved_literal=0,
        special_boundary=0,
        full_bucket=0,
    )
    seen = set()
    with ExitStack() as stack:
        writers = {}
        for name, target in targets.items():
            w = writers[name] = _Writer(root, name, target, shard_bytes)
            stack.callback(w.close)
        for ordinal, record in enumerate(documents):
            text, position = record, ordinal
            if isinstance(record, dict):
                text, position = record["text"], record.get("source", ordinal)
            try:
                text = normalize(text)
                raw = text.encode("utf-8", errors="strict")
            except UnicodeError:
                counts["invalid_utf8"] += 1
                continue
            if not raw:
                counts["empty"] += 1
                continue
            key = sha256(raw).hexdigest()
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            if key in exclude:
                counts["excluded"] += 1
                continue
            w = writers[bucket(key)]
            if w.info["tokens"] >= w.info["target"]:
                counts["full_bucket"] += 1
                continue
            if any(s in text for s in ("<s>", "</s>", "<unk>")):
                counts["reserved_literal"] += 1
            ids = _encode(tokenizer, text)
            if np.any((ids == EOS) | (ids == 1)):
                counts["special_boundary"] += 1
                continue
            w.write(key, position, len(raw), ids)
            if all(w.info["tokens"] >= w.info["target"] for w in writers.values()):
                break
    # A global seen set plus the disjoint hash residues preclude any overlap.
    manifest = dict(
        version=VERSION,
        vocab=VOCAB,
        eos=EOS,
        dtype="<u2",
        shard_bytes=shard_bytes,
        splits={k: w.manifest() for k, w in writers.items()},
        filters=counts,
        cross_split_duplicates=0,
        rules="strict UTF-8; LF; NFC; strip; first SHA-256; mod 100: dev<5, test<10, else train",
        external=dict(
            count=len(exclude),
            ids_sha256=sha256(canonical(sorted(exclude))).hexdigest(),
            encoding_sha256=external_encoding_sha256,
        ),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            unicode=unicodedata.unidata_version,
            program_sha256=digest(Path(__file__)),
        ),
        provenance=provenance or {"source": "injected"},
    )
    tmp = root / "manifest.tmp"
    tmp.write_bytes(canonical(manifest))
    tmp.replace(root / "manifest.json")
    return manifest


def _pinned_file(path, oid, size=None):
    """Compare the Git blob (or canonical LFS pointer), not oid to content SHA."""
    meta = _metadata(path)
    if size is not None and size != meta["bytes"]:
        raise ValueError("unexpected tokenizer file size")
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{meta['sha256']}\nsize {meta['bytes']}\n"
    ).encode()

    def blob(data):
        return sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

    if blob(pointer) != oid and (size is None or blob(path.read_bytes()) != oid):
        raise ValueError("unexpected pinned Git object")
    return dict(**meta, oid=oid)


def _documents(root):
    from pyarrow.parquet import ParquetFile

    for i, name in enumerate(SOURCES):
        with ParquetFile(root / name) as src:
            for group in range(src.num_row_groups):
                row = 0
                for batch in src.iter_batches(
                    batch_size=256,
                    row_groups=[group],
                    columns=["text"],
                    use_threads=False,
                ):
                    for text in batch.column(0).to_pylist():
                        yield dict(text=text, source=[i, group, row])
                        row += 1


def load_tokenizer(root):
    import tokenizers

    tok = root / TOKENIZER_REVISION
    provenance = dict(
        tokenizer="TinyLlama/TinyLlama_v1.1",
        tokenizer_revision=TOKENIZER_REVISION,
        tokenizer_license="Apache-2.0",
        tokenizer_files={
            name: _pinned_file(tok / name, oid, size)
            for name, (size, oid) in TOKENIZER_FILES.items()
        },
        tokenizers=tokenizers.__version__,
    )
    tokenizer = tokenizers.Tokenizer.from_file(str(tok / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if tokenizer.get_vocab_size() != VOCAB or [
        tokenizer.token_to_id(t) for t in ("<unk>", "<s>", "</s>")
    ] != [0, 1, EOS]:
        raise ValueError("unexpected tokenizer")
    sample = _encode(tokenizer, "FineWeb-Edu\nCafé 中文 123")
    provenance["sample_sha256"] = sha256(sample.astype("<u2")).hexdigest()
    return tokenizer, provenance


def prepare(source_root, external_path, output, tokenizer, tokenizer_info):
    """Use the CLI's pinned-file checks with an already verified tokenizer."""
    import pyarrow

    source = source_root / SOURCE_REVISION
    external = json.loads(external_path.read_bytes())
    if not external["ids"] or not re.fullmatch(
        "[a-f0-9]{64}", external["encoding_sha256"]
    ):
        raise ValueError("incomplete external manifest")
    provenance = dict(
        source="HuggingFaceFW/fineweb-edu",
        revision=SOURCE_REVISION,
        license="odc-by",
        files={name: _pinned_file(source / name, oid) for name, oid in SOURCES.items()},
        pyarrow=pyarrow.__version__,
        **tokenizer_info,
    )
    return build_corpus(
        _documents(source),
        tokenizer,
        output,
        exclude_ids=external["ids"],
        external_encoding_sha256=external["encoding_sha256"],
        provenance=provenance,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="parent of pinned revision directories",
    )
    parser.add_argument(
        "--external", type=Path, required=True, help="frozen JSON: ids, encoding_sha256"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.external, args.output, *load_tokenizer(args.source))


if __name__ == "__main__":
    main()
