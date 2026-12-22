"""Freeze B-R test views from local, revision-named directories. No downloads."""

import argparse
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
from pathlib import Path
import platform
import re
import unicodedata

import numpy as np

from gdnlab.corpus import EOS, VOCAB, canonical, digest
from scripts.prepare_br_data import (
    _encode,
    _metadata,
    _pinned_file,
    checked_ids,
    load_tokenizer,
    normalize,
)

MIN_TOKENS, MIN_DOCS, MAX_DOCS = 8193, 64, 128
WIKI = ("wikitext2", "wikitext103")
LONG = ("pg19", "qasper")
SOURCES = {
    f"wikitext{n}": dict(
        repo="Salesforce/wikitext",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
        path=f"wikitext-{n}-raw-v1/test-00000-of-00001.parquet",
        columns=["text"],
        license="CC-BY-SA-3.0 / GFDL",
    )
    for n in (2, 103)
}
SOURCES.update(
    lambada=dict(
        repo="EleutherAI/lambada_openai",
        revision="900124bf3b8235c6daf21033af9948b3f07346c4",
        path="en/test/en.parquet",
        columns=["text"],
        oid="40871ae41cda6691acb1f49a982e093728a43bfd",
        license="MIT",
    ),
    pg19=dict(
        repo="emozilla/pg19",
        revision="d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
        path="data/test-00000-of-00001-29a571947c0b5ccc.parquet",
        columns=["short_book_title", "publication_date", "url", "text"],
        license="Apache-2.0",
    ),
    qasper=dict(
        repo="allenai/qasper",
        protocol_revision="fdc9d8214fbab5dd782958601db4d678e6934a54",
        revision="06806e4608976fc2fac0a090ac425d5b2b29caf4",
        path="qasper/test/0000.parquet",
        columns=["id", "title", "abstract", "full_text"],
        oid="5dc014dea7eaecd06e7e7f7bd2faa756065326d7",
        license="CC-BY-4.0",
    ),
)


def _rows(table):
    if hasattr(table, "to_batches"):
        for batch in table.to_batches(max_chunksize=16):
            yield from batch.to_pylist()
    else:
        yield from table


def _field(row, key):
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"missing field: {key}")
    return row[key]


def _text(row):
    return row if isinstance(row, (str, bytes)) else _field(row, "text")


def _wiki(rows):
    lines = []
    start = 0
    for i, row in enumerate(rows):
        line = _text(row)
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if not isinstance(line, str):
            raise ValueError("expected WikiText line")
        # Raw test rows may already include the line terminator. Replace it
        # with exactly one join LF; keep blank rows and internal whitespace.
        line = line.replace("\r\n", "\n").replace("\r", "\n").removesuffix("\n")
        if re.fullmatch(r" *= [^=\s].* = *", line):
            if lines and (article := normalize("\n".join(lines))):
                yield start, None, article
            lines = []
            start = i
        lines.append(line)
    if lines and (article := normalize("\n".join(lines))):
        yield start, None, article


def _list(value):
    if not isinstance(value, list):
        raise ValueError("invalid Qasper section array")
    return value


def _paper(row):
    parts = [_field(row, "title"), _field(row, "abstract")]
    body = _field(row, "full_text")
    if isinstance(body, dict):
        sections = zip(
            _list(_field(body, "section_name")),
            _list(_field(body, "paragraphs")),
            strict=True,
        )
    else:
        sections = (
            (_field(s, "section_name"), _field(s, "paragraphs")) for s in _list(body)
        )
    for heading, paragraphs in sections:
        parts.append(heading)
        parts.extend(_list(paragraphs))
    normalized = (normalize(part) for part in parts if part is not None)
    return "\n".join(filter(None, normalized))


def _documents(name, rows):
    if name in WIKI:
        yield from _wiki(rows)
        return
    for i, row in enumerate(rows):
        source = None
        if name == "pg19":
            url = _field(row, "url")
            source = normalize(url) if url is not None else ""
            source = source or normalize(_field(row, "short_book_title"))
        elif name == "qasper":
            source = normalize(_field(row, "id"))
        if source == "":
            raise ValueError(f"empty {name} source ID")
        yield i, source, _paper(row) if name == "qasper" else normalize(_text(row))


def _continuation(tokenizer, text, encoded, ids):
    """Return document-local offsets; never split a token across the boundary."""
    boundary = re.search(r"\s*\S+\Z", text).start()
    offsets = getattr(encoded, "offsets", None)
    if offsets is None or len(offsets) != len(ids):
        raise ValueError("LAMBADA requires full-text character offsets")
    if any(not 0 <= a < b <= len(text) for a, b in offsets):
        raise ValueError("invalid tokenizer offsets")
    start = next((i for i, (_, end) in enumerate(offsets) if end > boundary), len(ids))
    prefix = text[:boundary]
    reason = None
    if (
        start == len(ids)
        or offsets[start][0] != boundary
        or any(a < boundary for a, _ in offsets[start:])
        or offsets[-1][1] != len(text)
    ):
        reason = "cross_boundary"
    elif prefix and not np.array_equal(_encode(tokenizer, prefix), ids[:start]):
        reason = "prefix_mismatch"
    return dict(
        continuation_char=boundary,
        continuation_byte=len(prefix.encode()),
        continuation_start=None if reason else start,
        ambiguity=reason,
    )


def _candidates(name, table, tokenizer, counts, exclude, content):
    sources = set()
    for row, source, text in _documents(name, _rows(table)):
        counts["input_documents"] += 1
        if not text:
            counts["empty"] += 1
            continue
        raw = text.encode("utf-8")
        key = sha256(raw).hexdigest()
        # Exclude even unselected, ambiguous or quarantined external texts.
        exclude.add(key)
        if name in LONG:
            if source in sources:
                counts["duplicate_source"] += 1
                continue
            sources.add(source)
            if key in content:
                counts["duplicate_content"] += 1
                continue
        content.add(key)
        if any(t in text for t in ("<s>", "</s>", "<unk>")):
            counts["reserved_literal"] += 1
        encoded = tokenizer.encode(text, add_special_tokens=False)
        ids = checked_ids(encoded)
        if np.any((ids == 1) | (ids == EOS)):
            counts["special_boundary"] += 1
            continue
        entry = dict(doc_id=key, row=row, utf8_bytes=len(raw))
        if name in LONG:
            if len(ids) < MIN_TOKENS:
                counts["too_short"] += 1
                continue
            counts["eligible"] += 1
            entry["source_id"] = source
        if name == "lambada":
            entry.update(_continuation(tokenizer, text, encoded, ids))
            if entry["ambiguity"]:
                counts[entry["ambiguity"]] += 1
            else:
                counts["covered"] += 1
                counts["target_tokens"] += len(ids) - entry["continuation_start"]
        yield key, entry, ids.astype("<u2").tobytes()


def _pack(name, records, files):
    stream = bytearray()
    index = bytearray()
    total = docs = 0
    for _, entry, data in records:
        sep = len(stream) // 2 if docs else None
        if docs:
            stream.extend(b"\x02\x00")
        start = len(stream) // 2
        stream.extend(data)
        end = len(stream) // 2
        index.extend(canonical(dict(entry, start=start, end=end, separator=sep)))
        total += entry["utf8_bytes"]
        docs += 1

    def store(ext, buf):
        path = f"{name}.{ext}"
        files[path] = bytes(buf)
        return dict(file=path, bytes=len(buf), sha256=sha256(buf).hexdigest())

    tokens = len(stream) // 2
    eos = max(docs - 1, 0)
    return dict(
        documents=docs,
        utf8_bytes=total,
        content_tokens=tokens - eos,
        eos_count=eos,
        tokens=tokens,
        binary=store("bin", stream),
        index=store("jsonl", index),
    )


def build_external(tables, tokenizer):
    """Pure transform: {view: iterable of rows} -> (JSON manifest, {file: bytes}).

    Index ranges [start,end) count IDs in the subset stream. LAMBADA's
    continuation_start is relative to start and targets run to end (exclusive);
    null means unscored. Character/byte offsets refer to normalized text.
    """
    if tables.keys() != SOURCES.keys():
        raise ValueError("expected all five B-R external test tables")
    exclude = set()
    subsets = {}
    files = {}
    seen = {}
    for name in SOURCES:
        counts = Counter()
        seen[name] = set()
        records = _candidates(
            name, tables[name], tokenizer, counts, exclude, seen[name]
        )
        if name in LONG:
            records = nsmallest(MAX_DOCS, records, key=lambda r: r[0])
        info = subsets[name] = _pack(name, records, files)
        info["input_documents"] = counts["input_documents"]
        if name in LONG:
            info.update(
                eligible=counts["eligible"], passed=info["documents"] >= MIN_DOCS
            )
        if name == "lambada":
            info.update(
                covered=counts["covered"],
                ambiguous=counts["cross_boundary"] + counts["prefix_mismatch"],
                coverage=counts["covered"] / max(1, counts["input_documents"]),
                target_tokens=counts["target_tokens"],
            )
        info["filters"] = {
            k: v
            for k, v in counts.items()
            if k not in ("eligible", "covered", "target_tokens", "input_documents")
        }
    overlap = sorted(seen[WIKI[0]] & seen[WIKI[1]])
    manifest = dict(
        version=1,
        split="test",
        dtype="<u2",
        vocab=VOCAB,
        eos=EOS,
        ids=sorted(exclude),
        subsets=subsets,
        wikitext_intersection=overlap,
        wikitext_intersection_count=len(overlap),
        min_tokens=MIN_TOKENS,
        min_documents=MIN_DOCS,
        max_documents=MAX_DOCS,
        encoding_sha256=sha256(canonical(subsets)).hexdigest(),
    )
    return manifest, files


def _read(path, columns):
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as parquet:
        if (
            not set(columns) <= set(parquet.schema_arrow.names)
            or not parquet.metadata.num_rows
        ):
            raise ValueError(f"unexpected or empty test schema: {path.name}")
        for batch in parquet.iter_batches(
            batch_size=16, columns=columns, use_threads=False
        ):
            yield from batch.to_pylist()


def write_external(root, manifest, files):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "external.json").exists():
        raise FileExistsError("external views already frozen")
    for name, data in files.items():
        with (root / name).open("xb") as dst:
            dst.write(data)
    tmp = root / "external.tmp"
    tmp.write_bytes(canonical(manifest))
    tmp.replace(root / "external.json")


def prepare(source, output, tokenizer, tokenizer_info):
    import pyarrow

    tables = {}
    inputs = {}
    for name, spec in SOURCES.items():
        path = source / spec["revision"] / spec["path"]
        meta = _pinned_file(path, spec["oid"]) if "oid" in spec else _metadata(path)
        inputs[name] = dict(spec, **meta)
        tables[name] = _read(path, spec["columns"])
    manifest, files = build_external(tables, tokenizer)
    manifest["provenance"] = dict(
        sources=inputs,
        python=platform.python_version(),
        numpy=np.__version__,
        unicode=unicodedata.unidata_version,
        pyarrow=pyarrow.__version__,
        program_sha256=digest(Path(__file__)),
        shared_sha256=digest(Path(__file__).with_name("prepare_br_data.py")),
        **tokenizer_info,
    )
    write_external(output, manifest, files)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="parent of pinned revision directories",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    m = prepare(args.source, args.output, *load_tokenizer(args.source))
    print(
        canonical(
            dict(
                subsets=m["subsets"],
                wikitext_intersection_count=m["wikitext_intersection_count"],
                excluded=len(m["ids"]),
                encoding_sha256=m["encoding_sha256"],
            )
        ).decode(),
        end="",
    )


if __name__ == "__main__":
    main()
