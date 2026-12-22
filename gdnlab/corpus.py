"""B-R little-endian token streams. Offsets always count IDs, not bytes."""

from dataclasses import dataclass
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

VERSION = 1
VOCAB, EOS = 32000, 2
SHARD_BYTES = 128 << 20
TARGETS = {"train": 400_000_001, "dev": 5_000_000, "test": 5_000_000}


def bucket(doc_id):
    residue = int(doc_id, 16) % 100
    return "dev" if residue < 5 else "test" if residue < 10 else "train"


def canonical(obj):
    return (
        json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def document_metrics(nll_sum, tokens, utf8_bytes):
    """Use sums over complete documents, never mean document PPLs."""
    if tokens <= 0 or utf8_bytes <= 0 or not math.isfinite(nll_sum) or nll_sum < 0:
        raise ValueError("invalid document totals")
    nll = nll_sum / tokens
    return dict(
        nll=nll,
        ppl=math.exp(nll),
        tokens=tokens,
        utf8_bytes=utf8_bytes,
        tokens_per_byte=tokens / utf8_bytes,
        bits_per_byte=nll_sum / (utf8_bytes * math.log(2)),
    )


@dataclass(frozen=True)
class Document:
    doc_id: str
    utf8_bytes: int
    tokens: int
    content: np.ndarray
    context: int = 2048

    def blocks(self, context=None):
        """Unpadded x,y. Only the first block gets a synthetic left EOS."""
        context = self.context if context is None else context
        for i in range(0, self.tokens, context):
            y = self.content[i : i + context]
            if i:
                x = self.content[i - 1 : i - 1 + len(y)]
            else:
                x = np.empty_like(y)
                x[0], x[1:] = EOS, y[:-1]
            yield x, y


class ShardedCorpus:
    def __init__(self, root, seed, *, context=2048, verify=True):
        self.root = Path(root)
        self.context = context
        raw = (self.root / "manifest.json").read_bytes()
        m = self.manifest = json.loads(raw)
        if (m.get("version"), m.get("vocab"), m.get("eos"), m.get("dtype")) != (
            VERSION,
            VOCAB,
            EOS,
            "<u2",
        ):
            raise ValueError("unsupported B-R manifest or vocabulary")
        if context < 1 or (verify and raw != canonical(m)):
            raise ValueError("invalid context or noncanonical manifest")
        size = m["shard_bytes"]
        if not 2 <= size <= SHARD_BYTES or size % 2:
            raise ValueError("invalid shard size")
        self.capacity = size // 2
        self.shards = {}
        for split in TARGETS:
            info = m["splits"][split]
            self._check_file(info["index"], f"{split}.jsonl", verify)
            parts = self.shards[split] = []
            for i, shard in enumerate(info["shards"]):
                path = self._check_file(shard, f"{split}-{i:05}.bin", verify)
                expected = min(size, 2 * info["tokens"] - i * size)
                if shard["bytes"] != expected or expected <= 0:
                    raise ValueError("inconsistent shard layout")
                parts.append(np.memmap(path, mode="r", dtype="<u2"))
            if (
                sum(map(len, parts)) != info["tokens"]
                or not 0 < info["target"] <= info["tokens"]
                or info["target"] > TARGETS[split]
            ):
                raise ValueError("truncated stream or invalid target")
            if verify:
                self._verify_index(split, info)
        # The final whole document may extend past the frozen training view.
        count = (m["splits"]["train"]["target"] - 1) // context
        self.order = np.random.default_rng(seed).permutation(count)

    def _check_file(self, entry, name, verify):
        path = self.root / name
        if (
            entry["file"] != name
            or entry["bytes"] != path.stat().st_size
            or (verify and digest(path) != entry["sha256"])
        ):
            raise ValueError(f"corrupt corpus file: {name}")
        return path

    def _index(self, split):
        with (self.root / self.manifest["splits"][split]["index"]["file"]).open(
            "rb"
        ) as f:
            for line in f:
                yield json.loads(line)

    def _verify_index(self, split, info):
        boundaries = 0
        for shard in self.shards[split]:
            if shard.max() >= VOCAB or np.any(shard == 1):
                raise ValueError("invalid content token")
            boundaries += np.count_nonzero(shard == EOS)
        if boundaries != info["eos_count"]:
            raise ValueError("unexpected EOS count")
        seen = set()
        offset = total_bytes = 0
        for entry in self._index(split):
            key, start, end = entry["doc_id"], entry["start"], entry["end"]
            if (
                entry["split"] != split
                or len(key) != 64
                or bucket(key) != split
                or key in seen
                or start != offset + bool(offset)
                or not start < end <= info["tokens"]
                or entry["separator"] != (offset if offset else None)
                or (offset and self.read(split, offset, start)[0] != EOS)
                or entry["utf8_bytes"] <= 0
                or offset >= info["target"]
            ):
                raise ValueError(f"invalid {split} document index")
            seen.add(key)
            offset = end
            total_bytes += entry["utf8_bytes"]
        if (
            offset,
            len(seen),
            total_bytes,
            len(seen) - 1,
            offset - len(seen) + 1,
        ) != tuple(
            info[k]
            for k in (
                "tokens",
                "documents",
                "utf8_bytes",
                "eos_count",
                "content_tokens",
            )
        ):
            raise ValueError("inconsistent corpus totals")

    def spans(self, split, start, end):
        """Zero-copy views, including at a physical shard boundary."""
        if not 0 <= start < end <= self.manifest["splits"][split]["tokens"]:
            raise ValueError("invalid logical range")
        while start < end:
            part, local = divmod(start, self.capacity)
            span = self.shards[split][part][local : local + end - start]
            yield span
            start += len(span)

    def read(self, split, start, end):
        parts = list(self.spans(split, start, end))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def batch(self, step):
        rows = self.order[16 * step : 16 * (step + 1)]
        if step < 0 or len(rows) != 16:
            raise ValueError("training stream exhausted")
        # Copy spans straight into the one required int64 training buffer.
        z = np.empty((16, self.context + 1), dtype=np.int64)
        for dest, row in zip(z, rows):
            start = int(row) * self.context
            i = 0
            for span in self.spans("train", start, start + self.context + 1):
                dest[i : i + len(span)] = span
                i += len(span)
        return z[:, :-1], z[:, 1:]

    def iter_documents(self, split):
        for entry in self._index(split):
            data = self.read(split, entry["start"], entry["end"])
            yield Document(
                entry["doc_id"], entry["utf8_bytes"], len(data), data, self.context
            )

    def validation(self, limit=None, *, split="dev"):
        """Pack independent rows, never two documents within an attention context."""
        x = np.zeros((16, self.context), dtype=np.int64)
        y = np.full_like(x, -100)
        n = row = 0
        for doc in self.iter_documents(split):
            for inputs, targets in doc.blocks():
                size = len(targets) if limit is None else min(len(targets), limit)
                if size <= 0:
                    break
                x[row, :size], y[row, :size] = inputs[:size], targets[:size]
                n += size
                row += 1
                if limit is not None:
                    limit -= size
                if row == len(x):
                    yield x, y, n
                    x, y = np.zeros_like(x), np.full_like(y, -100)
                    n = row = 0
            if limit == 0:
                break
        if row:
            yield x[:row], y[:row], n
