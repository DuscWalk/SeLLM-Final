"""Independent dense supervision for training; evaluation stays in probes.py."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .probes import ASK, KEYS, NOISE, RESET, UNKNOWN, VALUES, WRITE

TOKENS = 32_768
CONTEXT = 1024


@dataclass(frozen=True)
class Stage:
    length: int
    keys: int
    queries: int
    edits: int
    reset: bool
    extra_history: bool = False


def curriculum(seed, step):
    """Fixed step-indexed curriculum, not selected by accuracy of any variant."""
    if step < 0:
        raise ValueError("negative step")
    if step < 64:
        return Stage(64, 6, 4, 0, False)
    select = np.random.default_rng([seed, step, 1])
    if step < 160:
        length, keys, queries = 128, int(select.choice([8, 16])), 8
    elif step < 320:
        length, keys, queries = 256, int(select.choice([8, 16, 32])), 8
    else:
        length, keys = 512, int(select.choice([8, 32, 32, 64]))
        queries = min(16, keys)
    reset = step >= 160 and select.random() < 0.2
    edits = min(8, keys // 2) if reset or select.random() < 0.8 else 0
    extra = bool(edits and select.random() < 0.4)
    return Stage(length, keys, queries, edits, reset, extra)


def recall_batch(seed, step, stage=None, *, tokens=TOKENS):
    """Return [B,T] input ids and [B,Q] labels for the last Q ASK-key pairs.

    Training answers are never input tokens following a question. At test time
    there is only a single question per branch. Each step has its own RNG so
    evaluation, retries, model dimensions and device count cannot move the stream.
    """
    spec = stage or curriculum(seed, step)
    t, n, q, m = spec.length, spec.keys, spec.queries, spec.edits
    extra = 3 if spec.extra_history else 0
    if (
        tokens <= 0
        or t <= 0
        or tokens % t
        or not 1 <= q <= n <= 64
        or (m and (m + 2 > n or q - min(m, q // 2) > n - m))
        or not 0 <= m <= n // 2
        or not 0 <= step
        or (extra and not m)
        or (spec.reset and not m)
    ):
        raise ValueError("invalid training stage")
    slots = (t - 2 * q) // 3
    events = n + m + extra + int(spec.reset)
    if events > slots:
        raise ValueError("not enough room for writes")
    batch = tokens // t
    rng = np.random.default_rng([seed, step, 2])
    row = np.arange(batch)[:, None]

    def choose(total, count):
        # Sorted-by-random-priority indices are a draw without replacement.
        return np.argsort(rng.random((batch, total)), axis=1)[:, :count]

    keys = KEYS.start + choose(len(KEYS), n)
    values = VALUES.start + choose(len(VALUES), n + m + extra)
    x = rng.integers(NOISE.start, NOISE.stop, size=(batch, t), dtype=np.int64)
    times = 3 * np.sort(choose(slots, events), axis=1)

    def put(pos, key, value):
        x[row, pos] = WRITE
        x[row, pos + 1] = key
        x[row, pos + 2] = value

    # Initial writes include all keys to be edited and at least two unrelated
    # ones. Remaining unique writes may occur either side of the intervention.
    pre = n if m == 0 else int(rng.integers(m + 2, n + 1))
    early = times[:, : pre + extra]
    early = early[row, choose(early.shape[1], early.shape[1])]
    first = early[:, :pre].copy()
    if extra:
        history = np.sort(
            np.concatenate([first[:, :1], early[:, pre:]], axis=1), axis=1
        )
        first[:, 0] = history[:, -1]
        put(history[:, :-1], keys[:, :1], values[:, n + m :])
    put(first, keys[:, :pre], values[:, :pre])
    answer = values[:, :n].copy()
    if spec.reset:
        # no external state reset; the marker alone is observed
        x[np.arange(batch), times[:, pre + extra]] = RESET
        answer[:, :pre] = UNKNOWN
    if m:
        late = times[:, pre + extra + int(spec.reset) :]
        late = late[row, choose(late.shape[1], late.shape[1])]
        changed = np.where(
            rng.random((batch, m)) < 0.75, values[:, n : n + m], values[:, :m]
        )
        put(late[:, :m], keys[:, :m], changed)
        answer[:, :m] = changed
        put(late[:, m:], keys[:, pre:], values[:, pre:n])
    targeted = min(m, q // 2)
    if targeted:
        selected = np.concatenate(
            (choose(m, targeted), m + choose(n - m, q - targeted)), axis=1
        )
        selected = selected[row, choose(q, q)]
    else:
        selected = choose(n, q)
    x[:, -2 * q :: 2] = ASK
    x[:, -2 * q + 1 :: 2] = keys[row, selected]
    return x, answer[row, selected]


class Stories:
    """Memory-mapped uint16 tokens. No repeated or wrapped training windows."""

    def __init__(self, root, seed, *, verify=True):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest["vocab"] != 8192 or self.manifest["eos"] != 8191:
            raise ValueError("expected the public 8192-entry encoding")
        for name in ("train", "valid"):
            arr = np.memmap(root / f"{name}.bin", dtype="<u2", mode="r")
            info = self.manifest[name]
            if len(arr) != info["tokens"] or (
                verify and sha256(arr).hexdigest() != info["sha256"]
            ):
                raise ValueError(f"corrupt {name} stream")
            setattr(self, name, arr)
        self.order = np.random.default_rng(seed).permutation(
            (len(self.train) - 1) // CONTEXT
        )

    def batch(self, step):
        batch = TOKENS // CONTEXT
        rows = self.order[step * batch : (step + 1) * batch]
        if step < 0 or len(rows) != batch:
            raise ValueError("training stream exhausted")
        z = self.train[rows[:, None] * CONTEXT + np.arange(CONTEXT + 1)].astype(
            np.int64
        )
        return z[:, :-1], z[:, 1:]

    def validation(self, limit=None):
        """Score each requested next-token target once, including the tail."""
        n = len(self.valid) - 1
        if limit is not None:
            n = min(limit, n)
        for i in range(0, n, TOKENS):
            size = min(TOKENS, n - i)
            # Pad the final batch so the fast backend sees a full context.
            # The scorer masks the padded targets, and all mixers are causal.
            buf = np.zeros(
                ((size + CONTEXT - 1) // CONTEXT) * CONTEXT + 1, dtype=np.int64
            )
            buf[: size + 1] = self.valid[i : i + size + 1]
            target = buf[1:].copy()
            target[size:] = -100
            yield buf[:-1].reshape(-1, CONTEXT), target.reshape(-1, CONTEXT), size
