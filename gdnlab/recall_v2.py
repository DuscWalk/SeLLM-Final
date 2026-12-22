"""B-R §6. All public curriculum/update numbers are one-based.

Stream IDs and purposes are part of the replay format. Neither iteration order
nor adding an evaluation changes a training sample.
"""

from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import numpy as np

from .probes import ASK, KEYS, NOISE, RESET, UNKNOWN, VALUES, WRITE

SPLITS = {"train": 1, "dev": 2, "test": 3, "pressure": 4, "pilot": 5}
PURPOSES = {"difficulty": 1, "events": 2, "noise": 3, "slots": 4}
CELLS = ("single_unknown", "repeat_unknown", "single_new", "repeat_new")
LENGTH_KEYS = {
    64: (6,),
    128: (8, 16),
    256: (8, 16, 32),
    512: (8, 32, 64),
    1024: (8, 32, 64),
    2048: (8, 32, 64),
}
PRESSURES = (0, 32, 128, 384)


def _rng(split, seed, step, row, purpose):
    return np.random.default_rng([SPLITS[split], seed, step, row, PURPOSES[purpose]])


def replay_oracle(tokens):
    """Parse a single stream independently of generation; return all ASK labels."""
    stream = iter(tokens.tolist() if isinstance(tokens, np.ndarray) else tokens)
    memory = {}
    answers = []
    for token in stream:
        if token == RESET:
            memory.clear()
        elif token == WRITE or token == ASK:
            key = next(stream, None)
            if key not in KEYS:
                raise ValueError("missing or invalid event key")
            if token == WRITE:
                value = next(stream, None)
                if value not in VALUES:
                    raise ValueError("missing or invalid write value")
                memory[key] = value
            else:
                answers.append(memory.get(key, UNKNOWN))
        elif token not in NOISE:
            raise ValueError("unexpected token outside event")
    return answers


class Stage(NamedTuple):
    length: int
    keys: tuple[int, ...]
    rewrite: bool
    reset: bool


def curriculum_v2(step):
    if not 1 <= step <= 3072:
        raise ValueError("expected update 1..3072")
    if step <= 64:
        length = 64
    elif step <= 160:
        length = 128
    elif step <= 320:
        length = 256
    elif step < 768:
        length = 512
    else:
        length = (512, 1024, 512, 2048)[(step - 768) % 4]
    return Stage(length, LENGTH_KEYS[length], step > 64, step > 160)


@dataclass(frozen=True)
class Row:
    index: int
    keys: int
    kind: str
    cells: tuple[int, ...]  # aligned with y, empty for non-RESET


class Microbatch(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    meta: list[Row]


def _sample(split, seed, step, row, length, n, kind, q, cell=0):
    rng = _rng(split, seed, step, row, "events")
    x = _rng(split, seed, step, row, "noise").integers(NOISE.start, NOISE.stop, length)
    # Indices into an independently permuted key pool. Values are drawn
    # without replacement so a rewrite differs from *every* old value.
    keys = rng.permutation(len(KEYS))[:n] + KEYS.start
    values = rng.permutation(len(VALUES)) + VALUES.start
    marker = None
    cells = ()
    if kind == "reset":
        a, b = rng.integers(2, 5, 2)
        cut = rng.integers(4, n + 1)
        before = [0, 2] + [1] * a + [3] * b + list(range(4, cut))
        after = [2, 3, *range(cut, n)]
        rng.shuffle(before)
        rng.shuffle(after)
        marker = len(before)
        events = before + after
        cells = (cell,) if q == 1 else tuple(rng.permutation(4).tolist())
        ask = list(cells)
        answers = [UNKNOWN if i < 2 else values[marker + after.index(i)] for i in ask]
    elif kind == "rewrite":
        # Randomize both occurrences of the designated, necessarily asked key.
        events = [*range(n), 0]
        rng.shuffle(events)
        ask = list(range(q))
        rng.shuffle(ask)
        last = {key: i for i, key in enumerate(events)}
        answers = [values[last[i]] for i in ask]
    else:
        events = list(range(n))
        ask = rng.permutation(n)[:q]
        answers = values[ask]

    slots = (length - 2 * q) // 3
    pos = 3 * np.sort(
        rng.choice(slots, len(events) + (marker is not None), replace=False)
    )
    if marker is not None:
        x[pos[marker]] = RESET
        pos = np.delete(pos, marker)
    x[pos], x[pos + 1], x[pos + 2] = WRITE, keys[events], values[: len(events)]
    x[-2 * q :: 2], x[-2 * q + 1 :: 2] = ASK, keys[ask]
    return x, answers, Row(row, n, kind, cells)


def recall_v2_batch(seed, step, *, tokens=32768, pilot=False):
    """Two microbatches in Q=1,4 order; P2 measures fixed 16×2048 RESET mix."""
    stage = curriculum_v2(step)
    split = "pilot" if pilot else "train"
    if pilot:
        stage = Stage(2048, LENGTH_KEYS[2048], True, True)
    length = stage.length
    rows, remainder = divmod(tokens, length)
    multiple = 16 if stage.reset else (4 if stage.rewrite else 2)
    if remainder or rows <= 0 or rows % multiple:
        raise ValueError(f"need a positive multiple of {multiple} complete rows")
    n = int(_rng(split, seed, step, 0, "difficulty").choice(stage.keys))
    batches = []
    half = rows // 2
    for offset, q in ((0, 1), (half, 4)):
        x = np.empty((half, length), dtype=np.int64)
        y = np.empty((half, q), dtype=np.int64)
        meta = []
        for i in range(half):
            if stage.reset and i < half // 2:
                kind = "reset"
            else:
                kind = "rewrite" if stage.rewrite and i % 2 else "ordinary"
            x[i], y[i], info = _sample(
                split, seed, step, offset + i, length, n, kind, q, i % 4
            )
            meta.append(info)
        batches.append(Microbatch(x, y, meta))
    return batches


def curriculum_v2b(step):
    if not 1 <= step <= 3072:
        raise ValueError("expected update 1..3072")
    if step <= 256:
        length = 64
    elif step <= 512:
        length = 128
    elif step <= 768:
        length = 256
    elif step <= 1280:
        length = 512
    else:
        length = (512, 1024, 512, 2048)[(step - 1281) % 4]
    return Stage(length, LENGTH_KEYS[length], step > 256, step > 512)


def recall_v2b_batch(seed, step, *, tokens=32768, pilot=False):
    """Dense early supervision, then 25% RESET rows with exact per-step cells."""
    stage = curriculum_v2b(step)
    split = "pilot" if pilot else "train"
    if pilot:
        stage = Stage(2048, LENGTH_KEYS[2048], True, True)
    length = stage.length
    rows, remainder = divmod(tokens, length)
    multiple = 16 if stage.reset else (2 if stage.rewrite else 1)
    if remainder or rows <= 0 or rows % multiple:
        raise ValueError(f"need a positive multiple of {multiple} complete rows")
    n = int(_rng(split, seed, step, 0, "difficulty").choice(stage.keys))
    q1 = rows // 4 if stage.reset else 0
    # Single-question RESET rows must come in quartets. At 2048 keep
    # all four single-question rows for ordinary/rewrite supervision.
    single_reset = max(4, q1 // 16 * 4) if q1 >= 8 else 0
    batches = []
    for offset, count, q, resets in (
        (0, q1, 1, single_reset),
        (q1, rows - q1, 4, q1 - single_reset),
    ):
        if not count:
            continue
        x = np.empty((count, length), dtype=np.int64)
        y = np.empty((count, q), dtype=np.int64)
        meta = []
        for i in range(count):
            kind = "rewrite" if stage.rewrite and i % 2 else "ordinary"
            if i < resets:
                kind = "reset"
            x[i], y[i], info = _sample(
                split, seed, step, offset + i, length, n, kind, q, i % 4
            )
            meta.append(info)
        batches.append(Microbatch(x, y, meta))
    return batches


class EvalBatch(NamedTuple):
    length: int
    keys: int | None  # dev draws from the length's curriculum
    kind: str
    x: np.ndarray
    y: np.ndarray
    meta: list[Row]


def _evaluation(split, seed, condition, length, keys, kind, cell=None):
    x = np.empty((128, length), dtype=np.int64)
    y = np.empty(128, dtype=np.int64)
    meta = []
    for row in range(128):
        n = keys or int(
            _rng(split, seed, condition, row, "difficulty").choice(LENGTH_KEYS[length])
        )
        x[row], labels, info = _sample(
            split,
            seed,
            condition,
            row,
            length,
            n,
            kind,
            1,
            row % 4 if cell is None else cell,
        )
        y[row] = labels[0]
        meta.append(info)
    return EvalBatch(length, keys, kind if cell is None else CELLS[cell], x, y, meta)


def dev_v2_suite(seed=5107, max_length=2048):
    """128 fixed single questions per stratum per exposed length."""
    for length in LENGTH_KEYS:
        if length <= max_length:
            for i, kind in enumerate(("ordinary", "rewrite", *CELLS)):
                yield _evaluation(
                    "dev",
                    seed,
                    length * 10 + i,
                    length,
                    None,
                    kind if i < 2 else "reset",
                    None if i < 2 else i - 2,
                )


def test_v2_grid(seed=6209):
    conditions = product(
        (8, 32, 64), (512, 1024, 2048, 4096), ("ordinary", "rewrite", "reset")
    )
    for i, (n, length, kind) in enumerate(conditions):
        yield _evaluation("test", seed, i, length, n, kind)


@dataclass(frozen=True)
class PressurePair:
    pair: int
    m: int
    diversity: int
    x: np.ndarray  # control-A, control-B, edit-A, edit-B; independent prefixes
    y: np.ndarray
    pool: np.ndarray
    slots: np.ndarray  # token offsets in activation priority order


def pressure_v2_suite(seed=6209):
    """Pair-major; (128,32) occurs once and belongs to both contrasts."""
    for pair in range(512):
        rng = _rng("pressure", seed, 0, pair, "events")
        keys = rng.permutation(len(KEYS)) + KEYS.start
        values = rng.permutation(len(VALUES)) + VALUES.start
        x = _rng("pressure", seed, 0, pair, "noise").integers(
            NOISE.start, NOISE.stop, 2048
        )
        pos = 3 * rng.choice(509 // 3, 32, replace=False)
        x[pos], x[pos + 1], x[pos + 2] = WRITE, keys[:32], values[:32]
        x[509:512] = WRITE, keys[0], values[0]
        x[-2] = ASK
        slot_rng = _rng("pressure", seed, 0, pair, "slots")
        slots = 512 + 3 * slot_rng.choice((2048 - 512 - 2) // 3, 384, replace=False)
        noise_values = slot_rng.integers(VALUES.start, VALUES.stop, 384)
        for m, d in [*((m, 32) for m in PRESSURES), (128, 1), (128, 96)]:
            pool = keys[32 : 32 + d]
            active = slots[:m]
            branches = np.tile(x, (4, 1))
            branches[:, active] = WRITE
            branches[:, active + 1] = pool[np.arange(m) % d]
            branches[:, active + 2] = noise_values[:m]
            branches[2:, 511] = values[32]
            branches[:, -1] = keys[[0, 1, 0, 1]]
            yield PressurePair(pair, m, d, branches, values[[0, 1, 32, 1]], pool, slots)


def pressure_auc(accuracies_by_m):
    """Return normalized trapezoidal AUC and the separate equally weighted mean."""
    if set(accuracies_by_m) != set(PRESSURES) or not all(
        0 <= a <= 1 for a in accuracies_by_m.values()
    ):
        raise ValueError("expected four accuracies for m=0,32,128,384")
    a = accuracies_by_m
    area = sum((j - i) * (a[i] + a[j]) for i, j in zip(PRESSURES, PRESSURES[1:]))
    return area / (2 * 384), sum(a.values()) / 4
