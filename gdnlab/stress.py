"""Prespecified, fixed-length post-edit load stress test. See docs/freeze.md."""

from dataclasses import dataclass
from random import Random

from .probes import KEYS, VALUES, WRITE, Condition, Probe, Query, make_probe


@dataclass(frozen=True)
class Pressure(Condition):
    writes: int


def pressure_grid(samples=128):
    return [
        Pressure(k, 2048, 1, False, samples, w)
        for k in (8, 32)
        for w in (0, 32, 128, 384)
    ]


def pressure_probes(condition, *, split):
    c = condition
    if (
        c.length != 2048
        or c.keys not in (8, 32)
        or c.changes != 1
        or c.reset
        or c.writes not in (0, 32, 128, 384)
    ):
        raise ValueError("unsupported pressure condition")
    for i in range(c.samples):
        p = make_probe(i, split=split, keys=c.keys, length=2048, changes=1)
        rng = Random(f"load:{split}:{i}")
        # Sampling positions BEFORE generating writes and without replacement
        # makes 32/128/384 nested. No new key occurs in the base history.
        positions = rng.sample(range(510, 2046, 3), 384)
        keys = sorted(set(KEYS).difference(p.a.tokens[:510]))
        values = sorted(
            set(VALUES).difference(p.a.tokens[:510], p.control_a.tokens[:510])
        )
        rng.shuffle(keys)
        tail = list(p.a.tokens[510:-2])
        for j, pos in enumerate(positions[: c.writes]):
            idx = pos - 510
            tail[idx : idx + 3] = WRITE, keys[j % len(keys)], rng.choice(values)

        def append(q):
            return Query((*q.tokens[:510], *tail, *q.tokens[-2:]), q.label)

        yield Probe(*(append(q) for q in (p.a, p.b, p.control_a, p.control_b)))
