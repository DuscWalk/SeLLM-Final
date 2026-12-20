"""Deterministic evaluation fixtures. No model, tensor library or cloud access."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from random import Random

WRITE, ASK, RESET, UNKNOWN = range(4)
KEYS = range(4, 132)
VALUES = range(132, 388)
NOISE = range(388, 512)
BASE_LENGTH = 512
KEY_COUNTS = (8, 32, 64)
LENGTHS = (512, 1024, 2048)


@dataclass(frozen=True)
class Condition:
    keys: int
    length: int
    changes: int
    reset: bool
    samples: int

    @property
    def queries(self) -> int:
        return self.samples * (4 if self.changes else 2)


def evaluation_grid() -> Iterator[Condition]:
    """Primary comparison first, then paired diagnostics and two baselines."""
    primary = (32, 512, 1)
    yield Condition(*primary, reset=False, samples=512)
    for keys, length, changes in product(KEY_COUNTS, LENGTHS, (1, 4, 0)):
        if (keys, length, changes) != primary:
            yield Condition(keys, length, changes, reset=False, samples=128)
        if changes == 0:
            yield Condition(keys, length, changes, reset=True, samples=128)


@dataclass(frozen=True)
class Query:
    tokens: tuple[int, ...]
    label: int


@dataclass(frozen=True)
class Probe:
    """Two independent queries. Only rewrite probes have a matched control."""

    a: Query
    b: Query
    control_a: Query | None = None
    control_b: Query | None = None


def make_probe(
    seed: int,
    *,
    split: str = "dev",
    keys: int = 32,
    length: int = BASE_LENGTH,
    changes: int = 1,
    reset: bool = False,
) -> Probe:
    """Draw one evaluation probe. Use the same seed to vary exactly one grid axis.

    changes=0 is ordinary recall. For reset=True, set changes=0; A is written
    after RESET and B must return UNKNOWN. Labels are separate from input IDs.
    """
    if split not in ("train", "dev", "test") or seed < 0:
        raise ValueError("Expected train/dev/test and a nonnegative sample ID")
    if keys not in KEY_COUNTS or length not in LENGTHS:
        raise ValueError("Unsupported key count or context length")
    if changes not in (0, 1, 4) or (reset and changes != 0):
        raise ValueError("Expected 0, 1 or 4 changes, and 0 for a RESET probe")

    rng = Random(f"{split}:{seed}")
    # Draw the full 64-key layout first, even for a smaller condition. Otherwise
    # increasing capacity would also change keys, values and intervention time.
    choices = rng.sample(KEYS, 64)
    values = rng.sample(VALUES, 72)
    # Four distractor edits make the target neither the only repeated key nor
    # the last written value. Vary the rank of the target among these edits.
    slots = range(0, BASE_LENGTH - 2, 3)
    events = sorted(rng.sample(slots, 15))
    before = rng.sample(events[:9], 9)
    a_slots = sorted(before[:4])
    reset_slot = events[9]
    edit_slot = rng.choice(events[10:-1])
    decoy_slots = [slot for slot in events[10:] if slot != edit_slot]
    others = rng.sample(sorted(set(slots).difference(events)), 58)
    # Sometimes repeat distractor values to avoid uniquely marking the control.
    repeat = [rng.getrandbits(1) for _ in decoy_slots]
    # Draw noise last so longer contexts simply append more noise.
    prefix = rng.choices(NOISE, k=length - 2)

    def write(slot: int, key: int, value: int) -> None:
        prefix[slot : slot + 3] = (WRITE, key, value)

    a, b = choices[:2]
    old, keep, new = values[0], values[1], values[64]
    if reset:
        # Equal key counts within a probe: frequency alone must not identify
        # the UNKNOWN query. Alternate one vs. two appearances of both keys.
        if seed % 2:
            write(a_slots[-1], a, old)
            write(a_slots[0], b, values[65])
        prefix[reset_slot] = RESET
    else:
        if changes == 4:
            for slot, value in zip(a_slots[:3], values[65:68], strict=True):
                write(slot, a, value)
        write(a_slots[-1], a, old)
    for i, slot in enumerate(before[4:] + others[: keys - 6], start=1):
        write(slot, choices[i], values[i])
    if reset or changes:
        for i, slot in enumerate(decoy_slots):
            write(slot, choices[2 + i], values[2 + i] if repeat[i] else values[68 + i])

    def ask(key: int, label: int) -> Query:
        return Query((*prefix, ASK, key), label)

    if reset:
        write(edit_slot, a, new)
        return Probe(ask(a, new), ask(b, UNKNOWN))
    if not changes:
        return Probe(ask(a, old), ask(b, keep))
    write(edit_slot, a, old)
    control_a, control_b = ask(a, old), ask(b, keep)
    write(edit_slot, a, new)
    return Probe(ask(a, new), ask(b, keep), control_a, control_b)


def evaluation_probes(condition: Condition, *, split: str = "dev") -> Iterator[Probe]:
    """Keep the sample IDs equal across the grid; stream one example at a time."""
    for seed in range(condition.samples):
        yield make_probe(
            seed,
            split=split,
            keys=condition.keys,
            length=condition.length,
            changes=condition.changes,
            reset=condition.reset,
        )
