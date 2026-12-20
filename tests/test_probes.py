import hashlib
import struct
import unittest
from itertools import product

from gdnlab.probes import (
    ASK,
    KEYS,
    NOISE,
    RESET,
    UNKNOWN,
    VALUES,
    WRITE,
    evaluation_grid,
    evaluation_probes,
    make_probe,
)


def replay(tokens):
    """Parse raw tokens independently of the generator; no learned predictions."""
    memory = {}
    writes = []
    i = 0
    while i < len(tokens) - 2:
        if tokens[i] == WRITE:
            key, value = tokens[i + 1 : i + 3]
            if key not in KEYS or value not in VALUES:
                raise ValueError("malformed write")
            writes.append((key, value))
            memory[key] = value
            i += 3
        elif tokens[i] == RESET:
            memory.clear()
            i += 1
        elif tokens[i] in NOISE:
            i += 1
        else:
            raise ValueError("unexpected token")
    if i != len(tokens) - 2 or tokens[i] != ASK or tokens[-1] not in KEYS:
        raise ValueError("malformed query")
    return memory.get(tokens[-1], UNKNOWN), writes


class ProbeTest(unittest.TestCase):
    def test_dev_manifest(self):
        # Lock the development data without committing 17M input tokens. A new
        # generator version needs an explicit manifest update and a new run ID.
        digest = hashlib.sha256()
        queries = 0
        for condition in evaluation_grid():
            for p in evaluation_probes(condition):
                for q in (p.a, p.b, p.control_a, p.control_b):
                    if q is None:
                        continue
                    self.assertEqual(replay(q.tokens)[0], q.label)
                    digest.update(
                        struct.pack(f"<{condition.length + 1}H", *q.tokens, q.label)
                    )
                    queries += 1
        self.assertEqual(queries, 15_360)
        self.assertEqual(
            digest.hexdigest(),
            "f39b841d3b5239edd518e0364ccb8affd9964e223d02bf3a1d961035ba2bbfb9",
        )

    def test_grid_size_and_token_cost(self):
        grid = list(evaluation_grid())
        self.assertEqual(
            len({(c.keys, c.length, c.changes, c.reset) for c in grid}), 36
        )
        self.assertEqual(grid[0].samples, 512)
        self.assertEqual(sum(c.queries * c.length for c in grid), 17_301_504)

    def test_split_isolation(self):
        probes = {make_probe(1, split=s) for s in ("train", "dev", "test")}
        self.assertEqual(len(probes), 3)

    def test_grid(self):
        for seed, keys, length, changes in product(
            range(5), (8, 32, 64), (512, 1024, 2048), (1, 4)
        ):
            p = make_probe(seed, keys=keys, length=length, changes=changes)
            for q in (p.a, p.b, p.control_a, p.control_b):
                self.assertEqual(len(q.tokens), length)
                self.assertEqual(replay(q.tokens)[0], q.label)
            self.assertEqual(p.a.tokens[:-1], p.b.tokens[:-1])
            self.assertEqual(p.control_a.tokens[:-1], p.control_b.tokens[:-1])
            self.assertNotEqual(p.a.tokens[-1], p.b.tokens[-1])
            self.assertEqual(p.b.label, p.control_b.label)
            self.assertNotEqual(p.a.label, p.control_a.label)
            self.assertEqual(
                [
                    (x, y)
                    for x, y in zip(p.a.tokens, p.control_a.tokens, strict=True)
                    if x != y
                ],
                [(p.a.label, p.control_a.label)],
            )
            _, writes = replay(p.a.tokens)
            self.assertEqual(len({k for k, _ in writes}), keys)
            history = [v for k, v in writes if k == p.a.tokens[-1]]
            self.assertEqual(len(history), changes + 1)
            self.assertEqual(history[-2], p.control_a.label)
            self.assertNotIn(writes[-1][1], (p.a.label, p.b.label))

    def test_zero_changes_and_reset(self):
        for seed, reset in product(range(12), (False, True)):
            p = make_probe(seed, changes=0, reset=reset)
            self.assertIsNone(p.control_a)
            self.assertIsNone(p.control_b)
            self.assertEqual(p.a.tokens.count(RESET), int(reset))
            self.assertEqual(p.b.label == UNKNOWN, reset)
            self.assertIn(p.a.label, VALUES)
            if reset:
                for q in (p.a, p.b):
                    self.assertEqual(q.tokens[:-2].count(q.tokens[-1]), 1 + seed % 2)
            for q in (p.a, p.b):
                answer, writes = replay(q.tokens)
                self.assertEqual(answer, q.label)
                if not reset:
                    self.assertEqual(len(writes), len(set(k for k, _ in writes)))

    def test_controlled_axes(self):
        for seed in range(12):
            small = make_probe(seed, keys=8)
            long = make_probe(seed, keys=8, length=2048)
            large = make_probe(seed, keys=64)
            four = make_probe(seed, keys=8, changes=4)
            self.assertEqual(small, make_probe(seed, keys=8))
            self.assertEqual(long.a.tokens[:510], small.a.tokens[:-2])
            self.assertTrue(all(x in NOISE for x in long.a.tokens[510:-2]))
            for p, delta in ((large, 56), (four, 3)):
                pairs = list(zip(small.a.tokens, p.a.tokens, strict=True))
                self.assertTrue(all(x == y or x in NOISE for x, y in pairs))
                self.assertEqual(sum(x != y for x, y in pairs), delta * 3)
                self.assertEqual(small.a.label, p.a.label)
                self.assertEqual(small.b.label, p.b.label)

    def test_invalid_condition(self):
        for kwargs in (
            dict(keys=2),
            dict(length=32),
            dict(changes=2),
            dict(reset=True),
            dict(split="typo"),
        ):
            with self.assertRaises(ValueError):
                make_probe(0, **kwargs)
