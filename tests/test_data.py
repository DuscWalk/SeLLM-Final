import io
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from gdnlab.data import CONTEXT, TOKENS, Stage, Stories, curriculum, recall_batch
from gdnlab.probes import ASK, KEYS, NOISE, RESET, UNKNOWN, VALUES, WRITE
from scripts.prepare_stories import EOT, documents


class TrainingData(unittest.TestCase):
    def test_labels_by_replay(self):
        for step in (0, 63, 64, 125, 159, 160, 319, 320, 500, 800, 1023):
            stage = curriculum(29, step)
            self.check_batch(step, stage)
        for reset in (False, True):
            for extra in (False, True):
                self.check_batch(700, Stage(512, 64, 16, 8, reset, extra))

    def check_batch(self, step, s):
        x, y = recall_batch(29, step, s, tokens=16 * s.length)
        self.assertEqual(y.shape, (16, s.queries))
        for row, labels in zip(x, y, strict=True):
            memory = {}
            keys = set()
            markers = 0
            i = 0
            while i < len(row) - 2 * s.queries:
                if row[i] == WRITE:
                    k, v = row[i + 1 : i + 3]
                    self.assertIn(k, KEYS)
                    self.assertIn(v, VALUES)
                    keys.add(k)
                    memory[k] = v
                    i += 3
                elif row[i] == RESET:
                    markers += 1
                    memory.clear()
                    i += 1
                else:
                    self.assertIn(row[i], NOISE)
                    i += 1
            self.assertEqual(markers, int(s.reset))
            self.assertEqual(len(keys), s.keys)
            queries = row[i + 1 :: 2]
            self.assertEqual(len(set(queries)), s.queries)
            self.assertTrue(all(k in keys for k in queries))
            self.assertTrue((row[i::2] == ASK).all())
            np.testing.assert_array_equal(
                [memory.get(k, UNKNOWN) for k in queries], labels
            )

    def test_determinism_and_token_budget(self):
        for step in (15, 90, 250, 512):
            a, b = recall_batch(17, step)
            self.assertEqual(a.size, TOKENS)
            self.assertTrue(np.array_equal(a, recall_batch(17, step)[0]))
            self.assertFalse(np.array_equal(a, recall_batch(43, step)[0]))
        with self.assertRaises(ValueError):
            recall_batch(0, 0, Stage(64, 32, 16, 8, False))

    def test_raw_boundaries(self):
        raw = EOT.join(("incomplete", "first\n", "second", "partial"))
        for sz in (1, 3, 8, 13, 16, 1000):
            self.assertEqual(
                list(documents(io.StringIO(raw), "valid", sz)), ["first\n", "second"]
            )
            self.assertEqual(
                list(documents(io.StringIO(raw), "train", sz)),
                ["incomplete", "first\n", "second"],
            )

    def test_language_model_windows(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = {"vocab": 8192, "eos": 8191}
            for name, n in [("train", TOKENS * 2 + 1), ("valid", TOKENS + 39)]:
                z = np.arange(n, dtype="int64").astype("<u2") % 8192
                z.tofile(Path(d, f"{name}.bin"))
                manifest[name] = dict(tokens=n, sha256=sha256(z).hexdigest())
            Path(d, "manifest.json").write_text(json.dumps(manifest))
            stories = Stories(d, 17)
            self.assertEqual(sorted(stories.order), list(range(2 * TOKENS // CONTEXT)))
            for i in (0, 1):
                x, y = stories.batch(i)
                np.testing.assert_array_equal((x + 1) % 8192, y)
            with self.assertRaises(ValueError):
                stories.batch(2)
            targets = []
            for x, y, size in stories.validation():
                self.assertEqual(size, (y != -100).sum())
                targets.extend(y[y != -100])
            np.testing.assert_array_equal(targets, z[1:])
            self.assertEqual(sum(n for _, _, n in stories.validation(71)), 71)
            Path(d, "train.bin").write_bytes(b"1234")
            with self.assertRaises(ValueError):
                Stories(d, 17)
