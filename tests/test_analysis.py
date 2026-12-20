import unittest

import numpy as np

from gdnlab.probes import Condition
from gdnlab.evaluate import evaluate
from scripts.paired import (
    ARCHS,
    aggregate,
    common_harm,
    contrast,
    joint,
    fixture,
    validate_answers,
    validate_grid,
)


class PairedStatistics(unittest.TestCase):
    def test_prediction_validation(self):
        grid = [Condition(32, 512, 1, False, 2), Condition(8, 512, 0, True, 3)]
        digest, labels = fixture(grid)
        called = evaluate(lambda x: x[:, -1], split="test", grid=grid)
        rows = validate_grid(called, grid, "test", digest)
        validate_answers(rows, labels)
        for col, v in [(0, 0), (4, 0), (2, 512), (2, -1), (2, False)]:
            prev = rows[0][0][col]
            rows[0][0][col] = v
            with self.assertRaises(ValueError):
                validate_answers(rows, labels)
            rows[0][0][col] = prev
        with self.assertRaises(ValueError):
            validate_grid(called, grid, "dev", digest)
        with self.assertRaises(ValueError):
            validate_answers(rows[:-1], labels)
        called["conditions"][0]["metrics"]["joint_accuracy"] = -1
        with self.assertRaises(ValueError):
            validate_grid(called, grid, "test", digest)

    def test_shared_eligible_and_paired_delta(self):
        perfect = [9, 2, 9, 2, 8, 8, 2]
        harmed = [9, 2, 9, 3, 8, 8, 2]
        reversed_error = [9, 2, 9, 2, 8, 8, 3]
        rows = {name: [perfect, perfect, perfect] for name in ARCHS}
        rows["gated_delta"] = [harmed, reversed_error, perfect]
        rows["delta"] = [perfect, perfect, reversed_error]
        rows["softmax"] = [reversed_error, perfect, perfect]
        self.assertEqual(common_harm(rows, ARCHS)["gated_delta"], (0, 0))
        shared = common_harm(rows, ["delta", "gated_delta"])
        self.assertEqual(shared, {"delta": (0, 1), "gated_delta": (1, 1)})
        effects = contrast(rows)
        np.testing.assert_array_equal(effects["gdn_minus_delta"], [-1, 0, 0])
        np.testing.assert_array_equal(effects["delta_main"], [-0.5, 0, 0])
        np.testing.assert_array_equal(effects["interaction"], [-1, 0, 0])
        self.assertEqual(joint(rows["gated_delta"]).sum(), 2.0)
        rows["softmax"] = [[80, 2, 80, 2, 8, 8, 2], perfect, perfect]
        with self.assertRaises(ValueError):
            common_harm(rows, ARCHS)

    def test_bootstrap_resamples_examples_not_seed_pairs(self):
        # The two columns are exact opposites, across seeds their average is
        # identically zero. Independent resampling per seed would break this.
        out = aggregate([[1, -1], [-1, 1], [0, 0]])
        self.assertEqual(out["sample_bootstrap_fixed_seeds"], [0.0, 0.0])
        out = aggregate([[1, 1], [-1, -1], [0, 0]])
        self.assertEqual(out["sd"], 1.0)
