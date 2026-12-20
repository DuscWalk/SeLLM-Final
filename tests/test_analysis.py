import unittest

import numpy as np

from scripts.paired import ARCHS, aggregate, common_harm, contrast, joint


class PairedStatistics(unittest.TestCase):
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
