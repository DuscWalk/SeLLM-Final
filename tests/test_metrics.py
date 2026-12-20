import unittest

from gdnlab.metrics import RewriteProbe, summarize


def probe(a: int, b: int, *, control_b: int = 23) -> RewriteProbe:
    # Control: A=17, B=23, A=17. Edited: A=17, B=23, A=91.
    return RewriteProbe(17, 91, 23, 17, control_b, a, b)


class RewriteMetricsTest(unittest.TestCase):
    def test_correct_pair(self):
        result = summarize([probe(91, 23)])
        self.assertEqual(result["joint_accuracy"], 1)
        self.assertEqual(result["harm_rate"], 0)

    def test_separate_stale_from_unrelated_error(self):
        result = summarize([probe(17, 23), probe(6, 23)])
        self.assertEqual(result["rewrite_accuracy"], 0)
        self.assertEqual(result["stale_rate"], 0.5)
        self.assertEqual(result["other_error_rate"], 0.5)

    def test_joint_is_not_product_of_marginals(self):
        result = summarize([probe(91, 6), probe(17, 23)])
        self.assertEqual(result["rewrite_accuracy"], 0.5)
        self.assertEqual(result["retention_accuracy"], 0.5)
        self.assertEqual(result["joint_accuracy"], 0)

    def test_harm_is_conditional_on_control_b(self):
        result = summarize([probe(91, 23), probe(91, 6), probe(91, 6, control_b=6)])
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["harm_eligible"], 2)
        self.assertEqual(result["harm_count"], 1)
        self.assertEqual(result["harm_rate"], 0.5)

    def test_undefined_harm_is_not_zero(self):
        result = summarize([probe(91, 23, control_b=6)])
        self.assertIsNone(result["harm_rate"])
        self.assertEqual(result["harm_eligible"], 0)

    def test_empty_and_noop_cases_are_not_rewrites(self):
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            RewriteProbe(17, 17, 23, 17, 23, 17, 23)
