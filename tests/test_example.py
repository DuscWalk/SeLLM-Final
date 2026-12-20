import unittest
from scripts.example import inspect, parse


class Examples(unittest.TestCase):
    def test_examples(self):
        self.assertIn("Control differs", inspect(parse([])))
        self.assertIn(
            "B harmed", inspect(parse("--seed 29 --writes 128 --sample 39".split()))
        )
        self.assertIn("UNKNOWN", inspect(parse(["--reset"])))
        self.assertNotIn(
            "Control differs", inspect(parse("--edits 0 --no-bind-init".split()))
        )
        self.assertIn(
            "bind=False", inspect(parse("--writes 128 --no-bind-init".split()))
        )
        with self.assertRaises(ValueError):
            inspect(parse(["--writes", "0", "--sample", "128"]))
