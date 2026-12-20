import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "budget.py"


def project(*args):
    return subprocess.run(
        [sys.executable, SCRIPT, "lm", "--gpu-hour", "2.10", "--budget", "24", *args],
        capture_output=True,
        text=True,
    )


class BudgetTest(unittest.TestCase):
    def test_overhead_and_throughput_boundary(self):
        result = project("--tps", "23529", "23529", "23529")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("900,071,424 tokens", result.stdout)
        self.assertIn("$2.2586/h", result.stdout)
        self.assertIn("23529 tokens/s", result.stdout)
        self.assertEqual(project("--tps", "23528", "23528", "23528").returncode, 1)

    def test_slow_model_counts_at_its_actual_duration(self):
        # Arithmetic mean 30k > 23.5k, but the slow model alone exceeds the budget.
        result = project("--tps", "44000", "44000", "2000")
        self.assertEqual(result.returncode, 1)
        self.assertIn("OVER BUDGET", result.stdout)

    def test_reject_incomplete_or_invalid_inputs(self):
        for args in (("--steps", "0"), ("--tps", "1"), ("--tps", "1", "nan", "1")):
            self.assertEqual(project(*args).returncode, 2)
