"""CPU replay of small public archives and deliberate corruption checks."""

import json
from pathlib import Path
import unittest

from scripts.archive import decode, fingerprint, load
from scripts.measurements import latency, train_tables, verify_evaluation
from scripts.paired import unpack


ROOT = Path(__file__).resolve().parents[1] / "results"


class Measurements(unittest.TestCase):
    def test_hash_preserves_exact_file_bytes(self):
        blob = {"manifest": {"x": fingerprint(b"abc")}, "records": {"x": "abc\n"}}
        with self.assertRaisesRegex(ValueError, "altered"):
            decode(blob)

    def test_latencies_and_raw_events(self):
        raw = load(ROOT / "raw", "speed-a01")["speed.json"]
        self.assertEqual(len(latency(raw)), 64)
        raw["cases"][-1]["cuda"]["raw_ms"].pop()
        with self.assertRaisesRegex(ValueError, "invalid timings"):
            latency(raw)
        raw["cases"].pop()
        with self.assertRaisesRegex(ValueError, "missing benchmark"):
            latency(raw)

    def test_lm_schedule_and_full_validation(self):
        raw = load(ROOT / "raw", "lm-17")
        models, curves = train_tables(raw)
        self.assertEqual((len(models), len(curves)), (3, 36))
        self.assertEqual(
            curves[-1]["validation_tokens"],
            json.loads((ROOT.parent / "configs" / "stories.json").read_text())["valid"][
                "tokens"
            ]
            - 1,
        )
        raw["delta-17.jsonl"][2]["step"] = 2
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            train_tables(raw)

    def test_weight_digest_mismatch(self):
        test = load(ROOT / "raw", "test-123")
        train = load(ROOT / "raw", "recall-123")
        data = unpack(ROOT / "answers.json.gz")
        verify_evaluation(test, train, data)
        test["result.json"]["completed"][0]["weight_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            verify_evaluation(test, train, data)
