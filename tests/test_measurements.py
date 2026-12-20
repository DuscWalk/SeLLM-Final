"""CPU replay of small public archives and deliberate corruption checks."""

import json
from pathlib import Path
import unittest

from scripts.archive import decode, fingerprint, load
from scripts.measurements import latency, train_tables, verify_evaluation
from scripts.paired import unpack
from scripts.boundaries import verify
from scripts.summary import read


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
        for model in models:
            points = [r for r in curves if r["arch"] == model["arch"]]
            self.assertEqual(points[-1]["update_seconds"], model["train_seconds"])
            self.assertEqual(
                points[0]["update_seconds"],
                sum(r["seconds"] for r in raw[model["arch"] + "-17.jsonl"][:256]),
            )
        raw["delta-17.jsonl"][2]["step"] = 2
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            train_tables(raw)

    def test_changed_prediction_with_unchanged_score(self):
        run = load(ROOT / "raw", "test-123")
        train = load(ROOT / "raw", "recall-123")
        data = unpack(ROOT / "answers.json.gz")
        row = data["softmax-17"][1][0]
        row[2] = (row[2] + 1) % 512  # leave the primary condition untouched
        with self.assertRaisesRegex(ValueError, "differs from GPU manifest"):
            verify_evaluation(run, train, data)

    def test_boundary_replay(self):
        run = load(ROOT / "raw", "boundary-17")
        models = {
            r["arch"] + "-" + r["seed"]: r
            for r in read(ROOT / "training.csv")
            if r["group"] == "lm"
        }
        rows, heads = verify(run, models)
        self.assertEqual(len(rows), 35)
        self.assertEqual(len(heads), 64)
        run["gated_delta-17-boundary.json"]["sums"]["natural"][0] += 1
        with self.assertRaisesRegex(ValueError, "bin aggregation"):
            verify(run, models)

    def test_weight_digest_mismatch(self):
        test = load(ROOT / "raw", "test-123")
        train = load(ROOT / "raw", "recall-123")
        data = unpack(ROOT / "answers.json.gz")
        verify_evaluation(test, train, data)
        test["result.json"]["completed"][0]["weight_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            verify_evaluation(test, train, data)
