from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np

from gdnlab.diagnostics import diagnose, disable, gates_summary, partitions
from gdnlab.evaluate import TEST_DIGEST, evaluate
from gdnlab.probes import WRITE, KEYS, NOISE, RESET, make_probe
from gdnlab.stress import pressure_grid, pressure_probes
from gdnlab.train import Plan, test_checkpoint as evaluate_checkpoint
from scripts.cloud import request_for, cli, app_for
from scripts.oracles import respond


class Diagnostics(unittest.TestCase):
    def test_levels(self):
        for n in (8, 32):
            previous = None
            for c in [c for c in pressure_grid(8) if c.keys == n]:
                ps = list(pressure_probes(c, split="dev"))
                for i, p in enumerate(ps):
                    regular = make_probe(i, split="dev", keys=n, length=2048)
                    if c.writes == 0:
                        self.assertEqual(p, regular)
                    old = set(regular.a.tokens[:510]) & set(KEYS)
                    a, b = p.a.tokens, p.control_a.tokens
                    self.assertEqual(len(a), 2048)
                    self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), 1)
                    self.assertEqual(a[:510], regular.a.tokens[:510])
                    self.assertEqual(a[510:-2].count(WRITE), c.writes)
                    self.assertFalse(old.intersection(a[510:-2]))
                    if previous:
                        diffs = [
                            (x, y)
                            for x, y in zip(previous[i].a.tokens, a, strict=True)
                            if x != y
                        ]
                        self.assertTrue(all(x in NOISE for x, _ in diffs))
                    for q in (p.a, p.b, p.control_a, p.control_b):
                        self.assertEqual(respond(q.tokens, "dictionary"), q.label)
                previous = ps

    def test_stress_manifest(self):
        def oracle(x):
            return [respond(row.tolist(), "dictionary") for row in x]

        pressure = evaluate(
            oracle, split="test", grid=pressure_grid(), source=pressure_probes
        )
        self.assertEqual(len(pressure["conditions"]), 8)
        self.assertTrue(
            all(c["metrics"]["joint_accuracy"] == 1.0 for c in pressure["conditions"])
        )
        self.assertEqual(
            pressure["sha256"],
            "e1d875aa03134699e513be0828694163b03e7acdd40d9046ae1e918ae3e114af",
        )

    def test_gate_survival(self):
        x = np.asarray([make_probe(1, reset=True, changes=0).b.tokens])
        masks = partitions(x)
        np.testing.assert_array_equal(sum(masks.values()), np.ones_like(x))
        beta = np.full((*x.shape, 2), 0.5)
        g = np.zeros_like(beta)
        g[x == RESET] = np.log([0.1, 0.2])
        r = gates_summary(x, g, beta)
        np.testing.assert_allclose(r["mean_survival"], [0.1, 0.2])
        self.assertEqual(r["by_type"]["reset"]["count"], 1)
        g.fill(-0.01)
        r = gates_summary(x, g, beta)
        idx = np.where(x[0, :-2] == x[0, -1])[0][-1]
        self.assertAlmostEqual(r["mean_log_survival"][0], -0.01 * (512 - idx - 2))

    def test_inference_switch_restored(self):
        mix = SimpleNamespace(gated=True, delta=True)
        model = SimpleNamespace(blocks=[SimpleNamespace(mix=mix)])
        with self.assertRaises(RuntimeError):
            with disable(model, "delta"):
                self.assertFalse(mix.delta)
                self.assertTrue(mix.gated)
                raise RuntimeError("interrupted")
        self.assertTrue(mix.delta)
        with disable(model, "decay"):
            self.assertFalse(mix.gated)
        self.assertTrue(mix.gated)

    def test_diagnose_orchestration_with_stubs(self):
        mixer = SimpleNamespace(gated=True, delta=True)
        net = SimpleNamespace(blocks=[SimpleNamespace(mix=mixer)])
        seen = []

        def pretend(predict, *, split, grid, **kwargs):
            seen.append((split, len(grid), mixer.gated, mixer.delta))
            return {"sha256": "fixture"}

        plan = Plan(
            "diagnose", "recall", ("gated_delta",), (17,), 1024, 0.002, source="raw"
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch("gdnlab.diagnostics.restore_model") as restore,
            patch("gdnlab.diagnostics.torch.autocast", return_value=nullcontext()),
            patch("gdnlab.diagnostics.digest_file", return_value="checkpoint"),
            patch(
                "gdnlab.diagnostics.gate_probe",
                side_effect=lambda model, k, reset: [k, reset],
            ),
            patch("gdnlab.diagnostics.evaluate", side_effect=pretend),
        ):
            restore.return_value.eval.return_value = net
            result = diagnose(plan, "gated_delta", 17, Path(root), Mock(), Mock())
            self.assertEqual(result["pressure_sha256"], "fixture")
            raw = json.loads(Path(root, "gated_delta-17-diagnostic.json").read_text())
            self.assertEqual(raw["gates"], [[32, False], [32, True]])
            self.assertEqual(list(raw["interventions"]), ["none", "decay", "delta"])
            self.assertEqual(
                seen,
                [
                    ("test", 8, True, True),
                    ("dev", 4, True, True),
                    ("dev", 4, False, True),
                    ("dev", 4, True, False),
                ],
            )
            self.assertTrue(mixer.gated and mixer.delta)

    def test_checkpoint_reader_and_grid_export(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "eval")
            path.mkdir()
            for mode in ("diagnose", "test"):
                spec = request_for(
                    cli(
                        [
                            mode,
                            "--task",
                            "recall",
                            "--id",
                            "dry-eval",
                            "--gpu",
                            "A100-80GB",
                            "--source",
                            "recall-123",
                        ]
                    )
                )
                plan = Plan(**spec["plan"])
                app_for(spec)
                self.assertEqual(plan.mode, mode)
            metrics = {
                "sha256": TEST_DIGEST,
                "conditions": [{"metrics": {"joint_accuracy": 0.5}}],
            }
            with (
                patch("gdnlab.train.restore_model") as restore,
                patch("gdnlab.train.validate", return_value=metrics),
                patch("gdnlab.train.digest_file", return_value="abc"),
            ):
                result = evaluate_checkpoint(plan, "delta", 17, path, Mock())
                restore.assert_called_once_with(
                    path.parent / "recall-123/delta-17.pt",
                    plan.config("delta"),
                    17,
                    1024,
                )
                self.assertEqual(result["primary"]["joint_accuracy"], 0.5)
                self.assertEqual(
                    json.loads((path / "delta-17-test.json").read_text()), metrics
                )
