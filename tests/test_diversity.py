from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from gdnlab.diagnostics import diagnose
from gdnlab.evaluate import evaluate, flatten
from gdnlab.probes import KEYS, WRITE
from gdnlab.stress import diversity_grid, pressure_grid, pressure_probes
from gdnlab.train import Plan
from scripts.cloud import app_for, cli, request_for
from scripts.diversity import FULL, NEW, align, extract
from scripts.oracles import respond
from scripts.paired import fixture
from scripts.summary import aggregate_recall


class DiversityTest(unittest.TestCase):
    def test_only_tail_key_ids_change(self):
        grid = diversity_grid(include_original=True)
        self.assertEqual(len(grid), 11)
        self.assertEqual(len(diversity_grid()), 8)
        self.assertEqual(fixture(grid, source=pressure_probes)[0], FULL)
        base = {c.writes: c for c in pressure_grid() if c.keys == 32}
        for c in grid:
            for p, original in zip(
                pressure_probes(c, split="test"),
                pressure_probes(base[c.writes], split="test"),
                strict=True,
            ):
                if c.original:
                    self.assertEqual(p, original)
                log = p.a.tokens
                keys = [log[i + 1] for i in range(510, 2046, 3) if log[i] == WRITE]
                self.assertEqual((len(keys), len(set(keys))), (c.writes, c.tail_keys))
                counts = Counter(keys).values()
                self.assertLessEqual(max(counts) - min(counts), 1)
                self.assertFalse(set(keys).intersection(log[:510]))
                for q, r in zip(flatten([p]), flatten([original]), strict=True):
                    self.assertEqual(q.label, r.label)
                    self.assertEqual(q.tokens[:510], r.tokens[:510])
                    self.assertEqual(q.tokens[-2:], r.tokens[-2:])
                    self.assertEqual(log[510:-2], q.tokens[510:-2])
                self.assertTrue(
                    all(
                        i % 3 == 1 and x in KEYS and y in KEYS
                        for i, (x, y) in enumerate(
                            zip(log, original.a.tokens, strict=True)
                        )
                        if x != y
                    )
                )
        with self.assertRaises(ValueError):
            next(pressure_probes(replace(grid[0], tail_keys=96), split="dev"))

    def test_two_dry_plans_and_dictionary_worker(self):
        plans = []
        for init in (True, False):
            opts = ["--task", "recall", "--gpu", "A100-80GB", "--seconds", "720"]
            opts += (
                ["--id", "keys-bind", "--source", "recall-123"]
                if init
                else ["--id", "keys-nobind", "--source", "nobind-123", "--no-bind-init"]
            )
            req = request_for(cli(["diversity", *opts]))
            app_for(req)
            plan = Plan(**req["plan"])
            self.assertEqual(plan.config("gated_delta").bind_init, init)
            self.assertEqual(
                (len(plan.archs), plan.steps, plan.seeds), (5, 1024, (17, 29, 43))
            )
            plans.append(plan)
        with self.assertRaises(ValueError):
            request_for(cli(["diversity", "--id", "dry-check"]))

        def dictionary(predict, **opts):
            self.assertEqual(opts["grid"], diversity_grid())
            return evaluate(
                lambda x: [respond(row.tolist(), "dictionary") for row in x], **opts
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch("gdnlab.diagnostics.restore_model") as restore,
            patch("gdnlab.diagnostics.digest_file", return_value="hash"),
            patch("gdnlab.diagnostics.torch.autocast", return_value=nullcontext()),
            patch("gdnlab.diagnostics.evaluate", side_effect=dictionary),
            patch("gdnlab.diagnostics.gate_probe") as gates,
        ):
            key = "gated_delta-29"
            result = diagnose(plans[1], "gated_delta", 29, Path(d), Mock(), Mock())
            self.assertEqual(result["pressure_sha256"], NEW)
            gates.assert_not_called()
            restore.return_value.eval.return_value.assert_not_called()
            raw = json.loads((Path(d) / f"{key}-diversity.json").read_text())
            self.assertTrue(
                all(
                    r["metrics"]["joint_accuracy"] == 1
                    for r in raw["pressure"]["conditions"]
                )
            )
            data = extract(Path(d))
            prior = {
                key: dict(
                    weight_sha256="hash", pressure=[c.writes for c in pressure_grid()]
                )
            }
            grid = diversity_grid(include_original=True)
            aligned = align(data, prior, grid)[key]
            self.assertEqual(
                [x for c, x in zip(grid, aligned, strict=True) if c.original],
                [32, 128, 384],
            )
            prior[key]["weight_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "different diversity"):
                align(data, prior, grid)

    def test_cell_summary_does_not_skip_zero_or_pool_distinct_key_counts(self):
        rows = [
            dict(
                arch="t",
                seed=s,
                keys=32,
                length=2048,
                changes=1,
                reset=False,
                samples=128,
                writes=32,
                tail_keys=u,
                joint_accuracy=0,
                harm_eligible=0,
                harm_count=0,
            )
            for s in (17, 29, 43)
            for u in (1, 8)
        ]
        output = list(aggregate_recall(rows))
        self.assertEqual([r["tail_keys"] for r in output], [1, 8])
        self.assertIsNone(output[0]["harm_pooled"])
        self.assertEqual(output[0]["joint_accuracy"], 0)
