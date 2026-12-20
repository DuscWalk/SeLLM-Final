"""No GPU or local model execution: mock out every neural call and provider."""

from contextlib import ExitStack, redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from gdnlab import train, worker
from gdnlab.data import TOKENS
from gdnlab.evaluate import Condition, TEST_DIGEST, evaluate, manifest
from gdnlab.model import ARCHS, LM_ARCHS, Config, parameter_count
from gdnlab.probes import WRITE, RESET, UNKNOWN, NOISE
from scripts.cloud import app_for, cli, fetch, request_for


def answer(x):
    """Dictionary oracle, not a model."""
    predictions = []
    for tokens in x:
        memory = {}
        i = 0
        while i < len(tokens) - 2:
            if tokens[i] == WRITE:
                memory[tokens[i + 1]] = tokens[i + 2]
                i += 3
            else:
                if tokens[i] == RESET:
                    memory.clear()
                elif tokens[i] not in NOISE:
                    raise ValueError("syntax")
                i += 1
        predictions.append(memory.get(tokens[-1], UNKNOWN))
    return predictions


class Pipeline(unittest.TestCase):
    def test_answer_order_and_freeze(self):
        grid = [
            Condition(8, 512, 1, False, 7),
            Condition(32, 512, 4, False, 7),
            Condition(8, 1024, 0, True, 7),
        ]
        result = evaluate(answer, split="dev", grid=grid, max_tokens=4096)
        for row in result["conditions"]:
            self.assertEqual(row["metrics"]["joint_accuracy"], 1)
        self.assertEqual(result["conditions"][0]["metrics"]["harm_count"], 0)
        self.assertEqual(manifest("test"), TEST_DIGEST)

    def test_shapes_and_hyperparams(self):
        for task, variants in [("recall", ARCHS), ("lm", LM_ARCHS)]:
            sizes = [parameter_count(Config.for_task(task, name)) for name in variants]
            self.assertLess(max(sizes) / min(sizes), 1.01)
            r = request_for(cli(["pilot", "--id", "preflight", "--task", task]))
            self.assertEqual(list(r["parameter_counts"].values()), sizes)
            app, fn, volume = app_for(r)
            self.assertIsNotNone(app)
            self.assertIsNotNone(fn)
            self.assertIsNotNone(volume)
        with self.assertRaises(ValueError):
            request_for(cli(["pilot", "--id", "tmp", "--seeds", "17"]))
        with self.assertRaises(ValueError):
            request_for(cli(["test", "--id", "tmp"]))
        with self.assertRaises(ValueError):
            request_for(cli(["train", "--id", "tmp", "--steps", "0"]))
        rates = [train.schedule(i, 1024, 0.002) for i in range(1024)]
        self.assertEqual(max(rates), 0.002)
        self.assertAlmostEqual(rates[-1], 0.0002)
        self.assertTrue(all(rate > 0 for rate in rates))

    def test_update_on_fixed_logits_only(self):
        # Optimize a tiny standalone tensor; no network or forward pass.
        for task in ("recall", "lm"):
            logits = torch.zeros(2, 3, 7, requires_grad=True)
            callback = Mock(return_value=logits)
            callback.parameters.return_value = [logits]
            opt = torch.optim.SGD([logits], lr=1.0)
            target = torch.zeros((2, 3), dtype=torch.long)
            loss, norm, acc = train.update(callback, opt, 0.02, target, target, task)
            self.assertAlmostEqual(loss, math.log(7), places=6)
            self.assertGreater(norm, 0.0)
            self.assertEqual(acc, 1.0 if task == "recall" else None)
            callback.assert_called_once_with(
                target, queries=3 if task == "recall" else None
            )

    def mock_worker(self, root, task="recall", failure=None):
        req = request_for(
            cli(["pilot", "--id", "test-run", "--task", task, "--archs", "gated_delta"])
        )
        events = []
        commit = Mock()
        fake = Mock()
        fake.parameters.return_value = []
        with ExitStack() as stack, redirect_stdout(io.StringIO()):

            def replace(mod, name, **kwargs):
                return stack.enter_context(patch.object(mod, name, **kwargs))

            replace(
                worker,
                "hardware",
                return_value={"device": "A100", "gpu_bytes": 40 * 2**30},
            )
            replace(worker, "verify_cuda", side_effect=failure)
            replace(
                train, "Network"
            ).return_value.cuda.return_value.initialize.return_value = fake
            replace(train, "verify_network")
            replace(train, "to_device", side_effect=lambda x, d: x)
            replace(train, "memory", return_value={"allocated": 20, "reserved": 40})
            replace(torch.optim, "AdamW")
            for name in ("empty_cache", "reset_peak_memory_stats", "synchronize"):
                replace(torch.cuda, name)
            replace(torch, "set_num_threads")

            def collect(model, opt, lr, x, y, task):
                events.append((x.shape, y.shape))
                return 1.0, 0.5, 0.25 if task == "recall" else None

            replace(train, "update", side_effect=collect)
            replace(train, "validate", return_value={"score": 0})
            if task == "lm":
                data = replace(worker, "Stories").return_value
                data.manifest = req["stories"]
                data.batch.return_value = (np.zeros((32, 1024), dtype=int),) * 2
            reply = worker.run(root, req, commit)
            self.assertGreaterEqual(commit.call_count, 2)
        return reply, events

    def test_pilot_artifacts_and_fetch(self):
        for task in ("recall", "lm"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                response, events = self.mock_worker(root, task)
                self.assertEqual(response["status"], "ok")
                self.assertEqual(len(events), 61)
                self.assertEqual(
                    events[0][0], (64, 512) if task == "recall" else (32, 1024)
                )
                volume = Mock()
                volume.read_file.side_effect = lambda f: [(root / f).read_bytes()]
                result = fetch(
                    volume,
                    "test-run",
                    expected=response["files"],
                    base=root / "download",
                )
                case = result["completed"][0]
                self.assertEqual(case["train_tokens"], TOKENS * 61)
                self.assertEqual(case["steady"]["steps"], 50)
                self.assertEqual(
                    case["targets"], (64 * 16 if task == "recall" else TOKENS) * 61
                )
                (root / "test-run/events.jsonl").write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    fetch(volume, "test-run", base=root / "corrupt")

    def test_fail_fast(self):
        for error, status in (
            (torch.cuda.OutOfMemoryError("simulated"), "oom"),
            (ValueError("simulated"), "error"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                response, events = self.mock_worker(tmp, failure=error)
                self.assertEqual(response["status"], status)
                self.assertEqual(events, [])
                result = json.loads(Path(tmp, "test-run/result.json").read_text())
                self.assertIn("simulated", result["reason"])

    def test_no_binary_cache_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp, "local")
            shared = Path(tmp, "shared")
            path = local / "ABCDEFG"
            path.mkdir(parents=True)
            (path / "kernel.cubin").write_bytes(b"compiled")
            (path / "simple.autotune.json").write_text('{"configs_timings":[]}')
            self.assertEqual(worker.sync_tuning(local, shared, restore=False), 1)
            self.assertFalse((shared / path.name / "kernel.cubin").exists())
            second = Path(tmp, "second")
            self.assertEqual(worker.sync_tuning(second, shared, restore=True), 1)
            self.assertEqual(worker.sync_tuning(second, shared, restore=True), 0)

    def test_gpu_choices_preserved(self):
        with self.assertRaisesRegex(ValueError, "Hopper"):
            request_for(cli(["pilot", "--id", "dry-h100", "--gpu", "H100!"]))
        for gpu in ("A100-40GB", "A100-80GB"):
            spec = request_for(
                cli(["pilot", "--task", "lm", "--id", "dry-lm", "--gpu", gpu])
            )
            self.assertEqual(spec["gpu"], gpu)
            app_for(spec)

    def test_learn_vs_train_plans(self):
        for mode, seed in [("learn", 101), ("train", 17)]:
            spec = request_for(
                cli(
                    [
                        mode,
                        "--task",
                        "recall",
                        "--id",
                        "dry-curriculum",
                        "--gpu",
                        "A100-80GB",
                        "--steps",
                        "512",
                        "--validation-every",
                        "128",
                    ]
                )
            )
            plan = train.Plan(**spec["plan"])
            self.assertEqual(plan.seeds[0], seed)
            self.assertEqual(plan.steps, 512)
            for i, n in [(0, 64), (64, 128), (160, 256), (320, 512), (511, 512)]:
                x, y = train.batch(plan, seed, i, None)
                self.assertEqual(x.shape, (32768 // n, n))
                self.assertEqual(len(y), len(x))
                self.assertTrue((y < 512).all())
            app_for(spec)

    def test_unbound_initialization_is_the_only_training_change(self):
        options = ["--task", "recall", "--gpu", "A100-80GB", "--id", "dry-abl"]
        ref = request_for(cli(["train", *options]))
        for mode, source in [("train", []), ("test", ["--source", "nobind-123"])]:
            spec = request_for(cli([mode, *options, *source, "--no-bind-init"]))
            self.assertEqual(ref["parameter_counts"], spec["parameter_counts"])
            self.assertEqual(
                spec["plan"],
                dict(
                    ref["plan"],
                    mode=mode,
                    source=source[-1] if source else "",
                    init=False,
                ),
            )
            plan = train.Plan(**spec["plan"])
            for arch in plan.archs:
                self.assertFalse(plan.config(arch).bind_init)
                self.assertTrue(train.Plan(**ref["plan"]).config(arch).bind_init)
            app_for(spec)

    def test_formal_lm_simulated(self):
        # Simulate the schedule and validation path, including a partial final batch.
        spec = request_for(
            cli(
                [
                    "train",
                    "--task",
                    "lm",
                    "--gpu",
                    "A100-80GB",
                    "--id",
                    "lm-17",
                    "--seeds",
                    "17",
                    "--seconds",
                    "2100",
                ]
            )
        )
        plan = train.Plan(**spec["plan"])
        self.assertEqual(plan.steps, 3052)
        self.assertEqual(plan.seeds, (17,))
        self.assertEqual(plan.steps * TOKENS, 100007936)
        self.assertEqual(plan.archs, ("softmax", "delta", "gated_delta"))
        dummy = Mock()
        for step in (0, 255, 256, 3051):
            train.batch(plan, 17, step, dummy)
            dummy.batch.assert_called_with(step)
        self.assertAlmostEqual(train.schedule(3051, 3052, 0.0015), 0.00015)
        app_for(spec)
