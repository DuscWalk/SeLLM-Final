"""Stage 7 offline checks. 125M shapes are metadata only; CPU networks are tiny."""

from contextlib import redirect_stdout
from dataclasses import replace
from decimal import Decimal
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from artifacts.ops import control
from gdnlab import ops, sys_br as sysb, worker
from gdnlab.model import Config, Network
from gdnlab.train import Plan
from scripts import cloud


COMMAND = "sys_125m --id br-sys-125m-dryrun --scale 125m --gpu A100-80GB --seconds 3600".split()


def tiny(arch):
    cfg = replace(
        Config.for_br("125m", arch),
        width=16,
        layers=2,
        heads=2,
        ffn=32,
        ffn_attn=32,
        vocab=41,
        backend="recurrent",
        swa_window=8 if arch == "hybrid_h1" else None,
    )
    return Network(cfg).initialize(8101).eval()


class FakeGraph:
    def __init__(self, body):
        self.body = body
        self.calls = 0
        body()  # deliberately dirty the buffers during capture

    def replay(self):
        self.calls += 1
        self.body()


class System(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_logical_cache(self):
        for b in (1, 8):
            for n in (2048, 32768):
                gdn = b * (6 * 128**2 * 4 + 9 * 768 * 2)
                expected = {
                    "softmax": 12 * 2 * b * n * 768 * 2,
                    "gated_delta": 12 * gdn,
                    "hybrid_h1": 6 * (gdn + 2 * b * 1024 * 768 * 2),
                }
                for arch in sysb.ARCHS:
                    cfg = Config.for_br("125m", arch)
                    self.assertEqual(
                        sysb.logical_cache_bytes(cfg, b, n), expected[arch]
                    )
                    self.assertEqual((cfg.layers, cfg.width, cfg.heads), (12, 768, 6))
        self.assertEqual(
            sysb.logical_cache_bytes(cfg, 1, 7, kv_dtype=torch.float32),
            6 * (6 * 128**2 * 4 + (9 + 14) * 768 * 4),
        )

    @torch.inference_mode()
    def test_recurrent_triton_inplace(self):
        # tl.sum is JIT-decorated at first import. Isolate the interpreter
        # from tests that already imported Triton in normal mode.
        if os.getenv("TRITON_INTERPRET") != "1":
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "tests",
                    "-p",
                    "test_br_stage7.py",
                    "-k",
                    self._testMethodName,
                ],
                env=dict(os.environ, TRITON_INTERPRET="1"),
                check=True,
            )
            return
        from gdnlab.decode import decode

        with torch.device("cpu"):
            rng = torch.Generator().manual_seed(310)
            q, k = (torch.randn(2, 2, 8, generator=rng) for _ in range(2))
            v = torch.randn(2, 2, 11, generator=rng)
            g, beta = (torch.rand(2, 2, generator=rng) for _ in range(2))
            args = q, k, v, -g, beta
            state = torch.randn(2, 2, 11, 8, generator=rng)
            y, ref = ops.step(*args, state)
            baseline, new = decode(*args, state)
            self.assertNotEqual(new.data_ptr(), state.data_ptr())
            cpu = state.clone()
            result = sysb.recurrent_inplace(*args, cpu)
            updated, same = decode(*args, state, inplace=True)
            self.assertIs(same, state)
            for out in (baseline, result, updated):
                torch.testing.assert_close(out, y, rtol=0, atol=1e-5)
            for actual in (new, state, cpu):
                torch.testing.assert_close(actual, ref, rtol=0, atol=1e-5)

    @torch.inference_mode()
    def test_fp32_gate_and_clean_forks(self):
        for arch in sysb.ARCHS:
            model = tiny(arch)
            for n in (7, 8, 9, 20):
                ids = sysb.input_ids(2, n, model.cfg.vocab, "cpu")
                prefix, tokens = ids[:, :n], ids[:, n:]
                for tier in ("E0", "E1", "E2"):
                    with self.subTest(arch=arch, n=n, tier=tier):
                        runner = sysb.Runner(model, tier, prefix)
                        sysb.verify_prefill(runner, runner.prefill())
                        snap = sysb.Snapshot(runner)
                        ptrs = [t.data_ptr() for t in snap.targets]
                        self.assertTrue(
                            all(t.data_ptr() not in ptrs for t in snap.source)
                        )
                        snap.restore()
                        one = runner.step(tokens[:, :1]).clone()
                        runner.check_cursor(n + 1)
                        proof = sysb.verify_decode(runner, snap, runner.step, tokens)
                        self.assertEqual(
                            tuple(proof["max_relative_l2"]), (1, 2, 64, 128)
                        )
                        self.assertEqual(proof["end_position"], n + 128)
                        if tier != "E0":
                            self.assertEqual(
                                ptrs, [t.data_ptr() for t in sysb._storage(runner)]
                            )
                        for _ in range(2):
                            snap.restore()
                            self.assertEqual(
                                ptrs, [t.data_ptr() for t in sysb._storage(runner)]
                            )
                            actual = runner.step(tokens[:, :1])
                            torch.testing.assert_close(one, actual, atol=1e-5, rtol=0)
                            snap.check()
                        snap.source[0].flatten()[0].add_(1)
                        with self.assertRaisesRegex(AssertionError, "snapshot"):
                            snap.check()

    @torch.inference_mode()
    def test_static_graph_replay(self):
        model = tiny("hybrid_h1")
        ids = sysb.input_ids(2, 9, model.cfg.vocab, "cpu")
        runner = sysb.Runner(model, "E2", ids[:, :9])
        capture = Mock(side_effect=FakeGraph)
        prefill, stats = sysb.try_graph(runner, capture=capture)
        self.assertIn("first_replay_ms", stats)
        sysb.verify_prefill(runner, prefill.prefill())
        snap = sysb.Snapshot(runner)
        graph, stats = sysb.try_graph(runner, snapshot=snap, capture=capture)
        self.assertIn("graph_capture_ms", stats)
        self.assertEqual(capture.call_count, 2)
        ptrs = [t.data_ptr() for t in sysb._storage(runner)]
        proof = sysb.verify_decode(runner, snap, graph.step, ids[:, 9:], graph=True)
        self.assertTrue(proof["input_change_proved"])
        self.assertEqual(graph.graph.calls, 1 + 2 + 128)
        runner.check_cursor(137)
        snap.restore()
        runner.check_cursor(9)
        with (
            patch.object(torch, "arange", side_effect=AssertionError),
            patch.object(torch, "cat", side_effect=AssertionError),
        ):
            graph.step(ids[:, 9:10])
        runner.check_cursor(10)
        self.assertEqual(ptrs, [t.data_ptr() for t in sysb._storage(runner)])
        snap.check()

    @torch.inference_mode()
    def test_prefill_capture_na_does_not_hide_decode(self):
        def capture(fn):
            if fn.__name__ == "prefill":
                raise torch.cuda.OutOfMemoryError("capture pool")
            return FakeGraph(fn)

        model = tiny("softmax")
        ids = sysb.input_ids(1, 7, model.cfg.vocab, "cpu")
        cells = sysb.profile(model, ids, Mock(), measure=False, capture=capture)
        self.assertEqual(len(cells), 12)
        for cell in cells:
            if (cell["tier"], cell["op"]) == ("E3", "prefill"):
                self.assertEqual(cell["status"], "na")
                self.assertIn("capture pool", cell["reason"])
            else:
                self.assertEqual(cell["status"], "ok", cell)
                self.assertTrue(cell["correctness"])

    @torch.inference_mode()
    def test_stale_graph_input_fails_gate(self):
        class FrozenInput(FakeGraph):
            def replay(self):
                if self.body.__name__ == "decode_step":
                    self.body.__self__.token_buf.zero_()
                super().replay()

        model = tiny("gated_delta")
        ids = sysb.input_ids(1, 9, model.cfg.vocab, "cpu")
        cells = sysb.profile(model, ids, Mock(), measure=False, capture=FrozenInput)
        for cell in cells[-2:]:
            self.assertEqual(cell["status"], "failed")
            self.assertIn("ignored changed token", cell["reason"])
            self.assertFalse(cell["correctness"])
            self.assertIsNone(cell["speedup_vs_prev_tier"])

    @torch.inference_mode()
    def test_full_cell_accounting_with_fake_cuda_timers(self):
        model = tiny("softmax")
        ids = sysb.input_ids(1, 7, model.cfg.vocab, "cpu")
        reps = {op: (1, 1, 1) for op in sysb.REPS}
        with (
            patch.object(torch, "cuda") as cuda,
            patch.object(sysb, "_operator_sample", return_value={}),
        ):
            cuda.Event.return_value.elapsed_time.return_value = 1.0
            cuda.max_memory_allocated.return_value = 100
            cuda.max_memory_reserved.return_value = 200
            cuda.memory_stats.return_value = {
                "allocation.all.allocated": 2,
                "allocated_bytes.all.allocated": 32,
            }
            cells = sysb.profile(model, ids, Mock(), reps, capture=FakeGraph)
        json.dumps(cells, allow_nan=False)
        self.assertEqual(len(cells), 12)
        for cell in cells:
            self.assertEqual(cell["status"], "ok", cell)
            self.assertEqual(cell["peak_allocated"], 100)
            self.assertEqual(cell["peak_reserved"], 200)
            if cell["tier"] != "E0":
                self.assertGreater(cell["speedup_vs_prev_tier"], 0)
            if cell["op"] != "prefill":
                self.assertEqual(cell["snapshot_location"], "cpu")
                self.assertEqual(cell["start_position"], 7)
                self.assertEqual(cell["end_position"], 7 + sysb.STEPS[cell["op"]])

    @torch.inference_mode()
    def test_fake_timer_restore_every_sample(self):
        runner = sysb.Runner(
            tiny("hybrid_h1"), "E2", torch.zeros(1, 9, dtype=torch.long)
        )
        runner.prefill()
        snapshot = sysb.Snapshot(runner)
        restores = Mock(wraps=snapshot.restore)
        snapshot.restore = restores
        token = torch.ones(1, 1, dtype=torch.long)
        seen = []

        def operation():
            seen.append(runner.pos_buf.item())
            return runner.step(token)

        cell = dict(op="decode_1", warmup_reps=2, wall_reps=3, event_reps=4)
        with patch.object(torch, "cuda") as cuda:
            cuda.Event.return_value.elapsed_time.return_value = 1.25
            cuda.max_memory_allocated.return_value = 10
            cuda.max_memory_reserved.return_value = 20
            sysb._measure(cell, runner, operation, snapshot, Mock())
        self.assertEqual(restores.call_count, 9)
        self.assertEqual(seen, [9] * 9)
        self.assertEqual(cell["event_median_ms"], 1.25)
        self.assertEqual(len(cell["raw_wall_ms"]), 3)
        self.assertEqual(len(cell["raw_event_ms"]), 4)

    def test_rates_and_adjacency(self):
        for op, tokens in (("decode_128", 128), ("decode_1", 1), ("prefill", 2048)):
            rate = sysb._rates(op, 8, 2048, [10, 30], [5, 10])
            self.assertEqual(rate["tokens_s"], 8 * tokens * 50)
            self.assertEqual(rate["ms_per_token_per_seq"], 20 / tokens)
        cells = list(sysb._cells(Config.for_br("125m", "softmax"), 8, 2048, sysb.REPS))
        for cell in cells:
            cell.update(
                status="ok",
                correctness=True,
                wall_median_ms=4 / 2 ** sysb.TIERS.index(cell["tier"]),
            )
        cells[4].update(status="failed", correctness=False)
        sysb._speedups(cells)
        self.assertEqual(
            [c["speedup_vs_prev_tier"] for c in cells],
            [None] * 3 + [2, None, 2] * 2 + [2] * 3,
        )


class Offline(unittest.TestCase):
    def test_dry_run(self):
        args = ["br", "--dry-run", "--row", "sys_125m", *COMMAND]
        with (
            TemporaryDirectory() as tmp,
            patch.object(control, "ROOT", Path(tmp)),
            patch.object(control, "account", side_effect=AssertionError),
            redirect_stdout(StringIO()) as out,
        ):
            (Path(tmp) / "B.jsonl").touch()
            self.assertEqual(control.work("B", args), 0)
            with self.assertRaisesRegex(ValueError, "cross-account"):
                control.work("A", args)
        text = out.getvalue()
        req = json.loads(text.splitlines()[0].removeprefix("GDN_PLAN "))
        plan = Plan(**req["plan"])
        self.assertEqual(plan.mode, "sys_125m")
        self.assertEqual(tuple(plan.archs), sysb.ARCHS)
        self.assertEqual(plan.seeds, [8101])
        self.assertEqual(req["input_seed"], 8102)
        self.assertNotIn("corpus", req)
        self.assertEqual(
            len(req["shapes"]) * len(plan.archs) * 4 * len(req["reps"]), 360
        )
        self.assertEqual(req["reps"]["decode_128"], [2, 10, 10])
        self.assertLessEqual(
            Decimal(re.search(r"reserve \$([\d.]+)", text)[1]), Decimal("3.40")
        )
        self.assertEqual(control._br_units("B", "sys_125m", req["plan"]), 1)
        with self.assertRaises(ValueError):
            control._br_units("B", "sys_125m", {**req["plan"], "archs": ["delta"]})

    def test_split_and_worker_persistence(self):
        req = cloud.request_for(
            cloud.cli(
                [*COMMAND, "--shapes", "1x2048", "8x16384", "--reps", "decode_1:0,2,3"]
            )
        )
        self.assertEqual(req["reps"]["decode_1"], (0, 2, 3))
        self.assertEqual(req["shapes"], [(1, 2048), (8, 16384)])
        for bad in (
            "--shapes 1x1024",
            "--shapes 1x2048 1x2048",
            "--reps prefill:1,0,1",
            "--archs delta",
        ):
            with self.assertRaises(ValueError):
                cloud.request_for(cloud.cli([*COMMAND, *bad.split()]))
        committed = []
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                worker,
                "hardware",
                return_value=dict(device="A100", gpu_bytes=80 * 2**30),
            ),
            patch.object(worker, "sync_tuning", return_value=0),
            patch.object(worker, "fit", side_effect=AssertionError),
            patch.object(worker, "ShardedCorpus", side_effect=AssertionError),
            patch.object(torch, "set_num_threads"),
            patch.object(sysb, "_architecture", return_value=([dict(status="ok")], {})),
            patch.object(torch, "backends"),
            patch("builtins.print"),
        ):
            path = Path(tmp) / req["id"]

            def commit():
                if (path / "files.json").exists():
                    committed.append(
                        json.loads((path / "result.json").read_text())["completed"]
                    )

            self.assertEqual(worker.run(tmp, req, commit)["status"], "ok")
        self.assertEqual([len(subset) for subset in committed], [1, 2, 2])
        self.assertEqual(committed[0][0]["arch_order"], list(sysb.ARCHS))
        self.assertEqual(
            committed[1][1]["arch_order"], ["hybrid_h1", "softmax", "gated_delta"]
        )
