"""Stage 3: only meta plans, tiny CPU tensors, synthetic journals and stubs."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from artifacts.ops import control
from gdnlab import ledger, train, verify, worker
from gdnlab.model import Cache, Config, Network
from gdnlab.recall_v2 import Microbatch, Row
from scripts import cloud


PROBES = {
    "p1_a": ("50m", 304, 9001, "gated_delta gated_add"),
    "p1_b": ("50m", 368, 9001, "delta softmax hybrid_h1"),
    "p2_ablation": ("50m", 304, 9002, "gated_delta"),
    "p2_recall": ("recall_v2", 241, 9002, "add gated_add delta gated_delta softmax"),
    "p3_b": ("125m", 304, 9003, "softmax gated_delta hybrid_h1"),
}
VARIANTS = ["no_conv", "no_gate", "l1_norm"]


def command(row):
    scale, seconds, _, archs = PROBES[row]
    args = [
        "pilot",
        "--id",
        "br-test-" + row.replace("_", "-"),
        "--scale",
        scale,
        "--seconds",
        str(seconds),
    ]
    if row == "p2_ablation":
        return [*args, "--ablations", *VARIANTS]
    return [*args, "--archs", *archs.split()]


class ProbePlans(unittest.TestCase):
    def test_five_requests(self):
        for row, (scale, seconds, seed, archs) in PROBES.items():
            with self.subTest(row=row):
                args = command(row)
                req = cloud.request_for(cloud.cli(args))
                self.assertEqual((req["gpu"], req["seconds"]), ("A100-80GB", seconds))
                plan = req["plan"]
                self.assertEqual(
                    (plan["mode"], plan["scale"], plan["steps"]), ("pilot", scale, 61)
                )
                self.assertEqual(plan["seeds"], (seed,))
                self.assertEqual(plan["archs"], tuple(archs.split()))
                self.assertEqual(
                    plan["ablation"], "no_conv" if row == "p2_ablation" else "none"
                )
                self.assertEqual(
                    req.get("ablations"), VARIANTS if row == "p2_ablation" else None
                )
                self.assertEqual(
                    control._br_units(control.BR_ROWS[row][0], row, plan), 1
                )
                # Only parse the opt-in path. Never call execute or construct an app.
                self.assertTrue(
                    cloud.cli([*args, "--execute", "--hourly", "3"]).execute
                )

    def test_bad_flags(self):
        for args in (
            "pilot --scale 50m --ablations no_gate no_gate",
            "pilot --scale 50m --ablation none --ablations no_gate",
            "pilot --scale 50m --archs delta --ablations no_gate",
            "train --scale 50m --ablations no_gate",
            "pilot --scale 125m --ablations no_gate",
            "pilot --scale recall_v2 --ablations no_gate",
            "pilot --ablations no_gate",
            "pilot --scale 50m --execute",
        ):
            with (
                self.subTest(args=args),
                self.assertRaises(SystemExit),
                patch("sys.stderr"),
            ):
                cloud.cli([*args.split(), "--id", "bad-args"])

    def test_worker_one_verification_three_fits(self):
        req = cloud.request_for(cloud.cli(command("p2_ablation")))
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                worker,
                "hardware",
                return_value=dict(device="A100", gpu_bytes=80 * 2**30),
            ),
            patch.object(worker, "ShardedCorpus"),
            patch.object(worker, "sync_tuning", return_value=0),
            patch.object(torch, "set_num_threads"),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(worker, "verify_cuda") as verify,
            patch.object(worker, "fit", return_value={}) as fit,
            patch("builtins.print"),
        ):
            self.assertEqual(worker.run(tmp, req, Mock())["status"], "ok")
            verify.assert_called_once()
            self.assertEqual([c.args[0].ablation for c in fit.call_args_list], VARIANTS)
            self.assertEqual(len({id(c.args[4]) for c in fit.call_args_list}), 1)


class ProbeVerification(unittest.TestCase):
    def test_cuda_callback_after_each_rule(self):
        events = []

        def report(kind, *, delta, **fields):
            events.append((kind, delta))

        x = torch.ones(1, 1)
        stub = SimpleNamespace(decode=Mock(return_value=(x, x)))
        with (
            patch.dict("sys.modules", {"gdnlab.decode": stub}),
            patch.object(verify, "tensors", return_value=(x,) * 6),
            patch.object(verify, "step", return_value=(x, x)),
            patch.object(verify, "compare", return_value={}),
        ):
            verify.verify_cuda(
                report, head_dim=128, on_rule_done=lambda: events.append("done")
            )
        self.assertEqual(
            events,
            [
                ("decode_check", False),
                ("fla_check", False),
                "done",
                ("decode_check", True),
                ("fla_check", True),
                "done",
            ],
        )

    def check_cache(self, *, prefix=20, tail=22, reference=1000, br=True):
        # One nonzero logit per segment makes the norm ratios exact at the gates.
        whole = torch.zeros(2, 68, 1)
        whole[0, 0] = 1000
        whole[0, -1] = reference
        pre = whole[:, :-3].clone()
        pre[0, 0] += prefix
        decoded = torch.zeros_like(whole[:, -3:])
        decoded[0, -1] = 1000 + tail
        model = Mock(
            cfg=SimpleNamespace(arch="delta", vocab=1, layer_init_stream=br),
            blocks=[],
            side_effect=[whole, pre, *decoded.split(1, dim=1)],
        )
        report = Mock()
        with (
            patch.object(torch, "Generator"),
            patch.object(torch, "randint", return_value=torch.zeros(2, 68)),
            patch.object(torch, "autocast", return_value=nullcontext()),
        ):
            verify.verify_network(model, report)
        self.assertEqual(report.call_args.args, ("cache_check",))
        return report.call_args.kwargs

    def test_br_cache_thresholds(self):
        fields = self.check_cache()
        self.assertEqual(fields["prefix"], 0.02)
        self.assertEqual(fields["decode"], 0.022)
        self.assertEqual(fields["tail_max_abs"], 22)
        for tail in (50, 51):
            with (
                self.subTest(tail=tail),
                self.assertRaisesRegex(AssertionError, "B-R cached decode mismatch"),
            ):
                self.check_cache(tail=tail)
        with self.assertRaisesRegex(AssertionError, "B-R mismatch"):
            self.check_cache(prefix=21)

    def test_br_cache_nonfinite(self):
        for key in ("tail", "reference"):
            with self.subTest(key=key), self.assertRaises(ArithmeticError):
                self.check_cache(**{key: float("nan")})

    def test_legacy_cache_thresholds_and_fields(self):
        fields = self.check_cache(prefix=24, tail=79, br=False)
        self.assertNotIn("tail_max_abs", fields)
        with self.assertRaisesRegex(AssertionError, "cached prediction mismatch"):
            self.check_cache(tail=80, br=False)


class PilotInstrumentation(unittest.TestCase):
    def test_last_only(self):
        cfg = replace(
            Config.for_br("50m", "softmax"),
            layers=1,
            width=16,
            heads=2,
            vocab=32,
            ffn=32,
        )
        tiny = Network(cfg).initialize(42).eval()
        tokens = torch.arange(16).reshape(2, 8)
        with torch.inference_mode():
            # FP32 GEMMs can round differently for different numbers of rows.
            torch.testing.assert_close(
                tiny(tokens, last_only=True), tiny(tokens)[:, -1:]
            )
            # Check bitwise parity in the pilot projection precision.
            tiny.bfloat16()
            full = tiny(tokens)
            with patch(
                "torch.nn.functional.linear", wraps=torch.nn.functional.linear
            ) as linear:
                last = tiny(tokens, last_only=True)
                self.assertEqual(linear.call_args.args[0].shape, (2, 1, 16))
            torch.testing.assert_close(last, full[:, -1:], rtol=0, atol=0)
            with self.assertRaisesRegex(
                ValueError, "cannot combine queries and last_only"
            ):
                tiny(tokens, queries=1, last_only=True)

    def test_fit_pilot_accounting(self):
        for row in ("p2_ablation", "p2_recall", "p3_b"):
            plan = train.Plan(**cloud.request_for(cloud.cli(command(row)))["plan"])
            stub = torch.nn.Linear(1, 1)
            guard, report = Mock(), Mock()
            x = np.arange(8).reshape(2, 4)
            data = (x, x)
            if row == "p2_recall":
                data = [Microbatch(x, x, [Row(0, 2, "reset", (0, 1, 2, 3))])]

            def change(*args):
                with torch.no_grad():
                    stub.bias.add_(1)
                return 1.25, 0.75, None

            with (
                self.subTest(row=row),
                TemporaryDirectory() as tmp,
                patch.object(train, "Network") as constructor,
                patch.multiple(
                    train,
                    param_groups=Mock(),
                    verify_network=Mock(),
                    memory=Mock(return_value={"allocated": 10, "reserved": 20}),
                    TOKENS=8,
                    batch=Mock(return_value=data),
                    to_device=Mock(),
                    update=Mock(side_effect=change),
                    update_recall_v2=Mock(side_effect=change),
                ),
                patch.object(torch.optim, "AdamW") as adam,
                patch.multiple(
                    torch.cuda,
                    synchronize=Mock(),
                    empty_cache=Mock(),
                    reset_peak_memory_stats=Mock(),
                ),
                patch.object(train, "save_weights") as weights,
                patch.object(train, "save_checkpoint") as checkpoint,
                patch.object(
                    train, "validate", return_value=dict(tokens=32, seconds=1)
                ) as dev,
                patch.object(
                    train,
                    "validate_recall_v2",
                    return_value=dict(lengths={}, seconds=2),
                ) as recall_dev,
                patch.object(
                    train, "probe_recall_v2_shapes", return_value=dict(shape_rates={})
                ) as shapes,
                patch.object(
                    train,
                    "probe_125m_system",
                    return_value=[dict(peak_allocated=40, peak_reserved=50)],
                ) as system,
            ):
                constructor.return_value.cuda.return_value.initialize.return_value = (
                    stub
                )
                result = train.fit(
                    plan, plan.archs[0], plan.seeds[0], Path(tmp), None, report, guard
                )
                self.assertTrue(result["all_finite"] and result["updated"])
                self.assertEqual(
                    (
                        result["steady"]["steps"],
                        result["first_loss"],
                        result["changed_tensors"],
                    ),
                    (50, 1.25, 1),
                )
                self.assertEqual(
                    len(
                        (Path(tmp) / (result["model"] + ".jsonl"))
                        .read_text()
                        .splitlines()
                    ),
                    61,
                )
                if row == "p3_b":
                    adam.return_value.zero_grad.assert_called_once_with(
                        set_to_none=True
                    )
                    system.assert_called_once()
                    self.assertEqual(
                        (result["steady_reserved"], result["reserved"]), (20, 50)
                    )
                    for fn in (dev, recall_dev, weights, checkpoint):
                        fn.assert_not_called()
                    continue
                weights.assert_called_once()
                checkpoint.assert_called_once()
                self.assertFalse(weights.call_args.args[1].parent.exists())
                self.assertFalse(checkpoint.call_args.args[0].parent.exists())
                self.assertGreaterEqual(result["save_weights_seconds"], 0)
                self.assertGreaterEqual(result["save_checkpoint_seconds"], 0)
                if row == "p2_recall":
                    self.assertEqual(result["reset_cell_totals"], [61] * 4)
                    self.assertEqual(result["dev_seconds"], 2)
                    recall_dev.assert_called_once_with(
                        stub, max_length=2048, guard=guard
                    )
                    shapes.assert_called_once()
                else:
                    self.assertEqual(result["model"], "gated_delta-no_conv-9002")
                    self.assertEqual(
                        (result["dev_seconds"], result["dev_tokens"]), (1, 32)
                    )
                    dev.assert_called_once_with(stub, None, limit=32, guard=guard)

    def test_parameter_proof(self):
        tiny = torch.nn.Linear(16, 16)
        before = train._parameter_snapshot(tiny)
        self.assertEqual(
            train._parameter_updates(tiny, before),
            dict(
                updated=False, changed_tensors=0, total_tensors=2, max_param_delta=0.0
            ),
        )
        with torch.no_grad():
            tiny.bias[0].add_(1)
        after = train._parameter_updates(tiny, before)
        self.assertAlmostEqual(after.pop("max_param_delta"), 1.0, places=6)
        self.assertEqual(
            after,
            dict(updated=True, changed_tensors=1, total_tensors=2),
        )

    def test_cache_independence(self):
        x = torch.ones(2)
        snap = [Cache(history=x, memory=x, kv=(x, x), position=7), Cache()]
        first, second = train._clone_caches(snap)
        self.assertEqual(first.position, 7)
        self.assertEqual(second, Cache())
        self.assertIsNot(second, snap[1])
        first.position += 1
        for tensor in (first.history, first.memory, *first.kv):
            tensor.zero_()
        self.assertEqual(snap[0].position, 7)
        self.assertTrue(torch.equal(x, torch.ones(2)))

    def test_endpoint_oom_and_snapshot_reuse(self):
        positions = []
        calls = 0

        class Stub:
            cfg = SimpleNamespace(layers=1, vocab=32)
            eval = Mock()

            def __call__(self, tokens, *, cache, last_only):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise torch.cuda.OutOfMemoryError()
                self_outer.assertTrue(last_only and torch.is_inference_mode_enabled())
                positions.append(cache[0].position)
                cache[0].position += tokens.shape[1]
                cache[0].memory = torch.ones(2)

        self_outer = self
        report = Mock()
        with (
            patch.object(torch, "Generator") as generator,
            patch.object(
                torch,
                "randint",
                side_effect=lambda vocab, shape, **kw: torch.empty(
                    shape, device="meta"
                ),
            ),
            patch.object(torch, "autocast", return_value=nullcontext()),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "synchronize") as sync,
            patch.object(torch.cuda, "max_memory_allocated", return_value=10),
            patch.object(torch.cuda, "max_memory_reserved", return_value=20),
            patch.object(torch.cuda, "empty_cache") as empty,
        ):
            cells = train.probe_125m_system(Stub(), Mock(), report, "tiny")
        report.assert_called_once_with("system_pilot", model="tiny", cells=cells)
        generator.return_value.manual_seed.assert_called_with(8102)
        empty.assert_called()
        self.assertEqual([c["status"] for c in cells], ["oom", "ok", "ok", "ok"])
        self.assertEqual(sync.call_count, 1 + 3 * 2 * (4 + 6 + 3))
        expected = []
        for c in cells[1:]:
            length = c["length"]
            expected.extend(
                [0] * 4 + [length] * 6 + list(range(length, length + 128)) * 3
            )
            self.assertEqual(c["prefill"]["logical_cache_bytes"], 8)
            for op in ("prefill", "decode_1", "decode_128"):
                self.assertTrue({"first_ms", "median_ms", "max_ms"} <= c[op].keys())
        self.assertEqual(positions, expected)

    def test_shape_rates_survive_json_and_ledger(self):
        plan = train.Plan(**cloud.request_for(cloud.cli(command("p2_recall")))["plan"])
        guard = Mock()
        with (
            patch.object(train, "recall_v2_batch") as batch,
            patch.object(train, "update_recall_v2") as update,
            patch.object(train, "perf_counter", side_effect=[i / 8 for i in range(50)]),
            patch.object(torch.cuda, "synchronize"),
        ):
            result = train.probe_recall_v2_shapes(None, None, plan, 9002, guard)
        self.assertEqual((guard.call_count, update.call_count), (25, 25))
        self.assertEqual(
            [c.args[1] for c in batch.call_args_list],
            [s for s in (1, 65, 161, 321, 769) for _ in range(5)],
        )
        for key, value in (
            ("shape_rates", 262144),
            ("shape_warmup_seconds", 0.125),
            ("shape_mean_ms", 125),
        ):
            self.assertEqual(
                result[key], dict.fromkeys(("64", "128", "256", "512", "1024"), value)
            )
        probe = ledger.evaluate_probe(
            [0.1] * 61,
            2**30,
            hourly=2.85,
            fixed=0.04,
            overhead=40,
            cap=0.25,
            scale="recall_v2",
            shape_rates=json.loads(json.dumps(result))["shape_rates"],
        )
        self.assertEqual(probe.v, 262144)


class Reservations(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "A.jsonl"
        self.path.touch()
        self.data = dict(
            active_containers=0, running=0, billed=0, credited=0, gross=2.3507
        )

    def write(self, *entries):
        self.path.write_text("".join(json.dumps(e) + "\n" for e in entries))

    def budget(self, row="p1_a", seconds=304, **kw):
        return control.br_budget(
            "A",
            row,
            self.data,
            seconds,
            Decimal("2.8486"),
            journal_path=self.path,
            **kw,
        )

    def test_protocol_totals(self):
        self.assertEqual(control.BR_ROWS["train_gdn"][1], Decimal("7.81"))
        self.assertEqual(control.BR_ROWS["train_recall"][1], Decimal("4.79"))
        for w, total in (("A", "21.25"), ("B", "19.25")):
            amount = sum(
                cap for account, cap, unit in control.BR_ROWS.values() if account == w
            )
            budget = control.PREP_CAP[w] + control.STORAGE_CAP[w] + amount
            self.assertEqual(budget, Decimal(total))
            self.assertEqual(budget + ledger.HISTORY[w], ledger.PLAN_CAP[w])

    def test_settled_p1_retries(self):
        for w, row, prep, prior, seconds, cost, left in (
            ("A", "p1_a", "0.09561", "1.16593", 200, "0.32", "0.35407"),
            ("B", "p1_b", "0.09148", "0.37000", 216, "0.33", "0.33000"),
        ):
            with self.subTest(row=row):
                self.path = self.root / f"{w}.jsonl"
                self.write(
                    dict(event="settle", id="prep", mode="prep", reserve=prep),
                    dict(event="settle", id="p1", mode="br", row=row, reserve=prior),
                )
                used, reserve, remaining, gate = control.br_budget(
                    w,
                    row,
                    self.data,
                    seconds,
                    Decimal("2.8486"),
                    journal_path=self.path,
                )
                self.assertEqual(
                    used, ledger.HISTORY[w] + Decimal(prep) + Decimal(prior)
                )
                self.assertEqual((reserve, remaining), (Decimal(cost), Decimal(left)))
                self.assertGreaterEqual(gate.platform_seconds, seconds)

    def test_history_and_settled_charges(self):
        self.write(
            dict(event="settle", id="legacy", reserve=3.87),
            dict(event="hold", id="prep", mode="prep", reserve=0.35),
            dict(
                event="settle",
                id="prep",
                mode="prep",
                reserve=0.09561,
                cumulative="3.96641",
            ),
        )
        used, reserve, remaining, gate = self.budget()
        self.assertEqual(
            (used, reserve, remaining, gate.platform_seconds),
            (Decimal("2.59561"), Decimal("0.40"), Decimal("1.52"), 304),
        )
        with self.path.open("a") as journal:
            print(
                json.dumps(
                    dict(
                        event="settle",
                        id="partial",
                        mode="br",
                        row="p1_a",
                        reserve=1.14,
                    )
                ),
                file=journal,
            )
        with (
            patch.object(control, "ROOT", self.root),
            self.assertRaisesRegex(ValueError, "row cap"),
        ):
            control.prep_budget("A", self.data, 120, Decimal("0.2"))
        self.assertEqual(self.budget(seconds=120)[2], Decimal("0.38"))
        with self.assertRaisesRegex(ValueError, "row cap"):
            self.budget()
        self.assertEqual(
            control.br_budget(
                "B",
                "p3_b",
                dict(self.data, gross=6),
                304,
                2.8486,
                journal_path=self.path,
            )[0],
            Decimal(6),
        )

    def test_rejections(self):
        for row in ("unknown", "p1_b"):
            with self.assertRaises(ValueError):
                self.budget(row)
        with self.assertRaises(ValueError):
            self.budget(units=0)
        for key in ("billed", "running", "active_containers"):
            with patch.dict(self.data, {key: 1}), self.assertRaises(RuntimeError):
                self.budget()
        with self.assertRaisesRegex(ValueError, "row cap"):
            self.budget(seconds=305)
        with self.assertRaisesRegex(ValueError, "row cap"):
            self.budget("train_gdn", 4000)
        self.budget("train_gdn", 4000, units=2)
        with (
            patch.dict(self.data, gross=23.36),
            self.assertRaisesRegex(ValueError, "plan cap"),
        ):
            self.budget()
        with (
            patch.object(
                ledger,
                "check_reservation",
                return_value=SimpleNamespace(platform_seconds=303),
            ),
            self.assertRaisesRegex(RuntimeError, "timeout"),
        ):
            self.budget()
        self.write(
            dict(event="hold", id="other", reserve=0.01),
            dict(event="settle", id="done", mode="prep", reserve=0.01),
        )
        with self.assertRaisesRegex(RuntimeError, "unreconciled reservation"):
            self.budget()
        with (
            patch.object(control, "ROOT", self.root),
            self.assertRaisesRegex(RuntimeError, "unreconciled reservation"),
        ):
            control.prep_budget("A", self.data, 120, Decimal("0.2"))

    def test_stubbed_hold_and_settle(self):
        args = command("p1_a")
        req = cloud.request_for(cloud.cli(args))
        dry = SimpleNamespace(
            stdout="GDN_PLAN " + json.dumps(req) + "\nDRY RUN: no cloud requests\n"
        )
        run = SimpleNamespace(
            stdout="discard me\nGDN_DONE br-test-p1-a status=ok", returncode=0
        )
        with (
            patch.object(control, "ROOT", self.root),
            patch.object(control, "stamp", return_value="2026-12-21"),
            patch.object(
                control, "account", return_value=("stub", {"A100-80GB": 2.8486}, 0)
            ),
            patch.object(control, "check", return_value=self.data),
            patch.object(cloud, "request_for", return_value=req),
            patch.object(control.sp, "run", side_effect=[dry, run]) as launch,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(control.work("A", ["br", "--row", "p1_a", *args]), 0)
        self.assertNotIn("--execute", launch.call_args_list[0].args[0])
        self.assertEqual(
            launch.call_args_list[1].args[0][-3:], ["--execute", "--hourly", "2.8486"]
        )
        hold, settle = map(json.loads, self.path.read_text().splitlines())
        self.assertEqual((hold["event"], settle["event"]), ("hold", "settle"))
        self.assertEqual(hold["id"], settle["id"])
        self.assertEqual((settle["row"], settle["mode"]), ("p1_a", "br"))
        self.assertNotIn("discard me", (self.root / "br-test-p1-a-br.log").read_text())

    def test_offline_dispatch_and_mismatches(self):
        with (
            patch.object(control, "ROOT", self.root),
            patch.object(control, "account", side_effect=AssertionError),
            patch.object(control, "check", side_effect=AssertionError),
            patch.object(control, "record", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            base = ["br", "--dry-run", "--row", "p1_a"]
            self.assertEqual(control.work("A", [*base, *command("p1_a")]), 0)
            for bad in (
                command("p1_b"),
                command("p2_ablation"),
                command("p2_recall"),
                ["pilot", "--id", "legacy"],
                [*command("p1_a"), "--hourly=3"],
                [*command("p1_a"), "--execute"],
                ["train", *command("p1_a")[1:]],
            ):
                with self.assertRaises(ValueError):
                    control.work("A", [*base, *bad])
        self.assertEqual(self.path.read_bytes(), b"")
