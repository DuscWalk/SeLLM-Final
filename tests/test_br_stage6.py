"""Offline Stage 5C / 6 contracts. Full synthetic streams, tiny CPU models only."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from artifacts.ops import control
from gdnlab import (
    eval_br,
    eval_recall_v2 as ev,
    recall_v2 as data,
    retrieval_br as ret,
    train,
    worker,
)
from gdnlab.corpus import canonical
from gdnlab.model import ARCHS, Config, Network
from gdnlab.stats_br import paired_pressure_auc_bootstrap
from scripts import build_br_retrieval, cloud


RECIPE = Path("configs/br_retrieval_4k8k.json")
SEEDS = (4101, 4202, 4303)


def tiny(arch="softmax", seed=4101, **sizes):
    cfg = Config.for_br("recall_v2b", arch, backend="recurrent")
    dims = dict(width=16, heads=2, layers=1, ffn=32)
    dims.update(sizes)
    return Network(replace(cfg, **dims)).initialize(seed).eval()


class ExpandedRetrieval(unittest.TestCase):
    def test_frozen_recipes_and_controls(self):
        short = Path("configs/br_retrieval_1k2k.json").read_bytes()
        self.assertEqual(
            json.loads(short)["suite_sha256"],
            "02d671b6ef0a814c2fccaf65d87852978dcfaa0457287a3c8225d960c64a7de6",
        )
        self.assertEqual(
            sha256(short).hexdigest(),
            "cb9efca57698f9644f2c7156105914f15336adb9ec7655164e23ef2c42e53bfb",
        )
        recipe = json.loads(RECIPE.read_bytes())
        self.assertEqual(recipe["lengths"], [4096, 8192])
        self.assertEqual((recipe["value_seed"], recipe["candidate_seed"]), (7402, 7403))
        if build_br_retrieval.TOKENIZER.exists():
            self.assertEqual(
                canonical(build_br_retrieval.build_recipe(lengths=[4096, 8192])),
                RECIPE.read_bytes(),
            )
        suite = ret.materialize(recipe)
        self.assertEqual(
            recipe["suite_sha256"],
            "0ac13e57f33d60cf437c82e604490904dba2d777442b91c9b5ec1d766018e8e5",
        )
        for items in suite.values():
            self.assertEqual(
                Counter((len(i["prompt"]), i["depth"]) for i in items),
                {
                    (length, depth): 32
                    for length in (4096, 8192)
                    for depth in ret.DEPTHS
                },
            )
            for item in items:
                self.assertEqual(len(item["candidates"]), 16)
                self.assertEqual({len(c) for c in item["candidates"]}, {7})
        digits = set(recipe["digit_tokens"].values())
        for i, (main, empty, full, perm) in enumerate(
            zip(*(suite[k] for k in ret.CONDITIONS), strict=True)
        ):
            start = main["bg_prefix_len"]
            end = start + main["needle_length"]
            self.assertEqual(main["prompt"][:start], empty["prompt"][:start])
            self.assertEqual(main["prompt"][end:], empty["prompt"][end:])
            self.assertTrue(digits.isdisjoint(empty["prompt"]))
            self.assertEqual(main["candidates"], empty["candidates"])
            self.assertEqual(full["candidates"], perm["candidates"])
            planted = suite["main"][i // 16 * 16 + (i + 1) % 16]["orig_value"]
            self.assertEqual(perm["perm_value"], planted)
            for item, value in (
                (main, main["orig_value"]),
                (full, main["orig_value"]),
                (perm, planted),
            ):
                self.assertEqual(
                    [t for t in item["prompt"] if t in digits][-8:-2]
                    if item["key"]
                    else [t for t in item["prompt"] if t in digits],
                    [recipe["digit_tokens"][d] for d in str(value)],
                )
        for invalid in ([1024, 8192], [4096], [8192, 4096]):
            with self.assertRaises(ValueError):
                ret.materialize(dict(recipe, lengths=invalid))
        for limit in (8, 4):
            items = [
                {"prompt": range(n)} for n in (1024, 2048, 4096, 8192) for _ in range(8)
            ]
            for batch in ret._batches(items, limit):
                length = len(batch[0]["prompt"])
                self.assertEqual(len(batch), limit // max(1, length // 2048))

    def test_controller_and_retrieval_only(self):
        for account, seconds in (("A", 420), ("B", 600)):
            letter = account.lower()
            src = json.loads(Path(f"configs/br_eval_{letter}.json").read_bytes())
            eligible = [t for t in src if t["seed"] == 1101]
            args = (
                f"eval_br --id br-eval-ret4k8k-{letter}-dryrun --scale 50m --gpu A100-80GB --seconds {seconds} "
                f"--targets-file configs/br_eval_ret4k8k_{letter}.json --retrieval-file {RECIPE} --retrieval-only"
            ).split()
            with (
                TemporaryDirectory() as tmp,
                redirect_stdout(StringIO()) as log,
                patch.object(control, "account", side_effect=AssertionError),
            ):
                root = Path(tmp)
                (root / f"{account}.jsonl").write_text("")
                with patch.object(control, "ROOT", root):
                    self.assertEqual(
                        control.br(
                            account, ["--dry-run", "--row", f"eval_{letter}", *args]
                        ),
                        0,
                    )
                req = json.loads(
                    log.getvalue().splitlines()[0].removeprefix("GDN_PLAN ")
                )
                self.assertTrue(req["retrieval_only"])
                self.assertNotIn("corpus", req)
                self.assertEqual(req["targets"], eligible)
                self.assertIn("DRY RUN:", log.getvalue())
                for t in eligible:
                    path = root / t["run_id"]
                    path.mkdir()
                    (path / f"{t['arch']}-{t['seed']}.pt").write_bytes(b"tiny")
                for t in req["targets"]:
                    t["weight_sha256"] = sha256(b"tiny").hexdigest()
                with (
                    patch.object(eval_br, "ShardedCorpus", side_effect=AssertionError),
                    patch.object(eval_br, "load_external", side_effect=AssertionError),
                    patch.object(eval_br, "restore_model", return_value=tiny()),
                    patch.object(
                        eval_br,
                        "evaluate_retrieval",
                        return_value=({"scores": []}, {"total": {}}),
                    ) as evaluate,
                ):
                    done = eval_br.run_lm_eval(
                        train.Plan(**req["plan"]), root, req, root, Mock(), Mock()
                    )
                self.assertEqual(len(done), len(eligible))
                self.assertEqual(evaluate.call_count, len(eligible))
                self.assertEqual(
                    json.loads((root / "result.json").read_bytes())["completed"], done
                )
                for entry in done:
                    self.assertTrue(
                        (root / f"{entry['model']}-retrieval.json").exists()
                    )
                    self.assertNotIn("fineweb_test", entry)
            for invalid in (
                args[:-3] + ["--retrieval-only"],
                ["train", "--id", "bad", "--retrieval-only"],
            ):
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    cloud.cli(invalid)


class Amendment(unittest.TestCase):
    def test_init_and_schedule(self):
        for arch in ARCHS:
            cfg = Config.for_br("recall_v2b", arch)
            self.assertFalse(cfg.bind_init)
            self.assertTrue(
                cfg.gate_bias
                and cfg.standard_softmax
                and cfg.long_horizon_decay
                and cfg.layer_init_stream
            )
            self.assertEqual(cfg.alpha_mode, "mamba2")
            self.assertEqual(
                replace(cfg, gate_bias=False, long_horizon_decay=False),
                Config.for_br("recall_v2", arch),
            )
        for seed in SEEDS:
            model = tiny("gated_delta", seed, width=32, heads=4, layers=3)
            alphas = []
            for block in model.blocks:
                mix = block.mix
                self.assertTrue((mix.gate.bias == 1).all())
                self.assertTrue(
                    ((mix.a_log.exp() >= 0.5) & (mix.a_log.exp() <= 2)).all()
                )
                dt = torch.nn.functional.softplus(mix.dt_bias)
                self.assertTrue(((dt >= 1e-4) & (dt <= 1e-2)).all())
                alphas.append(mix.log_alpha(torch.zeros(1, 32)).exp())
            self.assertGreater(torch.cat(alphas).mean().item(), 0.985)
        req = cloud.request_for(
            cloud.cli(
                "train --id br-recall-v2b-test --scale recall_v2b --seeds 4101".split()
            )
        )
        plan = train.Plan(**req["plan"])
        self.assertEqual(
            (plan.steps, plan.validation_every, plan.lr, plan.init),
            (3072, 128, 0.002, False),
        )
        self.assertEqual(control._br_units("A", "train_recall", req["plan"]), 5)
        self.assertEqual(train.schedule(63, 3072, 0.002, warmup=64), 0.002)
        self.assertEqual(train.schedule(0, 3072, 0.002), 0.002 / 100)
        self.assertEqual(
            sum(train._dev_due(plan, "delta", 4101, s) for s in range(1, 3073)), 24
        )
        self.assertEqual(train.batch(plan, 4101, 255, None)[0].y.shape, (512, 4))

    def test_all_three_training_streams(self):
        held_out = {
            sha256(x).digest()
            for suite in (data.dev_v2_suite(5107), data.test_v2_grid(6209))
            for batch in suite
            for x in batch.x
        }
        self.assertEqual(len(held_out), 72 * 128)
        for invalid in (0, 3073):
            with self.assertRaises(ValueError):
                data.curriculum_v2b(invalid)
        for seed in SEEDS:
            totals = Counter()
            rows = targets = resets = 0
            for step in range(1, 3073):
                stage = data.curriculum_v2b(step)
                length = (
                    64
                    if step <= 256
                    else 128
                    if step <= 512
                    else 256
                    if step <= 768
                    else 512
                    if step <= 1280
                    else (512, 1024, 512, 2048)[(step - 1281) % 4]
                )
                self.assertEqual(
                    stage, (length, data.LENGTH_KEYS[length], step > 256, step > 512)
                )
                n = 32768 // length
                batches = data.recall_v2b_batch(seed, step)
                self.assertEqual(
                    [b.y.shape for b in batches],
                    [(n // 4, 1), (3 * n // 4, 4)] if stage.reset else [(n, 4)],
                )
                cells = Counter()
                for x, y, meta in batches:
                    self.assertEqual(x.shape, (len(y), length))
                    kinds = Counter(info.kind for info in meta)
                    reset = 0
                    if stage.reset:
                        single = {256: 8, 512: 4, 1024: 4, 2048: 0}[length]
                        reset = single if y.shape[1] == 1 else n // 4 - single
                    self.assertEqual(kinds["reset"], reset)
                    self.assertEqual(
                        kinds["rewrite"], (len(x) - reset) // 2 if stage.rewrite else 0
                    )
                    self.assertEqual(
                        kinds["ordinary"], len(x) - reset - kinds["rewrite"]
                    )
                    rows += len(x)
                    targets += y.size
                    resets += reset
                    for stream, labels, info in zip(x, y, meta, strict=True):
                        self.assertNotIn(sha256(stream).digest(), held_out)
                        self.assertEqual(data.replay_oracle(stream), labels.tolist())
                        if info.kind == "reset":
                            if len(labels) == 4:
                                self.assertEqual(sorted(info.cells), [0, 1, 2, 3])
                            cells.update(info.cells)
                if stage.reset:
                    self.assertEqual(
                        cells,
                        dict.fromkeys(
                            range(4), {256: 26, 512: 13, 1024: 5, 2048: 4}[length]
                        ),
                    )
                totals.update(cells)
            self.assertEqual((rows, targets, resets), (340992, 1255680, 36096))
            self.assertEqual(totals, dict.fromkeys(range(4), 28992))


class FrozenEvaluation(unittest.TestCase):
    def test_full_cpu_grid_and_pairs(self):
        model = tiny()
        sizes = Counter()
        calls = 0

        def forward(x, *, queries):
            nonlocal calls
            self.assertEqual(queries, 1)
            self.assertFalse(model.training)
            sizes[tuple(x.shape)] += 1
            calls += 1
            # A tiny CPU network supplies the logits; a scripted readout makes
            # old-value and false-UNKNOWN errors exactly identifiable.
            logits = Network.forward(model, x[:, -2:], queries=1)
            labels = torch.tensor([data.replay_oracle(row) for row in x.numpy()])
            if calls > 360:
                self.assertEqual(tuple(x.shape), (16, 2048))
                branches = x.reshape(4, 4, -1)
                self.assertTrue(torch.equal(branches[:, 0, :-1], branches[:, 1, :-1]))
                self.assertTrue(torch.equal(branches[:, 2, :-1], branches[:, 3, :-1]))
                self.assertTrue((branches[:, 0, 511] != branches[:, 2, 511]).all())
                labels[2] = labels[0]
                labels[7] = data.UNKNOWN
            return logits.scatter_(2, labels.unsqueeze(-1), 1000.0)

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        target = dict(
            run_id="br-recall-v2b-4101",
            arch="softmax",
            seed=4101,
            steps=3072,
            scale="recall_v2b",
            weight_sha256=sha256(b"tiny").hexdigest(),
        )
        with (
            TemporaryDirectory() as tmp,
            patch.object(model, "forward", new=forward),
            patch.object(ev, "restore_model", return_value=model) as restore,
        ):
            root = Path(tmp)
            ckpt = root / target["run_id"] / "softmax-4101.pt"
            ckpt.parent.mkdir()
            ckpt.write_bytes(b"tiny")
            targets = root / "targets.json"
            targets.write_bytes(canonical([target]))
            req = cloud.request_for(
                cloud.cli(
                    [
                        "eval_recall_v2",
                        "--id",
                        "br-eval-v2b",
                        "--scale",
                        "recall_v2b",
                        "--targets-file",
                        str(targets),
                    ]
                )
            )
            self.assertEqual(control._br_units("A", "train_recall", req["plan"]), 1)
            with self.assertRaises(ValueError):
                control._br_units("B", "train_recall", req["plan"])
            with (
                patch.object(
                    worker,
                    "hardware",
                    return_value=dict(device="A100", gpu_bytes=80 * 2**30),
                ),
                patch.object(worker, "sync_tuning", return_value=0),
                patch.object(torch, "set_num_threads"),
                redirect_stdout(StringIO()),
            ):
                status = worker.run(root, req, Mock())
            out = root / req["id"]
            result = json.loads((out / "result.json").read_bytes())
            self.assertEqual(status["status"], "ok", result.get("reason"))
            restore.assert_called_once_with(
                ckpt, Config.for_br("recall_v2b", "softmax"), 4101, 3072
            )
            self.assertEqual(
                sizes, {(16, 512): 72, (16, 1024): 72, (16, 2048): 840, (8, 4096): 144}
            )
            summary = result["completed"][0]
            grid = json.loads((out / "softmax-4101-test-grid.json").read_bytes())
            self.assertEqual(grid["test_grid_sha256"], summary["test_grid_sha256"])
            self.assertEqual(len(grid["conditions"]), 36)
            for row in grid["conditions"]:
                self.assertEqual(row["length_ood"], row["length"] == 4096)
                self.assertEqual(row["accuracy"], 1)
                if row["kind"] == "reset":
                    for k in (*data.CELLS, "reset_new"):
                        self.assertEqual(row[k], 1)
                else:
                    self.assertEqual(row["false_unknown"], 0)
            pairs = [
                json.loads(line)
                for line in (out / "softmax-4101-pressure.jsonl")
                .read_bytes()
                .splitlines()
            ]
            self.assertEqual(len(pairs), 512 * 6)
            self.assertEqual(
                [
                    (r["a_old_err"], r["false_unk"], r["b_keep"], r["joint_all4"])
                    for r in pairs[:4]
                ],
                [(1, 0, 1, 0), (0, 1, 0, 0), (0, 0, 1, 1), (0, 0, 1, 1)],
            )
            self.assertEqual(
                summary["pressure_auc"], dict(auc=0.5, equal_weight_mean=0.5)
            )
            self.assertEqual(
                summary["diversity_control"],
                {str(d): dict(b_keep=0.75, joint_all4=0.5) for d in (1, 32, 96)},
            )
            by_seed = dict.fromkeys(SEEDS, pairs[::-1])
            self.assertEqual(
                paired_pressure_auc_bootstrap(by_seed, by_seed, n_resamples=10)[
                    "ci_high"
                ],
                0,
            )
            ckpt.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ev.run_recall_v2_eval(
                    train.Plan(**req["plan"]), root, req, out, Mock(), Mock()
                )
            restore.assert_called_once()

    def test_synchronous_auc_bootstrap(self):
        rng = np.random.default_rng(702)
        gdn, delta = rng.integers(2, size=(2, 3, 4, 512))
        gdn[0, 2] = 1
        result = paired_pressure_auc_bootstrap(gdn, delta, n_resamples=200)
        diff = gdn - delta

        def area(x):
            a = x.mean(axis=-1)
            return (a[:, 0] * 32 + a[:, 1] * 128 + a[:, 2] * 352 + a[:, 3] * 256) / 768

        expected = area(diff)
        np.testing.assert_allclose(result["per_seed"], expected)
        self.assertAlmostEqual(result["mean"], expected.mean())
        self.assertAlmostEqual(result["sd"], expected.std(ddof=1))
        self.assertAlmostEqual(result["equal_weight_mean_diff"], diff.mean())
        draws = np.random.Generator(np.random.PCG64(7404)).integers(
            512, size=(200, 512)
        )
        ci = np.quantile(
            [area(diff[:, :, ids]).mean() for ids in draws], [0.025, 0.975]
        )
        np.testing.assert_allclose([result["ci_low"], result["ci_high"]], ci)
        with self.assertRaises(ValueError):
            paired_pressure_auc_bootstrap(gdn[:2], delta[:2])
