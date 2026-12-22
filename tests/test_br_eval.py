"""Offline B-R §5.2–5.3: no network, paid services or full-model execution."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F

from artifacts.ops import control
from gdnlab import eval_br as ev, retrieval_br as ret, stats_br as stats, worker
from gdnlab.corpus import Document, canonical, document_metrics
from gdnlab.model import Cache, Config, Network, rms
from gdnlab.train import _clone_caches
from scripts import build_br_retrieval as builder, cloud


def tiny(arch="softmax"):
    cfg = replace(
        Config.for_br("50m", arch, backend="recurrent"),
        width=16,
        layers=2,
        heads=2,
        vocab=64,
        ffn=32,
        ffn_attn=32,
        swa_window=8 if arch == "hybrid_h1" else None,
    )
    return Network(cfg).initialize(42).eval()


def doc(name, ids):
    return Document(name, len(ids) * 2, len(ids), np.array(ids, dtype="<u2"))


def guard():
    pass


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())

    @torch.inference_mode()
    def test_hidden_tail_cache(self):
        x = torch.arange(32).reshape(2, 16)
        for arch in ("softmax", "gated_delta", "hybrid_h1"):
            model = tiny(arch)
            ref = model(x)
            cache = [Cache(), Cache()]
            torch.testing.assert_close(
                F.linear(rms(model.hidden(x, cache=cache)), model.embed.weight), ref
            )
            torch.testing.assert_close(
                model(x[:, :1], cache=cache), model(torch.cat([x, x[:, :1]], 1))[:, -1:]
            )
            for k in (1, 5, 16):
                torch.testing.assert_close(model(x, tail_tokens=k), ref[:, -k:])
            torch.testing.assert_close(
                model(x, last_only=True, tail_tokens=1), model(x, last_only=True)
            )
            for kw in (
                dict(tail_tokens=0),
                dict(tail_tokens=-1),
                dict(tail_tokens=17),
                dict(queries=1, tail_tokens=1),
                dict(last_only=True, tail_tokens=2),
            ):
                with self.assertRaises(ValueError):
                    model(x, **kw)

    @torch.inference_mode()
    def test_independent_doc_blocks_and_fp64(self):
        model = tiny()
        docs = [
            doc("first", [4, 5, 8, 6, 7, 9, 10]),
            doc("second", [11, 12]),
            doc("third", [8, 13, 15, 16]),
        ]
        rows, metrics = ev.evaluate_documents(
            model, docs, guard, context=4, batch_size=3
        )
        # Explicit shifted inputs: no cross-document EOS targets or state.
        expected = []
        for xs, ys in [
            ([[2, 4, 5, 8], [6, 7, 9]], [[4, 5, 8, 6], [7, 9, 10]]),
            ([[2, 11]], [[11, 12]]),
            ([[2, 8, 13, 15]], [[8, 13, 15, 16]]),
        ]:
            loss = sum(
                F.cross_entropy(
                    model(torch.tensor([x]))[0], torch.tensor(y), reduction="none"
                )
                .double()
                .sum()
                .item()
                for x, y in zip(xs, ys)
            )
            expected.append(loss)
        self.assertEqual([r["doc_id"] for r in rows], ["first", "second", "third"])
        self.assertEqual([r["nll_sum"] for r in rows], expected)
        self.assertEqual(
            metrics, dict(documents=3, **document_metrics(sum(expected), 13, 26))
        )

    @torch.inference_mode()
    def test_lambada_greedy_from_clean_prefix(self):
        model = tiny("hybrid_h1")
        docs = [
            (doc("one", [4, 5, 7, 12]), 3),
            (doc("multi", [4, 5, 7, 12, 20, 21]), 3),
            (doc("changed", [4, 5, 7, 8, 9]), 3),
            (doc("other", [4, 9, 7, 21, 31, 14]), 3),
            (doc("long", range(4, 22)), 15),
            (doc("skip", [6, 7]), None),
        ]
        rows, summary = ev.evaluate_lambada(model, docs, guard, context=8)
        self.assertEqual(summary["coverage"], 5 / 6)
        self.assertEqual(rows[1]["generated_ids"][:2], rows[2]["generated_ids"])
        self.assertNotEqual(rows[1]["generated_ids"][0], 12)
        for row, (d, start) in zip(rows[:-1], docs[:-1]):
            ids = torch.tensor(d.content.astype("int64"))[-9:]
            target = ids[-(d.tokens - start) :]
            x = ids[: -len(target)].unsqueeze(0)
            prediction = []
            for _ in target:
                pred = model(x)[:, -1].argmax(-1, keepdim=True)
                prediction.append(pred.item())
                x = torch.cat([x, pred], 1)
            self.assertEqual(row["generated_ids"], prediction)
            logits = model(ids[None, :-1])[0, -len(target) :]
            self.assertEqual(row["tf_exact"], torch.equal(target, logits.argmax(-1)))
            self.assertAlmostEqual(
                row["nll_sum"],
                F.cross_entropy(logits, target, reduction="none").double().sum().item(),
                places=5,
            )
        self.assertEqual(summary["tokens"], 12)
        self.assertFalse(rows[-1]["covered"])

    @torch.inference_mode()
    def test_both_long_protocols(self):
        model = tiny("hybrid_h1")
        docs = [doc("a", np.arange(75) % 59 + 3), doc("b", np.arange(91) % 53 + 3)]
        with patch.object(model, "hidden", wraps=model.hidden) as hidden:
            rows, summary = ev.evaluate_long(
                model, docs, guard, lengths=(16, 32, 64), tail=8, chunk=7
            )
            self.assertEqual(
                [call.args[0].shape[1] for call in hidden.call_args_list],
                [16, 32, 64, 64],
            )
        self.assertEqual(summary["protocol_a"]["left_context_range"]["8k"], [57, 64])
        for d, row in zip(docs, rows):
            ids = torch.tensor(d.content.astype("int64"))
            for k, length in zip(("2k", "4k", "8k"), (16, 32, 64)):
                logits = model(ids[None, -length - 1 : -1])[0, -8:]
                ref = (
                    F.cross_entropy(logits, ids[-8:], reduction="none").double().mean()
                )
                self.assertAlmostEqual(row["nll_" + k], ref.item(), places=5)
            ref = F.cross_entropy(
                model(ids[None, :64])[0], ids[1:65], reduction="none"
            ).double()
            torch.testing.assert_close(
                ev.chunked_ce(model, ids[None, :64], ids[None, 1:65], 7)[0], ref
            )
            np.testing.assert_allclose(
                row["bin_nll"], ref.reshape(4, 16).mean(1), atol=1e-6
            )
        self.assertEqual(summary["protocol_b"]["deltas"][0], 0)

    @torch.inference_mode()
    def test_cache_fork_and_conditional_scores(self):
        items = [
            dict(
                prompt=[j] + list(range(4, 14)),
                candidates=[[4, i + 5, 20] for i in range(16)],
                true_idx=j,
            )
            for j in (3, 9)
        ]
        for arch in ("gated_delta", "softmax", "hybrid_h1"):
            model = tiny(arch)
            _, snap = ret._prefill(model, items)
            before = _clone_caches(snap)
            fork = ret._expand_caches(snap, 16)
            model(torch.arange(32)[:, None], cache=fork)
            for c, old, copy in zip(snap, before, fork):
                self.assertEqual(c.position, old.position)
                for a, b, f in zip(
                    (c.memory, c.history, *(c.kv or ())),
                    (old.memory, old.history, *(old.kv or ())),
                    (copy.memory, copy.history, *(copy.kv or ())),
                ):
                    if a is not None:
                        self.assertNotEqual(a.data_ptr(), f.data_ptr())
                        self.assertTrue(torch.equal(a, b))
            with patch.object(model, "forward", wraps=model.forward) as calls:
                scored = ret.score_candidates_cond_ll(model, items, guard)
                self.assertEqual(
                    [tuple(c.args[0].shape) for c in calls.call_args_list],
                    [(2, 11), (32, 1), (32, 1)],
                )
            for item, row in zip(items, scored):
                x = torch.tensor([item["prompt"] + c[:-1] for c in item["candidates"]])
                logits = model(x)[:, -3:].log_softmax(-1)
                ref = (
                    logits.gather(-1, torch.tensor(item["candidates"])[:, :, None])
                    .double()
                    .sum((1, 2))
                )
                np.testing.assert_allclose(row["scores"], ref, atol=2e-6)
                true = item["true_idx"]
                self.assertEqual(row["pred_idx"], ref.argmax().item())
                self.assertEqual(row["rank"], 1 + int((ref > ref[true]).sum()))
                self.assertAlmostEqual(
                    row["margin"],
                    float(ref[true] - max(v for i, v in enumerate(ref) if i != true)),
                    places=5,
                )
        model.embed.weight.zero_()
        tie = ret.score_candidates_cond_ll(model, items[:1], guard)[0]
        self.assertEqual(
            (tie["pred_idx"], tie["rank"], tie["rr"], tie["margin"]), (0, 4, 0.25, 0)
        )

    def test_autoregressive_greedy_and_parse(self):
        model = tiny()
        output = [10, 11, 12, 13, 14, 15, 16, 2] + [2] * 8

        def step(x, **kwargs):
            i = step.i
            if i:
                self.assertEqual(x.tolist(), [[output[i - 1]]])
            step.i += 1
            return F.one_hot(torch.tensor([[output[i]]]), 64).float()

        step.i = 0
        pieces = {str(i + 10): v for i, v in enumerate(" 1234567")}
        with patch.object(model, "forward", side_effect=step):
            result = ret.score_greedy_sniah(
                model, [dict(prompt=[31], orig_value=123456)], pieces, guard
            )[0]
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["generated_ids"], output[:8])
        self.assertEqual(
            ret.parse_digits([10, 11, 12, 13, 14, 15, 16, 17], pieces), "1234567"
        )
        self.assertIsNone(ret.parse_digits([900, 11, 12], pieces))
        self.assertEqual(ret.parse_digits([35, 52, 53, 900, 54], {}), "12")


class FrozenRecipe(unittest.TestCase):
    def test_regenerate_and_verify(self):
        data = builder.OUTPUT.read_bytes()
        if builder.TOKENIZER.exists():
            self.assertEqual(canonical(builder.build_recipe()), data)
        r = json.loads(data)
        self.assertEqual(r["tokenizer_sha256"], ret.TOKENIZER_SHA256)
        self.assertEqual((r["L_val"], r["L_key"]), (7, 3))
        self.assertEqual(len(r["keys"]), 16)
        r["templates"]["question"][0] += 1
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ret.materialize(r)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            builder.build_recipe(builder.OUTPUT)

    def test_all_arrays_and_controls(self):
        r = json.loads(builder.OUTPUT.read_bytes())
        suite = ret.materialize(r)
        self.assertEqual(ret.suite_sha256(suite), r["suite_sha256"])
        digits = set(r["digit_tokens"].values())
        for name, items in suite.items():
            self.assertEqual(len(items), 256)
            for length in (1024, 2048):
                for depth in (0.10, 0.35, 0.65, 0.90):
                    group = [
                        e for e in items if (e["length"], e["depth"]) == (length, depth)
                    ]
                    self.assertEqual(len(group), 32)
                    for i, e in enumerate(group):
                        self.assertEqual(len(e["prompt"]), length)
                        self.assertEqual(len(set(e["cand_values"])), 16)
                        self.assertEqual({len(x) for x in e["candidates"]}, {7})
                        self.assertEqual(
                            e["cand_values"][e["true_idx"]], e["orig_value"]
                        )
                        self.assertTrue(
                            all(c[0] == r["space_token"] for c in e["candidates"])
                        )
                        j = e["item_id"]
                        if name == "no_needle":
                            main = suite["main"][j]
                            self.assertEqual(e["candidates"], main["candidates"])
                            self.assertFalse(digits.intersection(e["prompt"]))
                            a = e["bg_prefix_len"]
                            b = a + e["needle_length"]
                            self.assertEqual(
                                main["prompt"][:a] + main["prompt"][b:],
                                e["prompt"][:a] + e["prompt"][b:],
                            )
                            self.assertEqual(
                                sum(t in digits for t in main["prompt"]), 6
                            )
                        if name == "keyed_permuted":
                            full = suite["keyed_full"][j]
                            block = group[16 * (i // 16) : 16 * (i // 16 + 1)]
                            self.assertEqual(e["key"], f"K{i % 16 + 1:02}")
                            self.assertEqual(e["key"], full["key"])
                            self.assertEqual(
                                e["perm_value"], block[(i + 1) % 16]["orig_value"]
                            )
                            self.assertEqual(e["candidates"], full["candidates"])
                            self.assertEqual(
                                set(e["cand_values"]), {v["orig_value"] for v in block}
                            )
                            a = (
                                e["bg_prefix_len"]
                                + len(r["templates"]["keyed_needle_prefix"])
                                + 3
                                + len(r["templates"]["keyed_needle_mid"])
                                - 1  # separator belongs to both prefix and candidate
                            )
                            b = a + 7
                            self.assertEqual(
                                e["prompt"][a:b],
                                e["candidates"][
                                    e["cand_values"].index(e["perm_value"])
                                ],
                            )
                            self.assertEqual(
                                full["prompt"][:a] + full["prompt"][b:],
                                e["prompt"][:a] + e["prompt"][b:],
                            )


class PairedStatistics(unittest.TestCase):
    def test_five_tiers_and_boundaries(self):
        for d, lo, hi, tier in [
            ([-0.01] * 3, -0.02, -0.006, "I"),
            ([0.01] * 3, 0.006, 0.02, "II"),
            ([-0.005, 0.005, 0], -0.005, 0.005, "III"),
            ([-0.01] * 3, -0.02, -0.005, "IV"),
            ([0.01] * 3, 0.005, 0.02, "V"),
            ([-0.01, -0.01, 0], -0.015, -0.006, "IV"),
            ([-0.03, 0, 0.03], -0.01, 0.01, "V"),
            ([0, 0, 0], -0.006, 0.004, "V"),
        ]:
            self.assertEqual(stats.classify_tier(d, lo, hi), tier)
        with self.assertRaises(ValueError):
            stats.classify_tier([-0.01] * 2, -0.02, 0)
        with self.assertRaises(ValueError):
            stats.multi_seed_bootstrap([[1]] * 2, [[1]] * 2, [1])

    def test_synchronous_ratio_bootstrap(self):
        n = np.array([1, 4, 21, 2])
        a = np.array([[1, 4, 3, 6], [3, 1, 4, 1], [7, 2, 0, 5]], dtype=float)
        b = np.full_like(a, 3)
        result = stats.multi_seed_bootstrap(a, b, n)
        self.assertEqual(result, stats.multi_seed_bootstrap(a, b, n, seed=7401))
        idx = np.random.Generator(np.random.PCG64(7401)).integers(4, size=(10000, 4))
        ratios = (a - b)[:, idx].sum(-1) / n[idx].sum(-1)
        d = (a - b).sum(1) / n.sum()
        np.testing.assert_allclose(result["per_seed"], d)
        self.assertEqual(result["sd"], d.std(ddof=1))
        self.assertEqual(result["same_dir_count"], int((d * d.mean() > 0).sum()))
        np.testing.assert_allclose(
            [result["ci_low"], result["ci_high"]],
            np.percentile(ratios.mean(0), [2.5, 97.5]),
        )
        one = stats.paired_doc_bootstrap(a[0], b[0], n)
        self.assertEqual(one["delta"], d[0])
        self.assertNotAlmostEqual(one["delta"], np.mean((a[0] - b[0]) / n))
        np.testing.assert_allclose(
            [one["ci_low"], one["ci_high"]], np.percentile(ratios[0], [2.5, 97.5])
        )


def command(account):
    return [
        "eval_br",
        "--scale",
        "50m",
        "--gpu",
        "A100-80GB",
        "--targets-file",
        f"configs/br_eval_{account}.json",
        "--id",
        f"br-eval-test-{account}",
        "--seconds",
        "1200",
    ]


class OfflineDispatch(unittest.TestCase):
    def test_two_budgets_offline(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(control, "ROOT", Path(tmp)),
            patch.object(control, "account", side_effect=AssertionError),
            patch.object(cloud, "execute", side_effect=AssertionError),
        ):
            for acct, count, cap in [("a", 4, "1.35"), ("b", 5, "1.15")]:
                w = acct.upper()
                row = "eval_" + acct
                (Path(tmp) / f"{w}.jsonl").touch()
                args = command(acct)
                req = cloud.request_for(cloud.cli(args))
                self.assertEqual(len(req["targets"]), count)
                self.assertEqual(
                    sum(t["run_retrieval"] for t in req["targets"]), count - 2
                )
                self.assertIn("retrieval", req)
                self.assertEqual(control._br_units(w, row, req["plan"]), 1)
                self.assertEqual(control.BR_ROWS[row][1:], (Decimal(cap),) * 2)
                with self.assertRaises(ValueError):
                    control._br_units("B" if w == "A" else "A", row, req["plan"])
                with self.assertRaises(ValueError):
                    control._br_units(
                        w,
                        row,
                        dict(
                            req["plan"], archs=["softmax" if w == "A" else "gated_add"]
                        ),
                    )
                output = StringIO()
                with redirect_stdout(output):
                    self.assertEqual(
                        control.work(w, ["br", "--dry-run", "--row", row, *args]), 0
                    )
                self.assertIn(f"reserve $1.11 row remaining ${cap}", output.getvalue())
                with self.assertRaises((RuntimeError, ValueError)):
                    control.work(
                        w, ["br", "--dry-run", "--row", row, *args[:-1], "2500"]
                    )

    def test_reject_bad_requests(self):
        with redirect_stderr(StringIO()):
            for start in (1, 3, 5):
                args = command("a")
                del args[start : start + 2]
                with self.assertRaises(SystemExit):
                    cloud.cli(args)
        t = json.loads(Path("configs/br_eval_a.json").read_text())[0]
        for bad in (
            [t, t],
            [dict(t, run_id="../oops")],
            [dict(t, steps=30)],
            [dict(t, weight_sha256="bad")],
            [],
        ):
            with self.assertRaises(ValueError):
                ev.validate_targets(bad)

    def test_fetch_new_filenames(self):
        files = {
            f"hybrid_h1-1101-{name}": b"{}\n"
            for name in [
                "fineweb-test.jsonl",
                "wikitext2.jsonl",
                "wikitext103.jsonl",
                "lambada.jsonl",
                "pg19.jsonl",
                "qasper.jsonl",
                "retrieval.json",
            ]
        }
        files.update(
            {k: b"{}\n" for k in ("result.json", "events.jsonl", "request.json")}
        )
        files["files.json"] = canonical(
            {
                k: dict(bytes=len(v), sha256=sha256(v).hexdigest())
                for k, v in files.items()
            }
        )
        volume = Mock()
        volume.read_file.side_effect = lambda name: [files[Path(name).name]]
        with TemporaryDirectory() as tmp:
            cloud.fetch(volume, "test", base=Path(tmp))
            self.assertEqual(
                {p.name for p in (Path(tmp) / "test").iterdir()}, set(files)
            )

    def test_external_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subsets = {}
            for name in (*ev.WIKI, *ev.LONG, "lambada"):
                row = dict(
                    doc_id="abc",
                    start=0,
                    end=2,
                    utf8_bytes=1,
                    continuation_start=1,
                    separator=None,
                )
                meta = subsets[name] = dict(tokens=2, documents=1)
                for field, ext, data in [
                    ("binary", "bin", b"\x06\0\x07\0"),
                    ("index", "jsonl", canonical(row)),
                ]:
                    path = root / f"{name}.{ext}"
                    path.write_bytes(data)
                    meta[field] = dict(
                        file=path.name, bytes=len(data), sha256=sha256(data).hexdigest()
                    )
            enc = sha256(canonical(subsets)).hexdigest()
            m = dict(
                version=1,
                dtype="<u2",
                eos=2,
                vocab=32000,
                split="test",
                ids=[],
                subsets=subsets,
                encoding_sha256=enc,
            )
            expected = dict(
                encoding_sha256=enc,
                count=0,
                ids_sha256=sha256(canonical([])).hexdigest(),
            )
            p = root / "external.json"
            p.write_bytes(canonical(m))
            data, _ = ev.load_external(root, expected)
            self.assertEqual(data["lambada"][0][1], 1)
            self.assertEqual(data["qasper"][0].content.tolist(), [6, 7])
            p.write_bytes(canonical(m) + b" ")
            with self.assertRaises(ValueError):
                ev.load_external(root, expected)
            p.write_bytes(canonical(m))
            for name in subsets:
                for ext in ("bin", "jsonl"):
                    path = root / f"{name}.{ext}"
                    saved = path.read_bytes()
                    path.write_bytes(b"X" * len(saved))
                    with self.assertRaisesRegex(ValueError, "corrupt"):
                        ev.load_external(root, expected)
                    path.write_bytes(saved)

    def test_commit_before_rejecting_bad_weight(self):
        req = cloud.request_for(cloud.cli(command("a")))
        req["targets"] = req["targets"][1:3]
        docs = {
            k: [None] * n
            for k, n in zip((*ev.WIKI, "lambada", *ev.LONG), (62, 62, 5153, 95, 44))
        }
        subsets = dict(
            lambada=dict(covered=5153),
            pg19=dict(passed=True),
            qasper=dict(passed=False),
        )
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                worker,
                "hardware",
                return_value=dict(device="A100", gpu_bytes=80 * 2**30),
            ),
            patch.object(worker, "sync_tuning", return_value=0),
            patch.object(torch, "set_num_threads"),
            patch.object(ev, "ShardedCorpus") as corpus,
            patch.object(ev, "load_external", return_value=(docs, subsets)),
            patch.object(ev, "restore_model", return_value=tiny()) as restore,
            patch.object(
                ev,
                "_evaluate_target",
                return_value=dict(
                    model="gated_delta-1202", fineweb_test=dict(documents=4206)
                ),
            ),
            patch("builtins.print"),
        ):
            corpus.return_value.iter_documents.return_value = [None] * 4206
            corpus.return_value.manifest = dict(
                external={},
                provenance=dict(
                    tokenizer_files={
                        "tokenizer.json": dict(sha256=ret.TOKENIZER_SHA256)
                    }
                ),
            )
            for i, t in enumerate(req["targets"]):
                p = Path(tmp) / t["run_id"]
                p.mkdir()
                (p / f"{t['arch']}-{t['seed']}.pt").write_bytes(b"stub")
                if i == 0:
                    t["weight_sha256"] = sha256(b"stub").hexdigest()
            snapshots = []

            def commit():
                p = Path(tmp) / req["id"] / "result.json"
                if p.exists():
                    snapshots.append(json.loads(p.read_text()))

            status = worker.run(tmp, req, commit)
            self.assertEqual(status["status"], "error")
            self.assertIn("SHA-256 mismatch", snapshots[-1]["reason"])
            self.assertEqual([s["status"] for s in snapshots], ["running", "error"])
            self.assertEqual([len(s["completed"]) for s in snapshots], [1, 1])
            restore.assert_called_once()
