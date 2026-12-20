from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from gdnlab.ops import step
from gdnlab.patches import FACTOR_ID, FACTORS, factor_hooks, samples
from gdnlab.train import Plan
from scripts.cloud import app_for, cli, request_for
from scripts.oracles import respond
from scripts.patching import shared_transfers


class FactorHooks(unittest.TestCase):
    def test_factorial_layout_and_labels(self):
        x, y, t, h = samples(FACTOR_ID)
        self.assertEqual(
            h, "07b88fc31119933bc4e90b1e8aaddeaebca38bdc52cd46652326c8bf185fff86"
        )
        np.testing.assert_array_equal(
            (x[:, 0] != x[:, 1]).argmax(-1), np.repeat(t[:, None], 2, axis=1)
        )
        self.assertEqual(
            [respond(row.tolist(), "dictionary") for row in x.reshape(-1, 512)],
            y.flatten().tolist(),
        )
        spec = request_for(
            cli(
                [
                    "factor",
                    "--task",
                    "recall",
                    "--id",
                    "factor-123",
                    "--archs",
                    "gated_delta",
                    "--source",
                    "recall-123",
                    "--gpu",
                    "A100-80GB",
                    "--seconds",
                    "420",
                ]
            )
        )
        self.assertEqual(spec["plan"]["seeds"], (17, 29, 43))
        app_for(spec)
        self.assertEqual(len({frozenset(fields) for fields in FACTORS.values()}), 16)

    def test_nobind_followup_preserves_training_plan(self):
        opts = ["--task", "recall", "--gpu", "A100-80GB", "--no-bind-init"]
        trained = request_for(cli(["train", "--id", "nobind-123", *opts]))
        for mode in ("factor", "diagnose"):
            args = [mode, "--id", f"{mode}-nobind", "--source", trained["id"], *opts]
            if mode == "factor":
                args.extend(["--archs", "gated_delta"])
            spec = request_for(cli(args))
            app_for(spec)
            plan = Plan(**spec["plan"])
            for arch in plan.archs:
                self.assertFalse(plan.config(arch).bind_init)
                self.assertEqual(
                    plan.config(arch), Plan(**trained["plan"]).config(arch)
                )
            for k in ("init", "lr", "seeds", "task", "steps"):
                self.assertEqual(spec["plan"][k], trained["plan"][k])

    def test_shared_denominator_drops_errors_on_either_side(self):
        _, y, _, digest = samples(FACTOR_ID)

        def fixture(drop, lose_a):
            natural = y.copy()
            natural[drop, 0, 1] = 0
            transfer = y[:, ::-1].copy()
            transfer[lose_a, 1, 0] = 0
            answers = {k: transfer for k in FACTORS}
            answers["natural"] = natural
            return {
                f"gated_delta-{seed}": dict(
                    sha256=digest, targets=y.tolist(), answers=answers
                )
                for seed in (17, 29, 43)
            }

        left, right = fixture(4, 9), fixture(5, 11)
        rows = shared_transfers(left, right)
        self.assertEqual(len(rows), 48)
        for r in rows:
            self.assertEqual(r["shared_eligible"], 254)
            self.assertEqual(
                (r["both"], r["bind_only"], r["nobind_only"]),
                (0, 0, 0) if r["patch"] == "natural" else (252, 1, 1),
            )
        right["gated_delta-29"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "cannot pair"):
            shared_transfers(left, right)

    @torch.inference_mode()
    def test_swap_all_subsets_on_small_operator(self):
        # Evaluate only a single mathematical step with hand-supplied projections.
        # No embedding, network, learned parameters or CUDA.
        pos = torch.tensor([1] * 4 + [3] * 4)
        idx = torch.arange(8)
        opposite = torch.tensor([2, 3, 0, 1, 6, 7, 4, 5])
        rng = torch.Generator().manual_seed(118)
        raw = {
            k: torch.randn(8, 5, dim, generator=rng).bfloat16()
            for k, dim in zip("abqkv", [2, 2, 8, 8, 8], strict=True)
        }
        donors = {}

        def before(qkv, field):
            if field in "ab":
                return raw[field]
            return qkv.transpose(1, 2).chunk(3, -1)["qkv".index(field)]

        def update(values):
            z = {k: v[idx, pos].float() for k, v in values.items()}
            q, k, v = (z[s].reshape(8, 2, 4) for s in "qkv")
            return step(
                q, k, v, -z["a"].abs(), z["b"].sigmoid(), torch.ones(8, 2, 4, 4)
            )[1]

        original = update(raw)
        for mode, fields in FACTORS.items():
            mix = SimpleNamespace(conv=Mock(), forget=Mock(), beta=Mock())
            fixture = SimpleNamespace(blocks=[SimpleNamespace(mix=mix)])
            qkv = torch.cat([raw[k] for k in "qkv"], -1).transpose(1, 2).contiguous()

            def invoke(layer, inp):
                register = layer.register_forward_hook
                return (
                    register.call_args.args[0](None, None, inp)
                    if register.called
                    else inp
                )

            with factor_hooks(fixture, mode, donors, idx, pos):
                z = invoke(mix.conv, qkv)
                vals = {k: before(z, k) for k in "qkv"}
                vals.update(
                    a=invoke(mix.forget, raw["a"]), b=invoke(mix.beta, raw["b"])
                )
            for k, actual in vals.items():
                expected = raw[k].clone()
                if k in fields:
                    expected[idx, pos] = raw[k][opposite, pos]
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            if mode == "abkv":
                torch.testing.assert_close(update(vals), original[opposite])
            if mode == "natural":
                torch.testing.assert_close(update(vals), original)
