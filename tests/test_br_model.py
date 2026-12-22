"""B-R offline contracts: real sizes on meta only, tiny operators and a CPU stub."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
import torch.nn.functional as F

from gdnlab import train
from gdnlab.model import Cache, Config, Network, _swa_varlen, param_groups, rms, rope
from gdnlab.ops import recurrent


# Frozen §3 totals and non-embedding counts, not derived from model formulas.
COUNTS = {
    ("gated_delta", "none"): (49991800, 33607800, 125214936, 100638936),
    ("delta", "none"): (49971240, 33587240, 125159496, 100583496),
    ("gated_add", "none"): (49991800, 33607800, 125214936, 100638936),
    ("softmax", "none"): (49971200, 33587200, 124993536, 100417536),
    ("hybrid_h1", "none"): (49981500, 33597500, 125104236, 100528236),
    ("gated_delta", "no_conv"): (49930360, 33546360, 125104344, 100528344),
    ("gated_delta", "no_gate"): (47370360, 30986360, 118137048, 93561048),
    ("gated_delta", "l1_norm"): (49991800, 33607800, 125214936, 100638936),
}


def tiny(
    arch="gated_delta", ablation="none", *, seed=1101, scale="50m", backend="recurrent"
):
    """Only a container for inspecting initialization and exercising tiny sublayers."""
    cfg = Config.for_br(scale, arch, backend=backend, ablation=ablation)
    cfg = replace(
        cfg,
        layers=2,
        heads=2,
        width=16,
        vocab=32,
        ffn=32 if arch == "softmax" else 24,
        ffn_attn=32 if arch == "hybrid_h1" else None,
        swa_window=4 if arch == "hybrid_h1" else None,
    )
    return Network(cfg).initialize(seed)


def explicit_attention(q, k, v, window):
    # Independent oracle: slice the visible keys for each query, no SDPA/mask.
    out = []
    for i in range(q.size(1)):
        visible = slice(max(0, i + 1 - window), i + 1)
        scores = (q[:, i : i + 1] * k[:, visible]).sum(-1) / math.sqrt(q.size(-1))
        out.append((scores.softmax(1).unsqueeze(-1) * v[:, visible]).sum(1))
    return torch.stack(out, 1)


class BRModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(23)

    def test_frozen_meta_shapes_and_groups(self):
        with torch.device("meta"):
            for j, scale in enumerate(("50m", "125m")):
                for (arch, ablation), row in COUNTS.items():
                    with self.subTest(scale=scale, arch=arch, ablation=ablation):
                        cfg = Config.for_br(scale, arch, ablation=ablation)
                        model = Network(cfg)
                        actual = sum(p.numel() for p in model.parameters())
                        blocks = sum(p.numel() for p in model.blocks.parameters())
                        self.assertEqual((actual, blocks), row[2 * j : 2 * j + 2])
                        self.assertEqual(cfg.width // cfg.heads, 128)
                        self.assertEqual(
                            cfg.swa_window, 1024 if arch == "hybrid_h1" else None
                        )
                        for i, block in enumerate(model.blocks):
                            attn = arch == "softmax" or (
                                arch == "hybrid_h1" and i % 2 == 1
                            )
                            self.assertEqual(block.mix.attention, attn)
                            if arch == "hybrid_h1" and not attn:
                                self.assertTrue(block.mix.delta and block.mix.gated)
                            layer_row = COUNTS[block.mix.cfg.arch, ablation]
                            self.assertEqual(
                                sum(p.numel() for p in block.parameters()) * cfg.layers,
                                layer_row[2 * j + 1],
                            )
                            ffn = (1504, 2608)[j] if attn else (1328, 2352)[j]
                            self.assertEqual(block.up.out_features, 2 * ffn)
                            self.assertEqual(block.down.in_features, ffn)
                        self.check_groups(model)

    def check_groups(self, model):
        groups = param_groups(model, weight_decay=0.125)
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertCountEqual(ids, map(id, model.parameters()))
        self.assertEqual(ids.count(id(model.embed.weight)), 1)
        wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        for name, p in model.named_parameters():
            self.assertEqual(
                wd[id(p)], 0 if name.endswith(("bias", "a_log")) else 0.125
            )

    def test_decay_and_paired_initialization(self):
        base = tiny()
        for layer in base.blocks:
            m = layer.mix
            self.assertIsNone(m.forget.bias)
            self.assertTrue((m.beta.bias == 0).all())
            for x, lo, hi in (
                (m.a_log.exp(), 1, 16),
                (F.softplus(m.dt_bias), 1e-3, 1e-1),
            ):
                self.assertEqual(x.dtype, torch.float32)
                self.assertTrue(((x >= lo) & (x <= hi)).all())
            x = torch.randn(2, 7, 16)
            with torch.autocast("cpu", torch.bfloat16):
                g = m.log_alpha(x)
                expected = -m.a_log.exp() * F.softplus(m.forget(x).float() + m.dt_bias)
            self.assertEqual(g.dtype, torch.float32)
            torch.testing.assert_close(g, expected, atol=0, rtol=0)
            self.assertTrue(((g.exp() > 0) & (g.exp() < 1)).all())
        ref = base.state_dict()
        for arch, ablation in COUNTS:
            with self.subTest(arch=arch, ablation=ablation):
                for name, p in tiny(arch, ablation).named_parameters():
                    if name in ref and p.shape == ref[name].shape:
                        self.assertTrue(torch.equal(p, ref[name]), name)
        a, b = (layer.mix for layer in base.blocks)
        self.assertFalse(torch.equal(a.qkv.weight, b.qkv.weight))
        self.assertFalse(torch.equal(a.a_log, b.a_log))
        self.assertFalse(torch.equal(a.beta.weight, a.forget.weight))
        self.assertFalse(torch.equal(base.embed.weight, tiny(seed=1202).embed.weight))
        sw = tiny("hybrid_h1").blocks[1]
        for name, p in tiny("softmax").blocks[1].named_parameters():
            self.assertTrue(torch.equal(p, sw.state_dict()[name]))

    def test_recall_v2_vs_archived_recall(self):
        for arch in ("add", "gated_add", "delta", "gated_delta", "softmax"):
            cfg = Config.for_br("recall_v2", arch)
            self.assertEqual(
                (cfg.layers, cfg.width, cfg.heads, cfg.vocab), (3, 256, 4, 512)
            )
            self.assertEqual(cfg.ffn, 736 if arch == "softmax" else 640)
            self.assertFalse(cfg.bind_init)
            self.assertTrue(cfg.standard_softmax and cfg.layer_init_stream)
            m = tiny(arch, scale="recall_v2").blocks[0].mix
            if not m.attention:
                self.assertIsNone(m.gate.bias)
                q, k, _ = m.qkv.weight.chunk(3)
                self.assertFalse(torch.equal(q, k))
                continue
            self.assertFalse(hasattr(m, "conv"))
            x = torch.randn(2, 9, 16)
            q, k, v = m.qkv(x).view(2, 9, 3, 2, 8).unbind(2)
            expected = explicit_attention(rope(q, 0, 8), rope(k, 0, 8), v, 9)
            torch.testing.assert_close(
                m(x), m.proj(expected.flatten(-2)), rtol=1e-5, atol=1e-8
            )
        with torch.device("meta"):
            old = Network(Config.for_task("recall", "gated_delta"))
            self.assertTrue(old.cfg.bind_init)
            self.assertIsNotNone(old.blocks[0].mix.gate.bias)
            self.assertIsNotNone(old.blocks[0].mix.forget.bias)
            self.assertTrue(
                hasattr(
                    Network(Config.for_task("recall", "softmax")).blocks[0].mix, "conv"
                )
            )

    def test_swa_boundaries_isolation_and_gradients(self):
        m = tiny("hybrid_h1").blocks[1].mix
        w = m.cfg.swa_window
        for t in (w - 1, w, w + 1, 2 * w, 2 * w + 3):
            with self.subTest(length=t):
                args = [
                    torch.randn(2, t, 2, 8, dtype=torch.float64, requires_grad=True)
                    for _ in range(3)
                ]
                q, k, v = args
                y = m.attend(q, k, v, None)
                self.assertEqual(m.swa_backend, "masked_sdpa")
                ref = explicit_attention(rope(q, 0, 8), rope(k, 0, 8), v, w)
                cotangent = torch.randn_like(y)
                actual = torch.autograd.grad(y, args, cotangent, retain_graph=True)
                expected = torch.autograd.grad(ref, args, cotangent)
                torch.testing.assert_close(
                    (y, *actual), (ref, *expected), rtol=1e-10, atol=1e-11
                )
                i = t - 2
                (dv,) = torch.autograd.grad(y[0, i].sum(), v)
                # Exactly these inputs can influence this row: no future/other sequence.
                visible = torch.zeros_like(v, dtype=torch.bool)
                visible[0, max(0, i - w + 1) : i + 1] = True
                self.assertTrue(torch.equal(dv != 0, visible))

    def test_varlen_layout_stub(self):
        qkv = torch.randn(2, 9, 3, 2, 8, dtype=torch.bfloat16).unbind(2)

        def stub(q, k, v, cu_q, cu_k, max_q, max_k, *, window_size):
            self.assertEqual((max_q, max_k, window_size), (9, 9, (3, 0)))
            for cu in (cu_q, cu_k):
                self.assertEqual(cu.dtype, torch.int32)
                self.assertEqual(cu.tolist(), [0, 9, 18])
            for z, source in zip((q, k, v), qkv, strict=True):
                self.assertEqual(z.shape, (18, 2, 8))
                self.assertTrue(torch.equal(z, source.reshape(18, 2, 8)))
            return v

        with patch("torch.nn.attention.varlen.varlen_attn", side_effect=stub):
            self.assertTrue(torch.equal(_swa_varlen(*qkv, 4), qkv[2]))

    @torch.inference_mode()
    def test_h1_over_window_prefill_and_four_decodes(self):
        for backend in ("recurrent", "chunked"):
            with self.subTest(backend=backend):
                self.check_decode(*tiny("hybrid_h1", backend=backend).eval().blocks)

    def check_decode(self, gdn, swa):
        w = swa.mix.cfg.swa_window
        prefix = 2 * w + 3
        x = torch.randn(2, prefix + 4, 16)
        state, kv = Cache(), Cache()
        pre = swa(gdn(x[:, :prefix], state), kv)
        for end in range(prefix, prefix + 5):
            if end > prefix:
                token = gdn(x[:, end - 1 : end], state)
                pre = torch.cat((pre, swa(token, kv)), 1)
            full = gdn(x[:, :end], None)
            torch.testing.assert_close(pre, swa(full, None), rtol=0, atol=2e-7)
            self.assertIsNotNone(state.memory)
            self.assertEqual(kv.position, end)
            for z in kv.kv:
                self.assertEqual(z.shape, (2, 2, w, 8))
                self.assertEqual(z.untyped_storage().nbytes(), z.nbytes)
            _, k, _ = swa.mix.features(rms(full), None)
            expected = rope(k, 0, 8)[:, -w:].transpose(1, 2)
            torch.testing.assert_close(kv.kv[0], expected, rtol=1e-6, atol=1e-7)

    def test_ablation_math_and_backward(self):
        for branch in ("no_conv", "no_gate", "l1_norm"):
            with self.subTest(branch=branch):
                m = tiny(ablation=branch).blocks[0].mix
                x = torch.randn(2, 7, 16, requires_grad=True)
                z = m.qkv(x)
                if branch == "no_conv":
                    self.assertFalse(hasattr(m, "conv"))
                else:
                    z = m.conv(F.pad(z.transpose(1, 2), (3, 0))).transpose(1, 2)
                q, k, v = F.silu(z).reshape(2, 7, 3, 2, 8).unbind(2)
                p = 1 if branch == "l1_norm" else 2
                q, k = (F.normalize(a, p=p, dim=-1, eps=1e-6) for a in (q, k))
                torch.testing.assert_close(m.features(x, None), (q, k, v))
                raw, _ = recurrent(q, k, v, m.log_alpha(x), m.beta(x).sigmoid())
                normed = rms(raw).flatten(-2)
                if branch == "no_gate":
                    self.assertFalse(hasattr(m, "gate"))
                else:
                    normed = normed * F.silu(m.gate(x))
                y = m(x)
                torch.testing.assert_close(y, m.proj(normed))
                self.assertTrue(torch.isfinite(y).all())
                y.square().mean().backward()
                for t in (x, *m.parameters()):
                    self.assertIsNotNone(t.grad)
                    self.assertTrue(torch.isfinite(t.grad).all())

    def test_l1_bfloat16_features_and_zero_keys(self):
        m = tiny(ablation="l1_norm").blocks[0].mix
        x = torch.randn(2, 7, 16)
        x[:, 0] = 0
        with torch.autocast("cpu", torch.bfloat16):
            q, k, v = m.features(x, None)
            z = m.conv(F.pad(m.qkv(x).transpose(1, 2), (3, 0))).transpose(1, 2)
            raw = F.silu(z).reshape(2, 7, 3, 2, 8)
        for i, feature in enumerate((q, k)):
            src = raw[:, :, i].float()
            expected = src / src.abs().sum(-1, keepdim=True).clamp_min(1e-6)
            self.assertEqual(feature.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(feature, expected.bfloat16()))
        self.assertTrue(torch.equal(v, raw[:, :, 2]))

    def test_plan_and_exact_lr_prefix(self):
        args = ("train", "lm", ("gated_delta",), (1101,), 2441, 0.0015)
        plan = train.Plan(*args, scale="50m", ablation="no_gate")
        self.assertFalse(plan.config("gated_delta").use_output_gate)
        self.assertEqual(train.Plan(**asdict(plan)), plan)
        self.assertNotIn("scale", asdict(train.Plan(*args)))
        main = replace(plan, steps=12207, ablation="none")
        self.assertEqual(plan.total_steps, main.steps)
        rates = [
            train.schedule(i, plan.steps, plan.lr, total_steps=plan.total_steps)
            for i in range(plan.steps)
        ]
        self.assertEqual(
            rates, [train.schedule(i, main.steps, main.lr) for i in range(plan.steps)]
        )
        self.assertEqual(rates[99], plan.lr)
        self.assertGreater(rates[-1], 0.9 * plan.lr)
        self.assertEqual(replace(main, mode="pilot", steps=61).total_steps, 12207)
        with self.assertRaises(ValueError):
            train.schedule(0, 2441, plan.lr, total_steps=61)

    def test_resume_three_plus_three_exactly_matches_six(self):
        # Simulate a worker stopping immediately after saving step 3. Rebuild
        # both objects and continue the real fit/update loop, with no GPU calls.
        class Stub(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.cfg = cfg
                self.weight = nn.Parameter(torch.randn(7, 7))
                self.bias = nn.Parameter(torch.zeros(7))

            def cuda(self):
                return self

            def initialize(self, seed):
                return self

            def forward(self, x, queries):
                return F.dropout(self.weight[x], p=0.2) + self.bias

        def batch(i):
            # Both cursor and global CPU RNG affect future data.
            x = torch.randint(7, (2, 5))
            return x.numpy(), ((x + i) % 7).numpy()

        plan = train.Plan(
            "train", "lm", ("gated_delta",), (1101,), 6, 0.0015, scale="50m"
        )
        stem = "gated_delta-1101"

        def run(root, split):
            root.mkdir()
            torch.default_generator.manual_seed(1101)
            stories = Mock()
            stories.batch.side_effect = batch
            args = plan, "gated_delta", 1101, root, stories, Mock()
            path = root / f"{stem}.resume.pt"
            if split:
                stop = Mock(side_effect=[None, None, None, InterruptedError])
                with self.assertRaises(InterruptedError):
                    train.fit(*args, stop, checkpoint_every=3)
                half = torch.load(path, weights_only=True)
                self.assertEqual(
                    (half["step"], half["data_cursor"], half["total_steps"]),
                    (3, 3, 12207),
                )
                self.assertEqual(half["seed"], 1101)
                self.assertEqual(half["cfg"], asdict(plan.config("gated_delta")))
                self.assertIsNone(half["cuda_rng_state"])
                torch.default_generator.manual_seed(9999)
            result = train.fit(
                *args, Mock(), resume_from=path if split else None, checkpoint_every=3
            )
            self.assertEqual(
                [call.args[0] for call in stories.batch.call_args_list], list(range(6))
            )
            rows = [
                json.loads(line)
                for file in root.glob("*.jsonl")
                for line in file.read_text().splitlines()
            ]
            rows.sort(key=lambda row: row["step"])
            self.assertEqual([row["step"] for row in rows], list(range(1, 7)))
            state = torch.load(path, weights_only=True)
            self.assertEqual(result["data_sha256"], state["stream_digest"])
            self.assertEqual(result["targets"], 60)
            self.assertEqual(
                [g["weight_decay"] for g in state["optimizer_state"]["param_groups"]],
                [0.1, 0.0],
            )
            for p in state["optimizer_state"]["state"].values():
                self.assertEqual(p["step"].item(), 6)
                self.assertIn("exp_avg", p)
                self.assertIn("exp_avg_sq", p)
            # Wall-clock measurements are not part of the trajectory.
            del state["progress"]
            return [(r["loss"], r["lr"], r["stream_digest"]) for r in rows], state

        with (
            TemporaryDirectory() as tmp,
            patch.object(train, "Network", Stub),
            patch.object(train, "TOKENS", 10),
            patch.object(train, "memory", return_value={}),
            patch.object(
                train, "to_device", side_effect=lambda x, d: torch.from_numpy(x)
            ),
            patch.object(train, "validate", return_value={}),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
        ):
            ref, whole = run(Path(tmp) / "whole", False)
            got, resumed = run(Path(tmp) / "split", True)
            self.assertEqual(got, ref)
            for field in ("model_state", "optimizer_state", "torch_rng_state"):
                torch.testing.assert_close(
                    resumed.pop(field), whole.pop(field), rtol=0, atol=0
                )
            self.assertEqual(resumed, whole)

    def test_rotation_failure_and_mismatch(self):
        model = nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            previous = path.with_name("latest.prev.pt")

            def save(step, keep=2):
                train.save_checkpoint(
                    path,
                    model,
                    opt,
                    cfg={"width": 2},
                    seed=1,
                    step=step,
                    total_steps=6,
                    data_cursor=step * 2,
                    stream_digest=str(step),
                    keep=keep,
                )

            for step in range(1, 4):
                save(step)
            with (
                patch.object(torch, "save", side_effect=OSError("interrupted")),
                self.assertRaises(OSError),
            ):
                save(4)
            self.assertEqual(set(path.parent.iterdir()), {path, previous})
            for file, step in ((path, 3), (previous, 2)):
                state = train.load_checkpoint(file, model, opt, cfg={"width": 2})
                self.assertEqual(
                    (state["step"], state["data_cursor"]), (step, 2 * step)
                )
            for kwargs in ({"seed": 2}, {"total_steps": 7}, {"cfg": {"width": 3}}):
                with self.assertRaises(ValueError):
                    train.load_checkpoint(
                        path, model, opt, **({"cfg": {"width": 2}} | kwargs)
                    )
            save(4, keep=1)
            self.assertEqual(set(path.parent.iterdir()), {path})

    def test_legacy_weight_config_defaults(self):
        cfg = Config.for_task("recall", "gated_delta")
        old = dict(
            arch="gated_delta",
            task="recall",
            width=256,
            layers=3,
            heads=4,
            ffn=640,
            vocab=512,
            backend="fla",
            bind_init=True,
        )
        checkpoint = dict(cfg=old, steps=1024, seed=17, weights={})
        with (
            patch.object(torch, "load", return_value=checkpoint),
            patch.object(train, "Network"),
        ):
            restored = train.restore_model("stub.pt", cfg, 17, 1024)
            restored.load_state_dict.assert_called_once_with({})
            with self.assertRaises(ValueError):
                train.restore_model(
                    "stub.pt", replace(cfg, layer_init_stream=True), 17, 1024
                )
