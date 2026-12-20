from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from gdnlab.boundary import BINS, MODES, boundary, counts, gates, layout
from gdnlab.train import Plan
from scripts.cloud import cli, request_for, app_for


class Boundary(unittest.TestCase):
    def test_distances_and_masks(self):
        x = np.zeros((2, 80), dtype=np.int64)
        x[0, [3, 76]] = 8191
        x[1, 0] = 8191
        y = x.copy()
        y[1, 77:] = -100
        x[1, 78] = 8191
        group, masks = layout(x, y)
        self.assertEqual(
            group.tolist(),
            [0] * 3 + [2] * 4 + [3] * 12 + [4] * 48 + [5] * 9 + [2] * 4 + [1] * 77,
        )
        self.assertEqual(np.where(masks["eos"])[1].tolist(), [3, 76])
        self.assertEqual(np.where(masks["before"])[1].tolist(), [2, 75])
        n = counts(np.ones_like(group), group)
        self.assertEqual(n.tolist(), [3, 77, 8, 12, 48, 9])
        self.assertEqual(len(n), len(BINS))
        with self.assertRaises(ValueError):
            counts(np.full_like(group, np.nan, dtype=float), group)

    def test_hooks_on_gate_arrays(self):
        proj = Mock()
        fixture = SimpleNamespace(
            blocks=[SimpleNamespace(mix=SimpleNamespace(forget=proj))]
        )
        masks = {
            "eos": torch.tensor([[False, True, False]]),
            "before": torch.tensor([[True, False, False]]),
        }
        x = torch.zeros(1, 3, 2, dtype=torch.bfloat16)
        sums = {k: torch.zeros(1, 2, dtype=torch.float64) for k in masks}
        for mode in MODES:
            with gates(fixture, mode, masks, sums):
                cb = proj.register_forward_hook.call_args.args[0]
                patched = cb(None, None, x)
            if mode == "natural":
                self.assertIsNone(patched)
                for v in sums.values():
                    self.assertEqual(v.tolist(), [[0.5, 0.5]])
            else:
                g = -torch.nn.functional.softplus(patched.float())
                torch.testing.assert_close(g.exp()[masks[mode]], torch.ones(1, 2))
                self.assertTrue((patched[~masks[mode]] == 0).all())
        self.assertEqual(proj.register_forward_hook.return_value.remove.call_count, 3)

    def test_boundary_mock_replay(self):
        flags = [
            "boundary",
            "--task",
            "lm",
            "--id",
            "dry-boundary",
            "--gpu",
            "A100-80GB",
            "--seeds",
            "17",
        ]
        with self.assertRaises(ValueError):
            request_for(cli(flags))
        spec = request_for(cli([*flags, "--source", "lm-17"]))
        app_for(spec)
        plan = Plan(**spec["plan"])
        x = np.array([[4, 8191, 3, 4, 5]])
        y = np.array([[1, 0, 2, 3, -100]])
        stories = SimpleNamespace(valid=range(5), validation=lambda: [(x, y, 4)])
        zeros = torch.zeros
        with (
            tempfile.TemporaryDirectory() as root,
            patch(
                "gdnlab.train.to_device",
                side_effect=lambda x, device: torch.from_numpy(x),
            ),
            patch("gdnlab.train.restore_model") as restore,
            patch("gdnlab.train.digest_file", return_value="sha"),
            patch(
                "torch.zeros",
                side_effect=lambda size, **kw: zeros(size, dtype=kw["dtype"]),
            ),
            patch("torch.autocast", return_value=nullcontext()),
        ):
            # Constant logits supplied by a stub, with no network computation.
            dummy = restore.return_value.eval.return_value
            dummy.blocks = []
            dummy.return_value = zeros((1, 5, 4))
            for arch in ("gated_delta", "softmax"):
                result = boundary(plan, arch, 17, Path(root), stories, Mock(), Mock())
                self.assertEqual((result["tokens"], result["markers"]), (4, 1))
                self.assertAlmostEqual(result["nll"], np.log(4), places=6)
                raw = json.loads(Path(root, f"{arch}-17-boundary.json").read_text())
                self.assertEqual(raw["counts"], [1, 0, 3, 0, 0, 0])
                self.assertEqual(len(raw["sums"]), 3 if arch == "gated_delta" else 1)
