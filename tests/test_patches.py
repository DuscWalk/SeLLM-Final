import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from gdnlab.patches import PATCHES, hooks, samples, swap
from gdnlab.train import Plan
from scripts.cloud import app_for, cli, request_for
from scripts.oracles import respond
from scripts.patching import score_worlds


class PatchTest(unittest.TestCase):
    def test_patch_pairs(self):
        x, y, t, sha = samples()
        self.assertEqual(x.shape, (256, 2, 2, 512))
        self.assertEqual(
            sha, "77d48ec0b8c6384f0a141fa04a5478627ebba49434af767e3a83232c0a157fb8"
        )
        np.testing.assert_array_equal((x[:, 0] != x[:, 1]).sum(-1), np.ones((256, 2)))
        np.testing.assert_array_equal(
            (x[:, 0] != x[:, 1]).argmax(-1), np.repeat(t[:, None], 2, axis=1)
        )
        np.testing.assert_array_equal(x[:, :, 0, :-1], x[:, :, 1, :-1])
        self.assertEqual(
            [respond(r.tolist(), "dictionary") for r in x.reshape(-1, 512)],
            y.flatten().tolist(),
        )

    def test_swap_hooks_only_touch_matching_positions(self):
        # Invoke callbacks directly on synthetic gate arrays (no model forward).
        blocks = [
            SimpleNamespace(mix=SimpleNamespace(forget=Mock(), beta=Mock()))
            for _ in range(3)
        ]
        fixture = SimpleNamespace(blocks=blocks)
        idx = torch.arange(8)
        pos = torch.tensor([1] * 4 + [3] * 4)
        original = torch.arange(8 * 5 * 4).reshape(8, 5, 4).to(torch.bfloat16)
        donors = {}
        expected = original.clone()
        expected[idx, pos] = original[[2, 3, 0, 1, 6, 7, 4, 5], pos]
        for mode, targets in PATCHES.items():
            capture = mode == "natural"
            with hooks(fixture, mode, donors, idx, pos):
                for i, attr in (
                    [k for ks in PATCHES.values() for k in ks] if capture else targets
                ):
                    register = getattr(blocks[i].mix, attr).register_forward_hook
                    callback = register.call_args.args[0]
                    out = callback(None, None, original)
                    if capture:
                        self.assertIsNone(out)
                        torch.testing.assert_close(donors[i, attr], expected[idx, pos])
                    else:
                        torch.testing.assert_close(out, expected)
                        self.assertNotEqual(out.data_ptr(), original.data_ptr())
            for i, attr in targets:
                getattr(
                    blocks[i].mix, attr
                ).register_forward_hook.return_value.remove.assert_called()
        torch.testing.assert_close(swap(swap(original[idx, pos])), original[idx, pos])
        with self.assertRaisesRegex(ValueError, "missing projection"):
            with hooks(fixture, "forget_1", donors, idx, pos):
                pass
        self.assertEqual(
            blocks[0].mix.forget.register_forward_hook.return_value.remove.call_count, 3
        )

    def test_strict_transfer(self):
        targets = np.array([[[202, 3], [202, 222]]] * 4)
        answers = {k: targets.copy() for k in PATCHES}
        answers["natural"][0, 0, 1] = 222  # fails baseline criterion
        swapped = answers["forget_1"] = targets[:, ::-1].copy()
        swapped[1, 0, 0] = 333  # B transferred, but A wrong
        swapped[2, 1, 1] = 111  # unrelated answer
        detail, transfers = score_worlds(answers, targets)
        self.assertEqual(transfers[1]["eligible"], 3)
        self.assertEqual(transfers[1]["both_flipped_a_correct"], 1)
        self.assertEqual(detail[3]["b_other"], 0.25)
        self.assertEqual(detail[3]["b_unknown"], 0.75)

    def test_patch_plan(self):
        args = [
            "patch",
            "--task",
            "recall",
            "--id",
            "dry-patch",
            "--source",
            "recall-123",
            "--gpu",
            "A100-80GB",
        ]
        with self.assertRaises(ValueError):
            request_for(cli(args))
        spec = request_for(cli([*args, "--archs", "gated_delta"]))
        self.assertEqual(Plan(**spec["plan"]).seeds, (17, 29, 43))
        app_for(spec)
