"""Small mathematical operators only. No neural network or accelerator."""

import itertools
import unittest

import torch
from torch.nn.functional import normalize

from gdnlab.ops import chunked, recurrent, step


def example(length, *, dtype=torch.float64, seed=39):
    rng = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, dtype=dtype, generator=rng)

    shape = (2, length, 3)
    return (
        normalize(normal(*shape, 5), dim=-1),
        normalize(normal(*shape, 5), dim=-1),
        normal(*shape, 7),
        -normal(*shape).abs() / 10,
        normal(*shape).sigmoid(),
        normal(2, 3, 7, 5),
    )


class Operators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_scalar_counterexample(self):
        q = torch.ones(1, 2, 1, 1, dtype=torch.float64)
        v = q.clone()
        v[:, 1] = 0
        b = torch.tensor([1.0, 0.5], dtype=q.dtype).view(1, 2, 1)
        for c in (1, 2, 32):
            y, state = chunked(q, q, v, b.log(), b, chunk_size=c)
            self.assertEqual(y.tolist(), [[[[1.0]], [[0.25]]]])
            self.assertEqual(state.item(), 0.25)

    def test_all_lengths_and_gradients(self):
        for delta, c in itertools.product((False, True), (16, 32)):
            for length in (1, c - 1, c, c + 1, 2 * c, 2 * c + 5):
                with self.subTest(delta=delta, length=length, chunk_size=c):
                    inputs = tuple(t.requires_grad_() for t in example(length))
                    expected = recurrent(*inputs, delta=delta)
                    actual = chunked(*inputs, delta=delta, chunk_size=c)
                    rng = torch.Generator().manual_seed(length)
                    cotangent = [
                        torch.randn(y.shape, dtype=y.dtype, generator=rng)
                        for y in expected
                    ]

                    def grad(out):
                        return torch.autograd.grad(out, inputs, cotangent)

                    for x, y in zip(
                        (*expected, *grad(expected)),
                        (*actual, *grad(actual)),
                        strict=True,
                    ):
                        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-9)

    def test_write_and_forget(self):
        q, k, v, g, b, s = example(8)
        for delta in (False, True):
            y, final = chunked(q, k, v, g, b * 0, s, delta=delta)
            torch.testing.assert_close(final, g.sum(1).exp()[..., None, None] * s)
            torch.testing.assert_close(
                y,
                (g.cumsum(1).exp()[..., None] * torch.einsum("bhvk,bthk->bthv", s, q)),
            )
            a = chunked(q, k, v, g * 0, b, s, delta=delta)
            r = recurrent(q, k, v, g * 0, b, s, delta=delta)
            torch.testing.assert_close(a, r)
        # beta=1 projects out the previous value along a unit key, preserving
        # the orthogonal component. Read occurs after this write.
        keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]).view(
            1, 4, 1, 2
        )
        values = torch.tensor([17.0, 23.0, 91.0, 0.0]).view(1, 4, 1, 1)
        beta = torch.tensor([1.0, 1.0, 1.0, 0.0]).view(1, 4, 1)
        for delta, target in ((True, 91.0), (False, 108.0)):
            out, _ = chunked(keys, keys, values, beta * 0, beta, delta=delta)
            self.assertEqual(out.flatten().tolist(), [17.0, 23.0, target, 23.0])

    def test_edit_geometry(self):
        q, k, v, g, b, s = [x.squeeze(1) for x in example(1)]
        other = -v
        expected = (other - v) * (b * (q * k).sum(-1)).unsqueeze(-1)
        for delta, gated in itertools.product((False, True), repeat=2):
            a, _ = step(q, k, v, g * gated, b, s, delta=delta)
            a2, _ = step(q, k, other, g * gated, b, s, delta=delta)
            torch.testing.assert_close(a2 - a, expected)

    def test_extreme_decay_and_continuation(self):
        q, k, v, g, b, s = example(41)
        g[:, 1::3] = -1000
        g.requires_grad_()
        whole, final = chunked(q, k, v, g, b, s)
        (grad,) = torch.autograd.grad(whole.sum() + final.sum(), g)
        self.assertTrue(torch.isfinite(grad).all())
        for split in (1, 15, 32, 40):
            prefix, state = chunked(
                *(x[:, :split] for x in (q, k, v, g, b)), s, chunk_size=16
            )
            tail, end = recurrent(*(x[:, split:] for x in (q, k, v, g, b)), state)
            torch.testing.assert_close(whole, torch.cat((prefix, tail), 1))
            torch.testing.assert_close(final, end)

    def test_bfloat16_autocast(self):
        *xyz, g, b, s = example(29, dtype=torch.float32)
        xyz = [x.bfloat16() for x in xyz]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out1, state1 = recurrent(*xyz, g, b, s)
            out2, state2 = chunked(*xyz, g, b, s)
        self.assertEqual(out2.dtype, torch.bfloat16)
        self.assertEqual(state2.dtype, torch.float32)
        torch.testing.assert_close(out1, out2, rtol=0.01, atol=0.001)
        torch.testing.assert_close(state1, state2, rtol=1e-5, atol=1e-5)

    def test_invalid(self):
        q, k, v, g, b, s = example(3)
        for args in (
            (q, k, v, g, b, s.mT),
            (q, k, v, g, b.unsqueeze(-1)),
            (q, k[:, :2], v, g, b),
            (q, k, v.long(), g, b),
        ):
            with self.assertRaises(ValueError):
                chunked(*args)
        with self.assertRaises(ValueError):
            chunked(q, k, v, g, b, chunk_size=0)
