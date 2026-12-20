import unittest
import weakref
from unittest.mock import Mock, patch

import torch

from gdnlab.model import Cache, Config
from gdnlab.speed import cache_bytes, fork_cache, measure, network_cases, summarize_ms


class Speed(unittest.TestCase):
    def test_cache_accounting(self):
        for arch in ("gated_delta", "delta", "softmax"):
            cfg = Config.for_task("lm", arch)
            sizes = [cache_bytes(cfg, 1, t) for t in (128, 512, 8192)]
            if arch == "softmax":
                self.assertEqual(sizes, [t * 16384 for t in (128, 512, 8192)])
            else:
                self.assertEqual(sizes, [8 * (8 * 64 * 64 * 4 + 9 * 512 * 2)] * 3)
            self.assertEqual(cache_bytes(cfg, 8, 128), 8 * sizes[0])

    def test_fork(self):
        with torch.device("meta"):
            cache = [
                Cache(memory=torch.empty(1, 2, 5, 4)),
                Cache(kv=(torch.empty(1, 8, 64, 64),) * 2),
            ]
            fork = fork_cache(cache)
            self.assertIs(fork[0].memory, cache[0].memory)
            self.assertEqual(fork[0].nbytes(), 160)
            fork[0].memory = None
            self.assertIsNotNone(cache[0].memory)

    def test_timer_with_fake_events(self):
        op = Mock()
        with patch("gdnlab.speed.torch.cuda") as cuda:
            cuda.Event.return_value.elapsed_time.return_value = 0.5
            cuda.max_memory_allocated.return_value = 100
            cuda.memory_allocated.return_value = 80
            cuda.max_memory_reserved.return_value = 200
            result = measure(op, Mock())
        self.assertEqual(op.call_count, 111)
        self.assertEqual(result["peak_increment"], 20)
        self.assertEqual(result["cuda"]["median_ms"], 0.5)
        self.assertEqual(len(result["wall"]["raw_ms"]), 50)
        with self.assertRaises(ValueError):
            summarize_ms([0.0])

    def test_previous_cache_released_before_prefill(self):
        live = []

        def fake(tokens, queries, cache):
            b, t = tokens.shape
            for layer in cache:
                live.append(weakref.ref(layer))
                layer.kv = (
                    torch.empty(b, 8, t, 64, dtype=torch.bfloat16, device="meta"),
                ) * 2

        fake.cfg = Config.for_task("lm", "softmax")
        with (
            patch("gdnlab.speed.torch.Generator"),
            patch(
                "gdnlab.speed.torch.randint",
                side_effect=lambda high, size, **kw: torch.empty(size, device="meta"),
            ),
        ):
            it = network_cases(fake, 17)
            next(it)  # prefill
            next(it)  # prepares a cache for decoding
            self.assertTrue(all(ref() is not None for ref in live) and live)
            next(it)  # prefill, next shape
            self.assertTrue(all(ref() is None for ref in live))

    def test_identical_prefix_not_growing(self):
        def fake(tokens, queries, cache):
            b, t = tokens.shape
            self.assertEqual(queries, 1)
            for c in cache:
                if c.kv is not None:
                    self.assertEqual(t, 1)
                    self.assertEqual(c.kv[0].shape[2], 128)
                c.kv = (
                    torch.empty(b, 8, t, 64, dtype=torch.bfloat16, device="meta"),
                ) * 2

        fake.cfg = Config.for_task("lm", "softmax")

        def shape(high, size, **kw):
            return torch.empty(size, device="meta", dtype=torch.long)

        with (
            patch("gdnlab.speed.torch.Generator"),
            patch("gdnlab.speed.torch.randint", side_effect=shape),
        ):
            it = network_cases(fake, 17)
            first, prefill = next(it)
            prefill()
            second, decode = next(it)
            self.assertEqual(first["cache_bytes"], second["cache_bytes"])
            for _ in range(3):
                decode()
