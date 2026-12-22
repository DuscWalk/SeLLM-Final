"""B-R §7: paired 125M inference profiles. Only the worker runs the CUDA grid.

E0 uses Network unchanged. E1 owns the cache storage, E2 adds device cursors
and fixed I/O, and E3 captures those very same E2 calls. No sampling or data
pipeline is involved. CPU paths are for small, deterministic parity tests.
"""

from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .model import Cache, Network, _normalize, rms, rope

ARCHS = ("softmax", "gated_delta", "hybrid_h1")
TIERS = ("E0", "E1", "E2", "E3")
SHAPES = tuple((b, n) for b in (1, 8) for n in (2048, 4096, 8192, 16384, 32768))
STEPS = {"prefill": 0, "decode_1": 1, "decode_128": 128}
REPS = {"prefill": (5, 20, 20), "decode_1": (10, 50, 50), "decode_128": (2, 10, 10)}
WEIGHT_SEED, INPUT_SEED = 8101, 8102
CHECKPOINTS = (1, 2, 64, 128)


def options(shapes=None, reps=None):
    grid = (
        [tuple(map(int, s.lower().split("x"))) for s in shapes]
        if shapes
        else list(SHAPES)
    )
    if len(set(grid)) != len(grid) or not set(grid) <= set(SHAPES):
        raise ValueError("expected distinct BxL shapes from the 125M grid")
    overrides = {}
    for spec in reps or ():
        op, counts = spec.split(":")
        w, wall, event = map(int, counts.split(","))
        if op not in REPS or op in overrides or w < 0 or min(wall, event) < 1:
            raise ValueError(
                "expected OP:WARMUP,WALL,EVENT with positive sample counts"
            )
        overrides[op] = (w, wall, event)
    return dict(shapes=grid, reps=REPS | overrides, input_seed=INPUT_SEED)


def input_ids(batch, length, vocab, device):
    # Restart for each shape, so splitting the grid never changes any IDs.
    rng = np.random.Generator(np.random.PCG64(INPUT_SEED))
    ids = rng.integers(vocab, size=(batch, length + 128), dtype=np.int64)
    return torch.from_numpy(ids).to(device)


def logical_cache_bytes(
    cfg, batch, consumed_len, *, kv_dtype=torch.bfloat16, state_dtype=torch.float32
):
    total = 0
    d = cfg.width // cfg.heads
    for i in range(cfg.layers):
        layer = cfg.for_layer(i)
        if layer.arch == "softmax":
            ell = (
                consumed_len
                if layer.swa_window is None
                else min(consumed_len, layer.swa_window)
            )
            total += 2 * batch * ell * cfg.width * kv_dtype.itemsize
        else:
            total += batch * cfg.heads * d * d * state_dtype.itemsize
            total += 3 * 3 * batch * cfg.width * kv_dtype.itemsize
    return total


def recurrent_inplace(q, k, v, g, beta, state):
    """Single GDN step. On CUDA the Triton programs own disjoint V rows."""
    if q.is_cuda:
        from .decode import decode

        return decode(q, k, v, g, beta, state, inplace=True)[0]
    state.mul_(g.exp()[..., None, None])
    error = v.float() - (state * k.unsqueeze(-2)).sum(-1)
    state.addcmul_((beta.unsqueeze(-1) * error).unsqueeze(-1), k.unsqueeze(-2))
    return (state * q.unsqueeze(-2)).sum(-1).to(v.dtype)


def _write_prefix(buf, src):
    """Write post-RoPE [B,H,T,D] in at most two slices, even for T % W != 0."""
    n, cap = src.size(2), buf.size(2)
    if n <= cap:
        buf[:, :, :n].copy_(src)
    else:
        slot = n % cap
        buf[:, :, slot:].copy_(src[:, :, n - cap : n - slot])
        if slot:
            buf[:, :, :slot].copy_(src[:, :, -slot:])


def _rotate(x, c, s, out):
    u, v = x.chunk(2, -1)
    left, right = out.chunk(2, -1)
    torch.sub(u * c, v * s, out=left)
    torch.add(v * c, u * s, out=right)
    return out


class Runner:
    """One model/shape. A single cursor and valid length cover all KV layers."""

    def __init__(self, model, tier, prefix):
        if tier not in TIERS[:3] or model.training or torch.is_grad_enabled():
            raise ValueError("expected eval, inference mode and an E0/E1/E2 runner")
        self.model, self.tier = model, tier
        self.cfg = cfg = model.cfg
        self.prefix = prefix
        self.batch, self.length = b, n = prefix.shape
        self.device = device = prefix.device
        self.dtype = dtype = torch.bfloat16 if prefix.is_cuda else torch.float32
        self.window = cfg.swa_window
        self.cap = self.window or n + 128
        self.static = tier == "E2"
        self.cache = [Cache() for _ in model.blocks]
        self.pos = 0
        self.filled = 0
        if tier == "E0":
            return
        h, d = cfg.heads, cfg.width // cfg.heads
        for block, cache in zip(model.blocks, self.cache, strict=True):
            if block.mix.attention:
                cache.kv = tuple(
                    torch.zeros(b, h, self.cap, d, device=device, dtype=dtype)
                    for _ in range(2)
                )
            else:
                cache.history = torch.empty(
                    b, 3 * cfg.width, 3, device=device, dtype=dtype
                )
                cache.memory = torch.empty(
                    b, h, d, d, device=device, dtype=torch.float32
                )
        if cfg.arch != "softmax":
            # Shared 4-tap input; never allocate or alias a new history per step.
            self.conv_input = torch.empty(
                b, 3 * cfg.width, 4, device=device, dtype=dtype
            )
        if not self.static:
            return
        self.token_buf = torch.zeros(b, 1, device=device, dtype=torch.long)
        self.logits_buf = torch.empty(b, 1, cfg.vocab, device=device, dtype=dtype)
        self.pos_buf = torch.zeros(1, device=device, dtype=torch.long)
        self.slot_buf = torch.zeros_like(self.pos_buf)
        self.filled_buf = torch.zeros_like(self.pos_buf)
        if cfg.arch != "gated_delta":
            pos = torch.arange(n + 128, device=device, dtype=torch.float32)
            freq = 10000 ** (
                -torch.arange(0, d, 2, device=device, dtype=torch.float32) / d
            )
            angles = pos[:, None] * freq
            self.cos, self.sin = angles.cos().to(dtype), angles.sin().to(dtype)
            self.c, self.s = (
                torch.empty_like(self.cos[:1]),
                torch.empty_like(self.sin[:1]),
            )
            self.rotated = torch.empty(2, b, 1, h, d, dtype=dtype, device=device)
            self.indices = torch.arange(self.cap, device=device)[None, :]
            self.mask = torch.empty_like(self.indices, dtype=torch.bool)

    def pool_bytes(self):
        reserved = 0 if self.tier == "E0" else sum(c.nbytes() for c in self.cache)
        workspace = sum(
            t.nbytes
            for t in vars(self).values()
            if isinstance(t, torch.Tensor) and t is not self.prefix
        )
        return dict(
            reserved_pool_bytes=reserved, static_pool_bytes=reserved + workspace
        )

    def clear_prefix(self):
        # Empty logical cache. The optimized prefill overwrites every valid
        # entry, so clearing the entire reserved pool would be redundant.
        if self.tier == "E0":
            self.cache.clear()
        self.set_cursor(0)

    def set_cursor(self, pos):
        if self.static:
            self.pos_buf.fill_(pos)
            self.slot_buf.fill_(pos % self.cap)
            self.filled_buf.fill_(min(pos, self.cap))
            if hasattr(self, "mask"):
                torch.lt(self.indices, self.filled_buf, out=self.mask)
        else:
            self.pos = pos
            self.filled = min(pos, self.cap)

    def check_cursor(self, expected):
        # All device reads and assertions are outside capture and timing.
        valid = min(expected, self.cap)
        if self.static:
            actual = (self.pos_buf.item(), self.filled_buf.item(), self.slot_buf.item())
            if actual != (expected, valid, expected % self.cap):
                raise AssertionError(f"device cursor {actual} at {expected=}")
        elif (self.pos, self.filled) != (expected, valid):
            raise AssertionError(f"cursor {self.pos}, {self.filled} at {expected=}")
        if self.tier == "E0":
            for cache in self.cache:
                if cache.kv and (
                    cache.position != expected
                    or any(t.size(2) != valid for t in cache.kv)
                ):
                    raise AssertionError("wrong E0 position or valid KV length")

    def prefill(self):
        if self.tier == "E0":
            self.cache = [Cache() for _ in self.model.blocks]
            out = self.model(self.prefix, cache=self.cache, last_only=True)
        else:
            out = self._forward(self.prefix, prefill=True)
        self.set_cursor(self.length)
        return out

    def step(self, token):
        if self.static:
            self.token_buf.copy_(token)
            return self.decode_step()
        if self.tier == "E0":
            out = self.model(token, cache=self.cache, last_only=True)
        else:
            out = self._forward(token, prefill=False)
        self.pos += 1
        self.filled = min(self.pos, self.cap)
        return out

    def decode_step(self):
        """E2 eager and E3 graph body. Never extract a scalar or vary a shape."""
        self.filled_buf.copy_(self.pos_buf).add_(1).clamp_max_(self.cap)
        if hasattr(self, "mask"):
            torch.lt(self.indices, self.filled_buf, out=self.mask)
            torch.index_select(self.cos, 0, self.pos_buf, out=self.c)
            torch.index_select(self.sin, 0, self.pos_buf, out=self.s)
        out = self._forward(self.token_buf, prefill=False)
        self.pos_buf.add_(1)
        torch.remainder(self.pos_buf, self.cap, out=self.slot_buf)
        return out

    def _attention(self, mix, cache, x, prefill):
        q, k, v = mix.features(x, None)
        kb, vb = cache.kv
        mask = None
        if prefill:
            q, k = (rope(z, 0, z.size(-1)) for z in (q, k))
            if self.window:
                y = mix._swa(q, k, v, self.window)
            else:
                y = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    is_causal=True,
                ).transpose(1, 2)
            _write_prefix(kb, k.transpose(1, 2))
            _write_prefix(vb, v.transpose(1, 2))
            return y.flatten(-2)
        if self.static:
            q = _rotate(q, self.c, self.s, self.rotated[0])
            k = _rotate(k, self.c, self.s, self.rotated[1])
            index = self.slot_buf if self.window else self.pos_buf
            kb.index_copy_(2, index, k.transpose(1, 2))
            vb.index_copy_(2, index, v.transpose(1, 2))
            mask = self.mask
        else:
            d = q.size(-1)
            freq = 10000 ** (
                -torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d
            )
            angles = self.pos * freq
            c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
            q, k = (_rotate(z, c, s, torch.empty_like(z)) for z in (q, k))
            i = self.pos % self.cap if self.window else self.pos
            kb[:, :, i : i + 1].copy_(k.transpose(1, 2))
            vb[:, :, i : i + 1].copy_(v.transpose(1, 2))
            n = min(self.pos + 1, self.cap)
            kb, vb = kb[:, :, :n], vb[:, :, :n]
        # One query sees every valid slot; no chronological roll is needed.
        y = F.scaled_dot_product_attention(q.transpose(1, 2), kb, vb, attn_mask=mask)
        return y.transpose(1, 2).flatten(-2)

    def _recurrent(self, mix, cache, x, prefill):
        if prefill:
            tmp = Cache()
            y = mix.update(x, *mix.features(x, tmp), tmp)
            cache.history.copy_(tmp.history)
            cache.memory.copy_(tmp.memory)
            return y
        z = self.conv_input
        z[:, :, :3].copy_(cache.history)
        z[:, :, 3:].copy_(mix.qkv(x).transpose(1, 2))
        cache.history.copy_(z[:, :, 1:])
        z = F.silu(mix.conv(z).transpose(1, 2))
        q, k, v = z.reshape(self.batch, 3, self.cfg.heads, -1).unbind(1)
        q, k = (_normalize(t, self.cfg.qk_norm) for t in (q, k))
        g = mix.log_alpha(x)[:, 0]
        beta = mix.beta(x).float().sigmoid()[:, 0]
        y = recurrent_inplace(q, k, v, g, beta, cache.memory)
        return rms(y).view(self.batch, 1, -1) * F.silu(mix.gate(x))

    def _forward(self, tokens, *, prefill):
        x = self.model.embed(tokens).to(self.dtype)
        for block, cache in zip(self.model.blocks, self.cache, strict=True):
            mix = block.mix
            op = self._attention if mix.attention else self._recurrent
            x = x + mix.proj(op(mix, cache, rms(x), prefill))
            gate, value = block.up(rms(x)).chunk(2, -1)
            x = x + block.down(F.silu(gate) * value)
        logits = F.linear(rms(x[:, -1:]), self.model.embed.weight)
        return self.logits_buf.copy_(logits) if self.static else logits


def _sync(runner):
    if runner.prefix.is_cuda:
        torch.cuda.synchronize()


def _timed(runner, fn):
    _sync(runner)
    start = perf_counter()
    value = fn()
    _sync(runner)
    return value, (perf_counter() - start) * 1000


def _storage(runner):
    for cache in runner.cache:
        yield from cache.kv or (cache.history, cache.memory)
    if runner.static:
        yield runner.token_buf
        yield runner.logits_buf


def _digest(tensors):
    """All bytes participate. Reduce on device, not a multi-GB PCIe transfer."""
    digest = sha256()
    checks = []
    for t in tensors:
        raw = t.detach().contiguous().view(torch.uint8).flatten()
        if t.is_cuda:
            words = raw.view(torch.int32)
            # Striped sums plus contiguous block sums detect both within-row
            # modifications and row permutations. Bound the copied digest size.
            width = min(256, words.numel() & -words.numel())
            grid = words.view(-1, width)
            checks.append(grid.sum(0))
            stripes = min(256, grid.size(0) & -grid.size(0))
            checks.append(grid.sum(1).view(-1, stripes).sum(0))
        else:
            digest.update(raw.numpy())
    if checks:
        digest.update(torch.cat(checks).cpu().numpy())
    return digest.hexdigest()


class Snapshot:
    """Private detached source, distinct from all mutable restore targets."""

    def __init__(self, runner):
        self.runner = runner
        runner.check_cursor(runner.length)
        self.targets = tuple(_storage(runner))
        self.location = "gpu" if runner.prefix.is_cuda else "cpu"
        size = sum(t.nbytes for t in self.targets)
        if self.location == "gpu":
            free, _ = torch.cuda.mem_get_info()
            reusable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if free + reusable < 2 * size + 2**30:
                self.location = "cpu"
            else:
                try:
                    self.source = tuple(t.detach().clone() for t in self.targets)
                except torch.cuda.OutOfMemoryError:
                    self.location = "cpu"
        if self.location == "cpu":
            # The worker has only 8 GiB of host RAM. Never try to pin the
            # maximum global prefix (9 GiB); recompute it instead.
            if runner.prefix.is_cuda and size > 2**30:
                self.location = "recompute"
            else:
                try:
                    self.source = tuple(
                        torch.empty_like(t, device="cpu", pin_memory=t.is_cuda).copy_(
                            t.detach()
                        )
                        for t in self.targets
                    )
                except RuntimeError:
                    if not runner.prefix.is_cuda:
                        raise
                    self.location = "recompute"
        if self.location == "recompute":
            self.source = (runner.prefix.detach().clone(),)
            if runner.static:
                self.source += (runner.token_buf.detach().clone(),)
            self.targets = ()
        self.digest = _digest(self.source)

    def check(self):
        if _digest(self.source) != self.digest:
            raise AssertionError("prefix snapshot was modified")

    def restore(self):
        r = self.runner
        if self.location == "recompute":
            r.prefix.copy_(self.source[0])
            r.clear_prefix()
            r.prefill()
            if r.static:
                r.token_buf.copy_(self.source[1])
        else:
            if r.tier == "E0":
                # E0 replaces its cache tensors. Rebind to the original writable
                # destinations before restoring *all* bytes from private storage.
                for i, block in enumerate(r.model.blocks):
                    a, b = self.targets[2 * i : 2 * i + 2]
                    r.cache[i] = (
                        Cache(kv=(a, b), position=r.length)
                        if block.mix.attention
                        else Cache(history=a, memory=b)
                    )
            for dst, src in zip(self.targets, self.source, strict=True):
                dst.copy_(src, non_blocking=True)
            r.set_cursor(r.length)
        _sync(r)
        r.check_cursor(r.length)


def capture_cuda(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    return graph


class Graph:
    """Wrap an already checked E2 call; the token copy is NOT captured."""

    def __init__(self, runner, *, snapshot=None, capture=capture_cuda):
        if not runner.static:
            raise ValueError("graph requires E2 buffers")
        self.runner = runner
        self.decode = snapshot is not None
        body = runner.decode_step if self.decode else runner.prefill

        def reset():
            if self.decode:
                snapshot.restore()
            else:
                runner.clear_prefix()

        # Warm up the same addresses on a side stream before capture. Never
        # replay with the state left by a warmup or by a mock capture.
        # The outer context restores the calling stream even on capture_end
        # errors (e.g., a varlen kernel unsupported inside a prefill graph).
        _sync(runner)
        stream = (
            torch.cuda.stream(torch.cuda.Stream())
            if runner.prefix.is_cuda
            else nullcontext()
        )
        with stream:
            reset()
            body()
            reset()
            self.graph, capture_ms = _timed(runner, lambda: capture(body))
        reset()
        _, first_ms = _timed(runner, self.graph.replay)
        runner.check_cursor(runner.length + int(self.decode))
        pool = 0
        if runner.prefix.is_cuda:
            segments = torch.cuda.memory_snapshot(
                self.graph.pool(), include_traces=False
            )
            pool = sum(segment["total_size"] for segment in segments)
        self.stats = dict(
            graph_capture_ms=capture_ms, first_replay_ms=first_ms, graph_pool_bytes=pool
        )

    def prefill(self):
        self.graph.replay()
        return self.runner.logits_buf

    def step(self, token):
        self.runner.token_buf.copy_(token)
        self.graph.replay()
        return self.runner.logits_buf


def _failure(exc, *, capture=False):
    status = (
        "na"
        if capture or isinstance(exc, TimeoutError)
        else ("oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "failed")
    )
    failure = dict(status=status, reason=f"{type(exc).__name__}: {exc}")
    if status == "failed":
        failure["correctness"] = False
    return failure


def try_graph(runner, *, snapshot=None, capture=capture_cuda):
    try:
        graph = Graph(runner, snapshot=snapshot, capture=capture)
    except Exception as exc:
        # No fallback to eager under an E3 label. A replay cursor mismatch is
        # a correctness failure, not a missing graph capability.
        return None, _failure(exc, capture=not isinstance(exc, AssertionError))
    return graph, graph.stats


def _chronological(runner, cache, pos):
    n = min(pos, runner.cap)
    if runner.tier != "E0" and runner.window and pos > n:
        indices = (torch.arange(n, device=runner.device) + pos) % n
        return tuple(t.index_select(2, indices) for t in cache.kv)
    return tuple(t[:, :, :n] for t in cache.kv)


def compare(runner, logits, ref, expected, pos, *, tail=False):
    """Compare each tensor (not a pooled norm) and every valid chronological slot."""
    runner.check_cursor(pos)
    ref.check_cursor(pos)
    if (
        runner.static
        and hasattr(runner, "mask")
        and not torch.equal(runner.mask, runner.indices < min(pos, runner.cap))
    ):
        raise AssertionError("incorrect valid slots")
    names, stats = [], []

    def check(name, a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"{name}: shape/precision mismatch")
        if not a.is_cuda:
            torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
        reference = b.float()
        diff = (a.float() - reference).abs_()
        names.append(name)
        stats.append(torch.stack((diff.norm(), reference.norm(), diff.amax())))

    check("logits", logits, expected)
    for i, (c, base) in enumerate(zip(runner.cache, ref.cache, strict=True)):
        if base.kv is None:
            check(f"state.{i}", c.memory, base.memory)
            check(f"history.{i}", c.history, base.history)
        else:
            k, v = _chronological(runner, c, pos)
            check(f"key.{i}", k, base.kv[0])
            check(f"value.{i}", v, base.kv[1])
    worst = 0.0
    for name, (delta, norm, maximum) in zip(
        names, torch.stack(stats).tolist(), strict=True
    ):
        if not np.isfinite([delta, norm, maximum]).all():
            raise ArithmeticError(f"nonfinite {name} at {pos}")
        rel = delta / max(norm, 1e-6)
        is_tail = tail and runner.cfg.layers == 12
        bad = (
            maximum > 0.002
            if norm <= 1e-6
            else (rel >= 0.05 if is_tail else rel > 0.02)
        )
        if bad and logits.is_cuda:
            raise AssertionError(f"{name} at {pos}: {rel=}, {maximum=}")
        worst = max(worst, rel)
    return worst


def verify_prefill(runner, logits):
    full = Runner(runner.model, "E0", runner.prefix)
    return compare(runner, logits, full, full.prefill(), runner.length)


def verify_decode(runner, snapshot, step, tokens, *, graph=False, guard=lambda: None):
    """An independent E0 fork and a fresh full-prefix cache at every checkpoint."""
    fork = Runner(runner.model, "E0", runner.prefix)
    fork.prefill()
    snapshot.restore()
    n = runner.length
    if graph:
        first = step(tokens[:, :1]).clone()
        runner.check_cursor(n + 1)
        snapshot.restore()
        other = step((tokens[:, :1] + 1) % runner.cfg.vocab)
        runner.check_cursor(n + 1)
        if (
            not (first != other).flatten(1).any(1).all()
            or not torch.isfinite(first).all()
            or not torch.isfinite(other).all()
        ):
            raise AssertionError(
                "graph ignored changed token or produced nonfinite logits"
            )
        snapshot.restore()
    errors, finite = {}, []
    for i in range(1, 129):
        token = tokens[:, i - 1 : i]
        result = step(token)
        baseline = fork.step(token)
        finite.append(torch.isfinite(result).all() & torch.isfinite(baseline).all())
        if i in CHECKPOINTS:
            guard()
            if not torch.stack(finite).all():
                raise ArithmeticError(f"nonfinite cached logits by step {i}")
            e0 = compare(
                runner,
                result,
                fork,
                baseline,
                n + i,
                tail=runner.window is not None and runner.tier != "E0",
            )
            full = Runner(
                runner.model, "E0", torch.cat((runner.prefix, tokens[:, :i]), 1)
            )
            error = compare(runner, result, full, full.prefill(), n + i, tail=True)
            errors[i] = dict(e0=e0, full=error)
            del full
    snapshot.check()
    return dict(max_relative_l2=errors, input_change_proved=graph, end_position=n + 128)


@contextmanager
def _compilations(stats):
    """Triton 3.6 compiler time is a subset of cold/gate wall time, not added to it."""
    from triton import knobs

    def record(*, times, cache_hit, **kwargs):
        if not cache_hit:
            stats["compile_ms"] += times.total / 1000

    stats["compile_ms"] = 0.0
    with knobs.compilation.scope():
        knobs.compilation.listener = record
        yield


def _rates(op, batch, length, wall, events):
    ms = float(np.median(wall))
    if not np.isfinite(wall + events).all() or min(wall + events) <= 0:
        raise ArithmeticError("invalid latency sample")
    return dict(
        wall_median_ms=ms,
        wall_p95_ms=float(np.percentile(wall, 95)),
        event_median_ms=float(np.median(events)),
        event_p95_ms=float(np.percentile(events, 95)),
        tokens_s=1000 * batch * (STEPS[op] or length) / ms,
        ms_per_token_per_seq=ms / (STEPS[op] or length),
    )


def _run_steps(step, tokens):
    for token in tokens:
        logits = step(token)
    return logits


def _operator_sample(runner, fn, snapshot):
    """Separate diagnostic launch, never mixed into either latency sample set."""
    if snapshot:
        snapshot.restore()
    else:
        runner.clear_prefix()
    _sync(runner)
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as trace:
            fn()
            torch.cuda.synchronize()
        times = Counter()
        for event in trace.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                times[event.name] += event.device_time_total / 1000
        if not times:
            raise RuntimeError("no CUDA kernel events")
        result = dict(
            status="ok",
            scope="first_step" if snapshot else "prefill",
            kernel_sum_ms=sum(times.values()),
            top_kernels_ms=times.most_common(8),
        )
    except Exception as exc:
        result = _failure(exc, capture=True)
    if snapshot:
        snapshot.check()
    return result


def _measure(cell, runner, fn, snapshot, guard):
    """Restore, digest, host reads, and events never enter the wall interval."""
    started = perf_counter()
    op = cell["op"]
    steps = STEPS[op]
    wall, events, enqueue, restores = [], [], [], []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    if snapshot:
        snapshot.check()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()  # release the full-recompute oracle's allocator blocks
    peak_allocated = peak_reserved = 0
    for mode in ("warmup", "wall", "event"):
        for i in range(cell[mode + "_reps"]):
            guard()
            if snapshot:
                t = perf_counter()
                snapshot.restore()
                restores.append((perf_counter() - t) * 1000)
            else:
                runner.clear_prefix()
                torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            if mode == "wall":
                if not i:
                    before = torch.cuda.memory_stats()
                t = perf_counter()
                logits = fn()
                queued = perf_counter()
                torch.cuda.synchronize()
                wall.append((perf_counter() - t) * 1000)
                enqueue.append((queued - t) * 1000)
                if not i:
                    after = torch.cuda.memory_stats()
                    for key, metric in (
                        ("dynamic_allocations", "allocation.all.allocated"),
                        ("dynamic_allocated_bytes", "allocated_bytes.all.allocated"),
                    ):
                        cell[key + "_per_call"] = after[metric] - before[metric]
            elif mode == "event":
                start.record()
                logits = fn()
                end.record()
                end.synchronize()
                events.append(start.elapsed_time(end))
            else:
                logits = fn()
                torch.cuda.synchronize()
            peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated())
            peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
            runner.check_cursor(runner.length + steps)
            if not torch.isfinite(logits).all():
                raise ArithmeticError("nonfinite measured logits")
            del logits
            if snapshot:
                snapshot.check()
    cell.update(
        **_rates(op, runner.batch, runner.length, wall, events),
        raw_wall_ms=wall,
        raw_event_ms=events,
        host_enqueue_median_ms=float(np.median(enqueue)),
        restore_median_ms=float(np.median(restores)) if restores else None,
        peak_allocated=peak_allocated,
        peak_reserved=peak_reserved,
        total_seconds=perf_counter() - started,
    )


def _cells(cfg, batch, length, reps):
    for tier in TIERS:
        for op, steps in STEPS.items():
            warmup, wall, event = reps[op]
            yield dict(
                arch=cfg.arch,
                batch=batch,
                length=length,
                tier=tier,
                op=op,
                status="na",
                reason="not run",
                correctness=False,
                warmup_reps=warmup,
                wall_reps=wall,
                event_reps=event,
                wall_median_ms=None,
                wall_p95_ms=None,
                event_median_ms=None,
                event_p95_ms=None,
                tokens_s=None,
                ms_per_token_per_seq=None,
                total_seconds=None,
                peak_allocated=None,
                peak_reserved=None,
                static_pool_bytes=None,
                logical_cache_bytes=logical_cache_bytes(cfg, batch, length + steps),
                reserved_pool_bytes=None,
                snapshot_in_peak=False,
                snapshot_location=None,
                alloc_ms=None,
                cold_ms=None,
                compile_ms=None,
                graph_capture_ms=None,
                first_replay_ms=None,
                graph_pool_bytes=None,
                speedup_vs_prev_tier=None,
            )


def _speedups(cells):
    prev = {}
    for cell in cells:
        key = cell["arch"], cell["batch"], cell["length"], cell["op"]
        base = prev.get(key)
        if (
            base
            and TIERS.index(base["tier"]) + 1 == TIERS.index(cell["tier"])
            and all(c["status"] == "ok" and c["correctness"] for c in (base, cell))
        ):
            cell["speedup_vs_prev_tier"] = (
                base["wall_median_ms"] / cell["wall_median_ms"]
            )
        prev[key] = cell


def _backends(runner, tier):
    cfg = runner.cfg
    return dict(
        attention="SDPA" if cfg.arch != "gated_delta" else None,
        swa=next(
            (
                block.mix.swa_backend
                for block in runner.model.blocks
                if block.mix.swa_backend
            ),
            None,
        ),
        recurrent_prefill=cfg.backend if cfg.arch != "softmax" else None,
        recurrent_decode=("triton_out_of_place" if tier == "E0" else "triton_in_place")
        if cfg.arch != "softmax"
        else None,
        history=("cat+clone" if tier == "E0" else "fixed_4_tap_scratch+copy")
        if cfg.arch != "softmax"
        else None,
        kv=None
        if cfg.arch == "gated_delta"
        else (
            ("cat+slice" if runner.window else "cat")
            if tier == "E0"
            else ("ring" if runner.window else "indexed")
        ),
        valid_length=None
        if cfg.arch == "gated_delta"
        else ("device_mask" if runner.static else "slice"),
        dynamic_shape_fallback=False,
    )


def _prefill_cell(runner, cell, guard, measure, capture):
    guard()
    fn = runner.prefill
    if cell["tier"] == "E3":
        graph, info = try_graph(runner, capture=capture)
        cell.update(info)
        if graph is None:
            return
        fn = graph.prefill
    with _compilations(cell):
        logits, cell["cold_ms"] = _timed(runner, fn)
    error = verify_prefill(runner, logits)
    del logits
    cell.update(
        correctness=True,
        max_relative_l2=error,
        backends=_backends(runner, cell["tier"]),
    )
    if measure:
        cell["operator_profile"] = _operator_sample(runner, fn, None)
        _measure(cell, runner, fn, None, guard)
    cell.update(status="ok", reason=None)


def _decode_cells(runner, cells, tokens, guard, measure, capture):
    guard()
    # Build from the verified eager prefix even if a separate prefill graph
    # was unavailable. No prefill graph or oracle tensors survive into timing.
    runner.clear_prefix()
    runner.prefill()
    if runner.static:
        runner.token_buf.copy_(tokens[:, :1])
    snapshot, snapshot_ms = _timed(runner, lambda: Snapshot(runner))
    tier = cells[0]["tier"]
    step = runner.step
    if tier == "E3":
        graph, info = try_graph(runner, snapshot=snapshot, capture=capture)
        for cell in cells:
            cell.update(info)
        if graph is None:
            return
        step = graph.step
    # Warm compiler and obtain cold costs before the reference sweep. The two
    # operations share one graph but not a cursor, fork or timer sample.
    slices = tokens.split(1, dim=1)
    for cell in cells:
        cell.update(
            snapshot_digest=snapshot.digest,
            snapshot_location=snapshot.location,
            snapshot_in_peak=snapshot.location == "gpu",
            snapshot_ms=snapshot_ms,
        )
        if not measure and cell["op"] == "decode_128":
            continue
        snapshot.restore()
        count = STEPS[cell["op"]]
        with _compilations(cell):
            _, cell["cold_ms"] = _timed(
                runner, lambda: _run_steps(step, slices[:count])
            )
        runner.check_cursor(runner.length + count)
    proof = verify_decode(
        runner, snapshot, step, tokens, graph=tier == "E3", guard=guard
    )
    diagnostic = (
        _operator_sample(runner, lambda: step(slices[0]), snapshot) if measure else None
    )
    for cell in cells:
        count = STEPS[cell["op"]]
        cell.update(
            correctness=True,
            backends=_backends(runner, tier),
            operator_profile=diagnostic,
            input_change_proved=proof["input_change_proved"],
            start_position=runner.length,
            end_position=runner.length + count,
            max_relative_l2={
                i: error for i, error in proof["max_relative_l2"].items() if i <= count
            },
        )
        inputs = slices[:count]
        try:
            if measure:
                _measure(
                    cell, runner, lambda: _run_steps(step, inputs), snapshot, guard
                )
            cell.update(status="ok", reason=None)
        except Exception as exc:
            cell.update(_failure(exc))


def _tier(model, prefix, tokens, tier, rows, guard, *, measure, capture):
    guard()
    start = perf_counter()
    runner = Runner(model, tier, prefix)
    _sync(runner)
    alloc_ms = (perf_counter() - start) * 1000
    # Capture only after the exact corresponding E2 operation was verified.
    for name in ("E2", "E3") if tier == "E2" else (tier,):
        group = [rows[name, op] for op in STEPS]
        for cell in group:
            cell.update(**runner.pool_bytes(), alloc_ms=alloc_ms)
            if (
                name == "E3"
                and cell["reason"] == "not run"
                and not rows["E2", cell["op"]]["correctness"]
            ):
                cell.update(status="na", reason="E2 correctness gate did not pass")
        pre, *decodes = group
        if pre["reason"] == "not run":
            try:
                _prefill_cell(runner, pre, guard, measure, capture)
            except Exception as exc:
                pre.update(
                    _failure(
                        exc,
                        capture=name == "E3"
                        and isinstance(exc, torch.cuda.OutOfMemoryError),
                    )
                )
        pending = [c for c in decodes if c["reason"] == "not run"]
        if not pending:
            continue
        if name != "E3" and not pre["correctness"]:
            for cell in pending:
                cell.update(status=pre["status"], reason="prefix: " + pre["reason"])
            continue
        try:
            _decode_cells(runner, pending, tokens, guard, measure, capture)
        except Exception as exc:
            for cell in pending:
                if cell["reason"] == "not run":
                    cell.update(_failure(exc))


def profile(
    model, ids, guard, reps=REPS, *, measure=True, capture=capture_cuda, blocked=None
):
    """Also used with tiny CPU models, no timers and a graph double in tests."""
    prefix, tokens = ids[:, :-128].contiguous(), ids[:, -128:].contiguous()
    rows = {(c["tier"], c["op"]): c for c in _cells(model.cfg, *prefix.shape, reps)}
    for key, failure in (blocked or {}).items():
        rows[key].update(failure)
    for tier in TIERS[:3]:
        try:
            guard()
            if measure:
                torch.cuda.empty_cache()
            _tier(
                model,
                prefix,
                tokens,
                tier,
                rows,
                guard,
                measure=measure,
                capture=capture,
            )
        except Exception as exc:
            for (name, _), cell in rows.items():
                if (tier == name or (tier, name) == ("E2", "E3")) and cell[
                    "reason"
                ] == "not run":
                    cell.update(_failure(exc))
    cells = list(rows.values())
    if measure:
        _speedups(cells)
    return cells


def _boundary_gate(model, batch, guard, report):
    blocked = {}
    checks = []
    for length in (1023, 1024, 1025, 2048):
        guard()
        ids = input_ids(batch, length, model.cfg.vocab, "cuda")
        cells = profile(model, ids, guard, measure=False)
        for cell in cells:
            entry = {
                k: cell[k]
                for k in (
                    "length",
                    "tier",
                    "op",
                    "status",
                    "reason",
                    "cold_ms",
                    "compile_ms",
                )
            }
            for k in ("max_relative_l2", "input_change_proved", "end_position"):
                if k in cell:
                    entry[k] = cell[k]
            checks.append(entry)
            if cell["status"] != "ok" and not (
                cell["tier"] == "E3"
                and cell["op"] == "prefill"
                and cell["status"] == "na"
            ):
                blocked[cell["tier"], cell["op"]] = dict(
                    status=cell["status"], reason=f"gate L={length}: {cell['reason']}"
                )
        report(
            "system_gate",
            arch=model.cfg.arch,
            batch=batch,
            length=length,
            blocked=len(blocked),
        )
    return checks, blocked


def _architecture(plan, arch, batch, length, reps, gates, guard, report):
    guard()
    torch.cuda.empty_cache()
    start = perf_counter()
    cfg = plan.config(arch)
    model = Network(cfg).cuda().initialize(WEIGHT_SEED).eval()
    ids = input_ids(batch, length, cfg.vocab, "cuda")
    torch.cuda.synchronize()
    init_ms = (perf_counter() - start) * 1000
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if (arch, batch) not in gates:
            gates[arch, batch] = _boundary_gate(model, batch, guard, report)
        checks, blocked = gates[arch, batch]
        cells = profile(model, ids, guard, reps, blocked=blocked)
    return cells, dict(arch=arch, init_ms=init_ms, boundary_checks=checks)


@torch.inference_mode()
def benchmark(plan, root, request, out, report, guard, *, on_complete):
    if request["gpu"] != "A100-80GB" or plan.mode != "sys_125m":
        raise ValueError("expected A100-80GB system run")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    gates = {}
    reps = request.get("reps", REPS)
    for batch, length in request.get("shapes", SHAPES):
        shift = SHAPES.index((batch, length)) % len(plan.archs)
        order = plan.archs[shift:] + plan.archs[:shift]
        entry = dict(
            batch=batch,
            length=length,
            arch_order=order,
            weight_seed=WEIGHT_SEED,
            input_seed=INPUT_SEED,
            precision="BF16 autocast; FP32 states and gates; TF32 off",
            compile_scope="Triton compiler misses within cold_ms",
            architectures=[],
            cells=[],
        )
        start = perf_counter()
        for arch in order:
            try:
                cells, info = _architecture(
                    plan, arch, batch, length, reps, gates, guard, report
                )
                entry["architectures"].append(info)
            except Exception as exc:
                cells = list(_cells(plan.config(arch), batch, length, reps))
                for cell in cells:
                    cell.update(_failure(exc))
            entry["cells"].extend(cells)
        entry["seconds"] = perf_counter() - start
        report(
            "system_shape",
            batch=batch,
            length=length,
            arch_order=order,
            passed=sum(c["status"] == "ok" for c in entry["cells"]),
            cells=len(entry["cells"]),
        )
        on_complete(entry)
