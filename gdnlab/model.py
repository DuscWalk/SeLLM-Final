"""Small pre-norm language models with interchangeable causal token mixers."""

from dataclasses import dataclass
import math

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .ops import chunked, recurrent

ARCHS = ("add", "gated_add", "delta", "gated_delta", "softmax")
LM_ARCHS = ("softmax", "delta", "gated_delta")


@dataclass(frozen=True)
class Config:
    arch: str
    task: str
    width: int
    layers: int
    heads: int
    ffn: int
    vocab: int
    backend: str = "fla"
    bind_init: bool = False

    def __post_init__(self):
        if self.arch not in ARCHS or self.task not in ("recall", "lm"):
            raise ValueError("unknown architecture or task")
        if self.backend not in ("recurrent", "chunked", "fla"):
            raise ValueError("unknown backend")
        if min(
            self.layers, self.width, self.heads, self.ffn, self.vocab
        ) < 1 or self.width % (8 * self.heads):
            raise ValueError("head width must be a multiple of 8")

    @classmethod
    def for_task(cls, task, arch, backend="fla", *, bind_init=True):
        if task == "recall":
            return cls(
                arch,
                task,
                256,
                3,
                4,
                736 if arch == "softmax" else 640,
                512,
                backend,
                bind_init,
            )
        if task == "lm":
            return cls(
                arch,
                task,
                512,
                8,
                8,
                1408 if arch == "softmax" else 1216,
                8192,
                backend,
            )
        raise ValueError("unknown task")


@dataclass
class Cache:
    history: Tensor | None = (
        None  # [B,3W,3] previous projected tokens for the causal FIR
    )
    memory: Tensor | None = None  # [B,H,V,K]
    kv: tuple[Tensor, Tensor] | None = None  # [B,H,T,D] per tensor

    def nbytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (self.history, self.memory, *(self.kv or ()))
            if t is not None
        )


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rope(x, start, dim):
    """Rotate the first dim features of [B,T,H,D] (all pairs for the LM)."""
    pos = torch.arange(start, start + x.size(1), device=x.device, dtype=torch.float32)
    freq = 10000 ** (
        -torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim
    )
    angles = (pos[:, None] * freq)[None, :, None, :]
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    u, v = x[..., :dim].chunk(2, dim=-1)
    return torch.cat((u * c - v * s, v * c + u * s, x[..., dim:]), dim=-1)


class Mixer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.attention = cfg.arch == "softmax"
        self.delta = cfg.arch in ("delta", "gated_delta")
        self.gated = cfg.arch in ("gated_delta", "gated_add")
        d = cfg.width
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.local = not self.attention or cfg.task == "recall"
        if self.local:
            self.conv = nn.Conv1d(3 * d, 3 * d, 4, groups=3 * d, bias=False)
        if not self.attention:
            self.beta = nn.Linear(d, cfg.heads)
            self.gate = nn.Linear(d, d, bias=cfg.task == "recall")
            if self.gated:
                self.forget = nn.Linear(d, cfg.heads)

    def features(self, x, cache):
        b, t, _ = x.shape
        z = self.qkv(x)
        if self.local:
            z = z.transpose(1, 2)
            history = cache.history if cache is not None else None
            z = F.pad(z, (3, 0)) if history is None else torch.cat((history, z), dim=-1)
            if cache is not None:
                # clone even when contiguous: a view could retain the whole prefill.
                cache.history = z[:, :, -3:].clone(
                    memory_format=torch.contiguous_format
                )
            z = F.silu(self.conv(z).transpose(1, 2))
        q, k, v = z.reshape(b, t, 3, self.cfg.heads, -1).unbind(2)
        if self.local:
            q = F.normalize(q.float(), dim=-1, eps=1e-6).to(q.dtype)
            k = F.normalize(k.float(), dim=-1, eps=1e-6).to(k.dtype)
        return q, k, v

    def attend(self, q, k, v, cache):
        past = cache.kv if cache is not None else None
        start = 0 if past is None else past[0].size(-2)
        dim = q.size(-1) // 4 if self.local else q.size(-1)
        q, k = (rope(z, start, dim).transpose(1, 2) for z in (q, k))
        v = v.transpose(1, 2)
        if past is not None:
            if q.size(2) != 1:
                raise ValueError("after prefill pass exactly one new token")
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        if cache is not None:
            cache.kv = (k.contiguous(), v.contiguous())
        # A single decoding query attends the entire cache, not its first token.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=past is None, scale=14.0 if self.local else None
        )
        return y.transpose(1, 2)

    def update(self, x, q, k, v, cache):
        beta = self.beta(x).float().sigmoid()
        g = (
            -F.softplus(self.forget(x).float())
            if self.gated
            else torch.zeros_like(beta)
        )
        state = None if cache is None else cache.memory
        args = (q, k, v, g, beta)
        if self.cfg.backend == "fla":
            if state is not None and q.size(1) == 1:
                from .decode import decode

                y, state = decode(*(t[:, 0] for t in args), state, delta=self.delta)
                y = y.unsqueeze(1)
            else:
                from .backend import fast

                y, state = fast(
                    *args, state, delta=self.delta, return_state=cache is not None
                )
        else:
            op = recurrent if self.cfg.backend == "recurrent" else chunked
            y, state = op(*args, state, delta=self.delta)
        if cache is not None:
            cache.memory = state
        return rms(y).flatten(-2) * F.silu(self.gate(x))

    def forward(self, x, cache=None):
        q, k, v = self.features(x, cache)
        if self.attention:
            y = self.attend(q, k, v, cache).flatten(-2)
        else:
            y = self.update(x, q, k, v, cache)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mix = Mixer(cfg)
        self.up = nn.Linear(cfg.width, 2 * cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.width, bias=False)

    def forward(self, x, cache):
        x = x + self.mix(rms(x), cache)
        gate, value = self.up(rms(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class Network(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))

    @torch.no_grad()
    def initialize(self, seed):
        # Initialize optional forget projections LAST, so all tensors shared by
        # the four recurrent architectures start bitwise identically per seed.
        cfg = self.cfg
        rng = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def init(t, scale=0.02):
            t.normal_(std=scale, generator=rng)

        init(self.embed.weight)
        for i, block in enumerate(self.blocks):
            m = block.mix
            scale = 0.02 / math.sqrt(2 * cfg.layers)
            init(m.qkv.weight)
            init(m.proj.weight, scale)
            init(block.up.weight)
            init(block.down.weight, scale)
            if m.local:
                init(m.conv.weight, 0.3)
                if cfg.bind_init and i == 0:
                    # A trainable one-token shift prior for the synthetic task,
                    # applied identically to the attention and recurrent arms.
                    w = cfg.width
                    m.qkv.weight[w : 2 * w].copy_(m.qkv.weight[:w])
                    taps = m.conv.weight.view(3, w, 4)
                    taps.zero_()
                    taps[0, :, -1] = taps[2, :, -1] = 1.0
                    taps[1, :, -2] = 1.0
                    taps[1, :, -1] = 0.03  # avoid zero-norm keys at the left boundary
            if not m.attention:
                init(m.beta.weight)
                m.beta.bias.zero_()
                init(m.gate.weight)
                if m.gate.bias is not None:
                    m.gate.bias.fill_(1.0)
        for block in self.blocks:
            m = block.mix
            if m.gated:
                init(m.forget.weight)
                if cfg.task == "recall":
                    m.forget.bias.fill_(-6.0)
                else:
                    m.forget.bias.copy_(
                        torch.linspace(-3, -7, cfg.heads, device=m.forget.weight.device)
                    )
        return self

    def forward(self, tokens, queries=None, *, cache=None):
        if cache is not None and (
            self.training or torch.is_grad_enabled() or len(cache) != len(self.blocks)
        ):
            raise ValueError("use eval(), inference_mode and one cache per block")
        x = self.embed(tokens)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache[i])
        if queries is not None:
            # Select only queried key positions, before projecting to vocabulary.
            x = x[:, -(2 * queries - 1) :: 2]
        return F.linear(rms(x), self.embed.weight)


def parameter_count(cfg):
    """Allocate only metadata; does not execute the model or initialize weights."""
    with torch.device("meta"):
        return sum(p.numel() for p in Network(cfg).parameters())
