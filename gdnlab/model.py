"""Small pre-norm language models with interchangeable causal token mixers."""

from dataclasses import dataclass, replace
from hashlib import sha256
import math
import warnings

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .ops import chunked, recurrent

# The first two tuples are also the default lists in archived CLI requests.
ARCHS = ("add", "gated_add", "delta", "gated_delta", "softmax")
LM_ARCHS = ("softmax", "delta", "gated_delta")
BR_LM_ARCHS = ("softmax", "delta", "gated_add", "gated_delta", "hybrid_h1")
RECALL_SCALES = ("recall_v2", "recall_v2b")
BR_SIZES = {  # layers, width, heads, vocabulary, recurrent FFN, attention FFN
    "50m": (10, 512, 4, 32000, 1328, 1504),
    "125m": (12, 768, 6, 32000, 2352, 2608),
    "recall_v2": (3, 256, 4, 512, 640, 736),
    "recall_v2b": (3, 256, 4, 512, 640, 736),
}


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
    ffn_attn: int | None = None
    alpha_mode: str = "simple"
    use_conv: bool = True
    use_output_gate: bool = True
    qk_norm: str = "l2"
    swa_window: int | None = None
    standard_softmax: bool = False
    layer_init_stream: bool = False
    gate_bias: bool = False
    long_horizon_decay: bool = False

    def __post_init__(self):
        if self.arch not in ARCHS + ("hybrid_h1",) or self.task not in ("recall", "lm"):
            raise ValueError("unknown architecture or task")
        if self.alpha_mode not in ("simple", "mamba2") or self.qk_norm not in (
            "l1",
            "l2",
        ):
            raise ValueError("unknown decay or Q/K normalization")
        if self.swa_window is not None and self.swa_window < 1:
            raise ValueError("SWA window must be positive")
        if self.arch == "hybrid_h1" and (
            self.task != "lm"
            or not self.ffn_attn
            or self.ffn_attn < 1
            or self.swa_window is None
        ):
            raise ValueError("H1 needs an LM, attention FFN and SWA window")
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

    @classmethod
    def for_br(cls, scale, arch, *, backend="fla", ablation="none"):
        recall = scale in RECALL_SCALES
        if scale not in BR_SIZES or arch not in (ARCHS if recall else BR_LM_ARCHS):
            raise ValueError("unknown B-R scale or architecture")
        if ablation != "none" and (
            arch != "gated_delta" or ablation not in ("no_conv", "no_gate", "l1_norm")
        ):
            raise ValueError("expected a single GDN ablation")
        layers, width, heads, vocab, f_r, f_s = BR_SIZES[scale]
        hybrid = arch == "hybrid_h1"
        return cls(
            arch=arch,
            task="recall" if recall else "lm",
            width=width,
            layers=layers,
            heads=heads,
            ffn=f_s if arch == "softmax" else f_r,
            vocab=vocab,
            backend=backend,
            ffn_attn=f_s if hybrid else None,
            alpha_mode="mamba2",
            use_conv=ablation != "no_conv",
            use_output_gate=ablation != "no_gate",
            qk_norm="l1" if ablation == "l1_norm" else "l2",
            swa_window=1024 if hybrid else None,
            standard_softmax=recall,
            layer_init_stream=True,
            gate_bias=scale == "recall_v2b",
            long_horizon_decay=scale == "recall_v2b",
        )

    def for_layer(self, i):
        if self.arch != "hybrid_h1":
            return self
        if i % 2 == 0:
            return replace(self, arch="gated_delta", swa_window=None)
        return replace(self, arch="softmax", ffn=self.ffn_attn)


@dataclass
class Cache:
    history: Tensor | None = (
        None  # [B,3W,3] previous projected tokens for the causal FIR
    )
    memory: Tensor | None = None  # [B,H,V,K]
    kv: tuple[Tensor, Tensor] | None = None  # [B,H,T,D] per tensor
    position: int = 0  # Absolute index of the next query, independent of KV eviction.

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


def swa_reference(q, k, v, window):
    """Causal sliding window on [B,T,H,D], including the current token."""
    pos = torch.arange(q.size(1), device=q.device)
    distance = pos[:, None] - pos[None, :]
    mask = (distance >= 0) & (distance < window)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    )
    return y.transpose(1, 2)


def _swa_varlen(q, k, v, window):
    from torch.nn.attention.varlen import varlen_attn

    b, t = q.shape[:2]
    cu = torch.arange(b + 1, device=q.device, dtype=torch.int32) * t
    y = varlen_attn(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cu,
        cu,
        t,
        t,
        window_size=(window - 1, 0),
    )
    return y.unflatten(0, (b, t))


def _normalize(x, mode):
    z = x.float()
    if mode == "l1":
        return (z / z.abs().sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)
    return F.normalize(z, dim=-1, eps=1e-6).to(x.dtype)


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
        legacy_recall = cfg.task == "recall" and not cfg.standard_softmax
        self.local = not self.attention or legacy_recall
        self.swa_backend = None
        if self.local and cfg.use_conv:
            self.conv = nn.Conv1d(3 * d, 3 * d, 4, groups=3 * d, bias=False)
        if not self.attention:
            self.beta = nn.Linear(d, cfg.heads)
            if cfg.use_output_gate:
                bias = cfg.gate_bias if cfg.layer_init_stream else legacy_recall
                self.gate = nn.Linear(d, d, bias=bias)
            if self.gated:
                self.forget = nn.Linear(d, cfg.heads, bias=cfg.alpha_mode == "simple")
                if cfg.alpha_mode == "mamba2":
                    self.a_log = nn.Parameter(
                        torch.empty(cfg.heads, dtype=torch.float32)
                    )
                    self.dt_bias = nn.Parameter(
                        torch.empty(cfg.heads, dtype=torch.float32)
                    )
                    self.reset_decay()

    @torch.no_grad()
    def reset_decay(self, a_rng=None, dt_rng=None):
        long = self.cfg.long_horizon_decay
        a_bounds = (0.5, 2.0) if long else (1, 16)
        lo, hi = (1e-4, 1e-2) if long else (1e-3, 1e-1)
        self.a_log.uniform_(*a_bounds, generator=a_rng).log_()
        dt = self.dt_bias.uniform_(math.log(lo), math.log(hi), generator=dt_rng)
        dt.exp_().clamp_(min=1e-4)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def features(self, x, cache):
        b, t, _ = x.shape
        z = self.qkv(x)
        if self.local and self.cfg.use_conv:
            z = z.transpose(1, 2)
            history = cache.history if cache is not None else None
            z = F.pad(z, (3, 0)) if history is None else torch.cat((history, z), dim=-1)
            if cache is not None:
                # clone even when contiguous: a view could retain the whole prefill.
                cache.history = z[:, :, -3:].clone(
                    memory_format=torch.contiguous_format
                )
            z = self.conv(z).transpose(1, 2)
        if self.local:
            z = F.silu(z)
        q, k, v = z.reshape(b, t, 3, self.cfg.heads, -1).unbind(2)
        if self.local:
            q, k = (_normalize(z, self.cfg.qk_norm) for z in (q, k))
        return q, k, v

    def _swa(self, q, k, v, window):
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            try:
                y = _swa_varlen(q, k, v, window)
            except (ImportError, NotImplementedError) as exc:
                warnings.warn(f"varlen_attn unavailable, using masked SDPA: {exc}")
            else:
                self.swa_backend = "varlen_attn"
                return y
        self.swa_backend = "masked_sdpa"
        return swa_reference(q, k, v, window)

    def attend(self, q, k, v, cache):
        past = cache.kv if cache is not None else None
        start = cache.position if cache is not None else 0
        window = self.cfg.swa_window
        dim = q.size(-1) // 4 if self.local else q.size(-1)
        q, k = (rope(z, start, dim) for z in (q, k))
        if window is not None and past is None:
            # Use the entire prefill for attention, *then* evict from the cache.
            y = self._swa(q, k, v, window)
            if cache is None:
                return y
            k, v = (
                z[:, -window:]
                .transpose(1, 2)
                .clone(memory_format=torch.contiguous_format)
                for z in (k, v)
            )
        else:
            k, v = k.transpose(1, 2), v.transpose(1, 2)
            if past is not None:
                if q.size(1) != 1:
                    raise ValueError("after prefill pass exactly one new token")
                # Evict before concatenation so that even the new allocation
                # contains at most W tokens (W=1 keeps no past tokens).
                skip = 0 if window is None else max(0, past[0].size(2) + 1 - window)
                k = torch.cat((past[0][:, :, skip:], k), dim=2)
                v = torch.cat((past[1][:, :, skip:], v), dim=2)
            # A single decoding query attends the entire retained KV, including itself.
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k,
                v,
                is_causal=past is None,
                scale=14.0 if self.local else None,
            ).transpose(1, 2)
        if cache is not None:
            cache.kv = (k.contiguous(), v.contiguous())
            cache.position = start + q.size(1)
        return y

    def log_alpha(self, x):
        a = self.forget(x).float()
        if self.cfg.alpha_mode == "mamba2":
            return -self.a_log.float().exp() * F.softplus(a + self.dt_bias.float())
        return -F.softplus(a)

    def update(self, x, q, k, v, cache):
        beta = self.beta(x).float().sigmoid()
        g = self.log_alpha(x) if self.gated else torch.zeros_like(beta)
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
        y = rms(y).flatten(-2)
        return y * F.silu(self.gate(x)) if self.cfg.use_output_gate else y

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
        self.blocks = nn.ModuleList(Block(cfg.for_layer(i)) for i in range(cfg.layers))

    @torch.no_grad()
    def initialize(self, seed):
        cfg = self.cfg
        device = self.embed.weight.device
        if device.type == "meta":
            return self
        rng = torch.Generator(device=device).manual_seed(seed)

        def stream(layer, name):
            # Keep the old single stream and its draw order for historical runs.
            if not cfg.layer_init_stream:
                return rng
            key = sha256(f"{seed}:{layer}:{name}".encode()).digest()[:8]
            return torch.Generator(device=device).manual_seed(
                int.from_bytes(key, "little")
            )

        def init(t, layer, name, scale=0.02):
            t.normal_(std=scale, generator=stream(layer, name))

        init(self.embed.weight, -1, "embed.weight")
        scale = 0.02 / math.sqrt(2 * cfg.layers)
        for i, block in enumerate(self.blocks):
            m = block.mix
            init(m.qkv.weight, i, "mix.qkv.weight")
            init(m.proj.weight, i, "mix.proj.weight", scale)
            init(block.up.weight, i, "up.weight")
            init(block.down.weight, i, "down.weight", scale)
            if m.local and cfg.use_conv:
                init(m.conv.weight, i, "mix.conv.weight", 0.3)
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
                init(m.beta.weight, i, "mix.beta.weight")
                m.beta.bias.zero_()
                if cfg.use_output_gate:
                    init(m.gate.weight, i, "mix.gate.weight")
                    if m.gate.bias is not None:
                        m.gate.bias.fill_(1.0)
        # Optional decay parameters come last, never subject to generic bias init.
        for i, block in enumerate(self.blocks):
            m = block.mix
            if m.gated:
                init(m.forget.weight, i, "mix.forget.weight")
                if cfg.alpha_mode == "mamba2":
                    m.reset_decay(stream(i, "mix.a_log"), stream(i, "mix.dt_bias"))
                elif cfg.task == "recall":
                    m.forget.bias.fill_(-6.0)
                else:
                    m.forget.bias.copy_(
                        torch.linspace(-3, -7, cfg.heads, device=m.forget.weight.device)
                    )
        return self

    def hidden(self, tokens, *, cache=None):
        """Residual stream before the final RMS normalization and tied head."""
        if cache is not None and (
            self.training or torch.is_grad_enabled() or len(cache) != len(self.blocks)
        ):
            raise ValueError("use eval(), inference_mode and one cache per block")
        x = self.embed(tokens)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache[i])
        return x

    def forward(
        self, tokens, queries=None, *, cache=None, last_only=False, tail_tokens=None
    ):
        if queries is not None and (last_only or tail_tokens is not None):
            raise ValueError("cannot combine queries and last_only or tail_tokens")
        if last_only:
            if tail_tokens not in (None, 1):
                raise ValueError("last_only requires a single tail token")
            tail_tokens = 1
        if tail_tokens is not None and (
            type(tail_tokens) is not int or not 1 <= tail_tokens <= tokens.size(1)
        ):
            raise ValueError("invalid tail_tokens")
        x = self.hidden(tokens, cache=cache)
        if queries is not None:
            # Select only queried key positions, before projecting to vocabulary.
            x = x[:, -(2 * queries - 1) :: 2]
        elif tail_tokens is not None:
            x = x[:, -tail_tokens:]
        return F.linear(rms(x), self.embed.weight)


def parameter_count(cfg):
    """Allocate only metadata; does not execute the model or initialize weights."""
    with torch.device("meta"):
        return sum(p.numel() for p in Network(cfg).parameters())


def param_groups(model, weight_decay=0.1):
    """AdamW groups over unique parameters, including the tied embedding once."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        group = no_decay if leaf in ("a_log", "dt_bias", "bias") else decay
        group.append(param)
    ids, exempt = set(map(id, decay)), set(map(id, no_decay))
    assert len(ids) == len(decay) and len(exempt) == len(no_decay)
    assert ids.isdisjoint(exempt)
    assert ids | exempt == set(map(id, model.parameters()))
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
