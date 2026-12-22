"""A transparent single-GPU loop; the per-step logic is testable with stubs."""

from dataclasses import asdict, dataclass, is_dataclass
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .corpus import ShardedCorpus, document_metrics
from .data import TOKENS, Stage, recall_batch
from .evaluate import TEST_DIGEST, dev_grid, evaluate
from .model import ARCHS, LM_ARCHS, RECALL_SCALES, Cache, Config, Network, param_groups
from .recall_v2 import (
    UNKNOWN,
    curriculum_v2,
    curriculum_v2b,
    dev_v2_suite,
    recall_v2_batch,
    recall_v2b_batch,
)
from .verify import verify_network

SEEDS = (17, 29, 43)
PILOT_STEPS = 61
PILOT_STAGE = Stage(512, 32, 16, 8, False)
BR_LM_STEPS = 12_207


@dataclass(frozen=True)
class Plan:
    mode: str
    task: str
    archs: tuple[str, ...]
    seeds: tuple[int, ...]
    steps: int
    lr: float
    init: bool = True
    source: str = ""
    validation_every: int = 256
    scale = None
    ablation = "none"

    def __new__(cls, *args, **kwargs):
        # Legacy request hashes depend on the exact keys of asdict(Plan(...)).
        # Only explicit B-R plans have the two extra dataclass fields.
        if cls is Plan and ("scale" in kwargs or "ablation" in kwargs):
            cls = BRPlan
        return super().__new__(cls)

    def __post_init__(self):
        if self.task not in ("recall", "lm") or self.mode not in (
            "pilot",
            "learn",
            "train",
            "test",
            "diagnose",
            "diversity",
            "patch",
            "factor",
            "boundary",
            "speed",
            "sys_125m",
            "eval_br",
            "eval_recall_v2",
        ):
            raise ValueError("unknown task/mode")
        if self.mode == "sys_125m":
            from .sys_br import ARCHS as SYSTEM_ARCHS, WEIGHT_SEED

            if (
                self.scale != "125m"
                or self.task != "lm"
                or self.ablation != "none"
                or self.source
                or not set(self.archs) <= set(SYSTEM_ARCHS)
                or tuple(self.seeds) != (WEIGHT_SEED,)
                or self.steps != 1
            ):
                raise ValueError("expected the fixed 125M system profile")
        if self.mode == "eval_br" and (
            self.scale != "50m"
            or self.task != "lm"
            or self.ablation != "none"
            or self.steps != BR_LM_STEPS
        ):
            raise ValueError("evaluation requires final B-R 50M LM checkpoints")
        if self.mode == "eval_recall_v2" and (
            self.scale not in RECALL_SCALES
            or self.task != "recall"
            or self.ablation != "none"
            or self.steps != 3072
        ):
            raise ValueError("evaluation requires final B-R recall checkpoints")
        if not self.archs or len(set(self.archs)) != len(self.archs):
            raise ValueError("invalid architecture list")
        if self.scale is None:
            allowed = ARCHS if self.task == "recall" else LM_ARCHS
            if self.ablation != "none" or not set(self.archs) <= set(allowed):
                raise ValueError("invalid legacy architecture or ablation")
            max_steps = 3052 if self.task == "lm" else 4096
        else:
            if any(self.config(arch).task != self.task for arch in self.archs):
                raise ValueError("B-R scale does not match task")
            max_steps = self.total_steps
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or min(self.seeds) < 0
        ):
            raise ValueError("invalid seeds")
        if (
            not 0 < self.steps <= max_steps
            or not 0 < self.lr <= 0.02
            or self.validation_every < 1
        ):
            raise ValueError("invalid hyperparameters")
        if self.mode == "speed" and len(self.seeds) != 1:
            raise ValueError("one speed seed per run")
        if self.mode == "pilot" and self.steps != PILOT_STEPS:
            raise ValueError("pilot: first + 10 warmups + 50 measured")
        if self.mode in ("pilot", "learn") and set(self.seeds).intersection(SEEDS):
            raise ValueError("development and formal seeds must differ")
        if self.mode == "boundary" and (not self.source or self.task != "lm"):
            raise ValueError("boundary replay needs an LM checkpoint")
        if self.mode in ("patch", "factor") and tuple(self.archs) != ("gated_delta",):
            raise ValueError("marker patching requires --archs gated_delta")
        if self.mode in ("test", "diagnose", "diversity", "patch", "factor") and (
            not self.source or self.task != "recall"
        ):
            raise ValueError("paired evaluation needs a recall checkpoint")
        if self.source and (
            Path(self.source).name != self.source or self.source in (".", "..")
        ):
            raise ValueError("only sibling run ids allowed")

    def config(self, arch):
        if self.scale is not None:
            return Config.for_br(self.scale, arch, ablation=self.ablation)
        return Config.for_task(self.task, arch, bind_init=self.init)

    @property
    def total_steps(self):
        if self.scale is None:
            return self.steps
        return BR_LM_STEPS if self.task == "lm" else 3072


@dataclass(frozen=True, kw_only=True)
class BRPlan(Plan):
    scale: str
    ablation: str = "none"


def schedule(step, steps, peak, *, total_steps=None, warmup=None):
    """Zero-based update index; a truncated run uses the parent LR timeline."""
    total = steps if total_steps is None else total_steps
    if not 0 <= step < steps <= total:
        raise ValueError("step outside schedule")
    if warmup is None:
        warmup = max(1, min(100, round(0.06 * total)))
    if not 1 <= warmup <= total:
        raise ValueError("invalid warmup")
    if step < warmup:
        return peak * (step + 1) / warmup
    phase = (step - warmup + 1) / (total - warmup)
    return peak * (0.55 + 0.45 * math.cos(math.pi * phase))


def batch(plan, seed, i, stories):
    if plan.task == "lm":
        return stories.batch(i)
    if plan.scale in RECALL_SCALES:
        make_batch = recall_v2b_batch if plan.scale == "recall_v2b" else recall_v2_batch
        return make_batch(seed, i + 1, tokens=TOKENS, pilot=plan.mode == "pilot")
    # Overfit one fixed batch; timing includes data construction and transfer.
    if plan.mode == "pilot":
        return recall_batch(seed, 0, PILOT_STAGE)
    return recall_batch(seed, i)


def to_device(x, device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


def update(model, opt, lr, x, y, task):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    recall = task == "recall"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = model(x, queries=y.size(1) if recall else None)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    acc = (logits.detach().argmax(-1) == y).float().mean() if recall else None
    loss, norm = loss.item(), norm.item()
    if not math.isfinite(loss) or not math.isfinite(norm):
        raise ArithmeticError(f"nonfinite update: loss {loss}, norm {norm}")
    return loss, norm, acc.item() if recall else None


def update_recall_v2(model, opt, lr, batches):
    """Accumulate sums / total queries, freeing each microbatch graph in turn."""
    device = next(model.parameters()).device
    total = sum(y.size for _, y, _ in batches)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = correct = 0
    for inputs, labels, _ in batches:
        x, y = to_device(inputs, device), to_device(labels, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = model(x, queries=y.size(1))
            part = (
                F.cross_entropy(
                    logits.flatten(0, 1).float(), y.flatten(), reduction="sum"
                )
                / total
            )
        part.backward()
        loss = loss + part.detach()
        correct = correct + (logits.detach().argmax(-1) == y).sum()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite recall_v2 loss")
    opt.step()
    return loss.item(), norm.item(), correct.item() / total


@torch.inference_mode()
def validate_recall_v2(model, max_length, guard):
    start = perf_counter()
    model.eval()
    device = next(model.parameters()).device
    scores = {}
    try:
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            for data in dev_v2_suite(max_length=max_length):
                stats = scores.setdefault(data.length, {"false_unknown": 0.0})
                predictions = []
                for i in range(0, len(data.x), 16):
                    guard()
                    logits = model(to_device(data.x[i : i + 16], device), queries=1)
                    predictions.append(logits[:, 0].argmax(-1).cpu().numpy())
                pred = np.concatenate(predictions)
                stats[data.kind] = float(np.mean(pred == data.y))
                if data.kind in ("ordinary", "rewrite"):
                    stats["false_unknown"] += float(np.mean(pred == UNKNOWN)) / 2
        for stats in scores.values():
            stats["reset_new"] = (stats["single_new"] + stats["repeat_new"]) / 2
        return dict(lengths=scores, seconds=perf_counter() - start)
    finally:
        model.train()


def memory():
    return dict(
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )


def times(seconds, items):
    return {
        "steps": len(seconds),
        "median_ms": float(np.median(seconds) * 1000),
        "p95_ms": float(np.percentile(seconds, 95) * 1000),
        "seconds": sum(seconds),
        "tokens_s": items * len(seconds) / sum(seconds),
    }


@torch.inference_mode()
def validate(model, stories, *, limit=None, formal=False, guard=None):
    model.eval()
    start = perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if model.cfg.task == "lm":
            nll = tokens = 0
            br = isinstance(stories, ShardedCorpus)
            for x, y, n in stories.validation(limit):
                if guard is not None:
                    guard()
                scores = model(to_device(x, "cuda"))
                value = F.cross_entropy(
                    scores.flatten(0, 1).float(),
                    to_device(y, "cuda").flatten(),
                    reduction="none" if br else "sum",
                )
                nll += value.double().sum().item() if br else value.item()
                tokens += n
            outcome = dict(nll=nll / tokens, tokens=tokens, ppl=math.exp(nll / tokens))
            if br and limit is None:
                outcome = document_metrics(
                    nll, tokens, stories.manifest["splits"]["dev"]["utf8_bytes"]
                )
        else:

            def predict(x):
                return model(to_device(x, "cuda"), queries=1)[:, 0].argmax(-1).tolist()

            grid = None if formal else dev_grid(64 if limit is None else limit)
            outcome = evaluate(predict, split="test" if formal else "dev", grid=grid)
            if formal and outcome["sha256"] != TEST_DIGEST:
                raise ValueError("unexpected frozen test manifest")
            if not formal:
                for row in outcome["conditions"]:
                    del row["answers"]
    outcome["seconds"] = perf_counter() - start
    model.train()
    return outcome


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    tmp.replace(path)


def digest_file(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_weights(model, path, seed, steps):
    state = {
        "cfg": asdict(model.cfg),
        "seed": seed,
        "steps": steps,
        "weights": model.state_dict(),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return digest_file(path)


def restore_model(path, cfg, seed, steps):
    ckpt = torch.load(path, map_location="cuda", weights_only=True)
    # Checkpoints predating B-R omit the new fields; apply their legacy defaults.
    if (Config(**ckpt["cfg"]), ckpt["seed"], ckpt["steps"]) != (cfg, seed, steps):
        raise ValueError("checkpoint does not match plan")
    model = Network(cfg).cuda()
    model.load_state_dict(ckpt["weights"])
    return model


def _checkpoint_cfg(model, cfg):
    if cfg is None:
        cfg = model.cfg
    return asdict(cfg) if is_dataclass(cfg) else cfg


def save_checkpoint(
    path,
    model,
    optimizer,
    *,
    cfg=None,
    seed,
    step,
    total_steps,
    data_cursor,
    stream_digest,
    keep=2,
    progress=None,
):
    """Publish an update-boundary snapshot, optionally retaining the previous one."""
    if keep not in (1, 2) or not 0 <= step <= total_steps or data_cursor < 0:
        raise ValueError("invalid retention or checkpoint position")
    path = Path(path)
    previous = path.with_name(f"{path.stem}.prev{path.suffix}")
    cuda = any(p.is_cuda for p in model.parameters())
    state = dict(
        cfg=_checkpoint_cfg(model, cfg),
        seed=seed,
        step=step,
        total_steps=total_steps,
        data_cursor=data_cursor,
        stream_digest=stream_digest,
        model_state=model.state_dict(),
        optimizer_state=optimizer.state_dict(),
        torch_rng_state=torch.get_rng_state(),
        cuda_rng_state=torch.cuda.get_rng_state_all() if cuda else None,
        progress=progress,
    )
    # Same filesystem for both renames. Do not move the live file out of the
    # way: even an interrupted rotation must leave a loadable current path.
    with TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp) / "new.pt"
        torch.save(state, new)
        if keep == 2 and path.exists():
            old = Path(tmp) / "old.pt"
            try:
                old.hardlink_to(path)
            except OSError:  # Filesystems without hard links.
                copyfile(path, old)
            old.replace(previous)
        new.replace(path)
        if keep == 1:
            previous.unlink(missing_ok=True)
    return path


def load_checkpoint(path, model, optimizer, *, cfg=None, seed=None, total_steps=None):
    """Restore after constructing model and optimizer; return next-batch metadata."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Resume pre-amendment checkpoints with the same defaults as restore_model.
    if isinstance(cfg if cfg is not None else model.cfg, Config):
        state["cfg"].setdefault("gate_bias", False)
        state["cfg"].setdefault("long_horizon_decay", False)
    if (
        state["cfg"] != _checkpoint_cfg(model, cfg)
        or (seed is not None and seed != state["seed"])
        or (total_steps is not None and total_steps != state["total_steps"])
        or not 0 <= state["step"] <= state["total_steps"]
        or state["data_cursor"] < 0
    ):
        raise ValueError("checkpoint does not match plan")
    cuda_rng = state.pop("cuda_rng_state")
    if any(p.is_cuda for p in model.parameters()) != (cuda_rng is not None) or (
        cuda_rng is not None and len(cuda_rng) != torch.cuda.device_count()
    ):
        raise ValueError("checkpoint RNG devices do not match")
    model.load_state_dict(state.pop("model_state"))
    optimizer.load_state_dict(state.pop("optimizer_state"))
    torch.set_rng_state(state.pop("torch_rng_state"))
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    return state


def advance_digest(previous, x, y):
    """B-R hash chain: the saved digest alone suffices to continue the stream."""
    h = sha256(bytes.fromhex(previous))
    h.update(np.ascontiguousarray(x, dtype="<u2"))
    h.update(np.ascontiguousarray(y, dtype="<u2"))
    return h.hexdigest()


def _dev_due(plan, arch, seed, step):
    if plan.scale in RECALL_SCALES:
        return plan.mode != "pilot" and step % 128 == 0
    if plan.mode == "pilot" or step == plan.steps:
        return False
    if plan.scale and plan.task == "lm":
        return step in (1221, 3052, 6104, 9155) or (
            step == 2441 and arch == "gated_delta" and seed == 1101
        )
    return step % plan.validation_every == 0


def _parameter_snapshot(model):
    # Slice the contiguous parameter before copying; never clone a GPU tensor.
    return {
        name: p.detach().view(-1)[:256].to("cpu", copy=True).float()
        for name, p in model.named_parameters()
    }


def _parameter_updates(model, before):
    after = _parameter_snapshot(model)
    deltas = [(after[name] - x).abs().max().item() for name, x in before.items()]
    changed = sum(delta > 0 for delta in deltas)
    return dict(
        updated=changed > 0,
        changed_tensors=changed,
        total_tensors=len(deltas),
        max_param_delta=max(deltas, default=0.0),
    )


def probe_recall_v2_shapes(model, opt, plan, seed, guard):
    rates, warmups, means = {}, {}, {}
    amended = plan.scale == "recall_v2b"
    steps = (1, 257, 513, 769, 1282) if amended else (1, 65, 161, 321, 769)
    make_batch = recall_v2b_batch if amended else recall_v2_batch
    for length, step in zip((64, 128, 256, 512, 1024), steps):
        times_s = []
        lr = schedule(
            step - 1, plan.total_steps, plan.lr, warmup=64 if amended else None
        )
        for _ in range(5):
            guard()
            torch.cuda.synchronize()
            start = perf_counter()
            # Use the curriculum, not the fixed 2048-token pilot override.
            batches = make_batch(seed, step, tokens=TOKENS)
            update_recall_v2(model, opt, lr, batches)
            torch.cuda.synchronize()
            times_s.append(perf_counter() - start)
        elapsed = sum(times_s[1:])
        rates[str(length)] = 4 * TOKENS / elapsed
        warmups[str(length)] = times_s[0]
        means[str(length)] = 1000 * elapsed / 4
    return dict(shape_rates=rates, shape_warmup_seconds=warmups, shape_mean_ms=means)


def _clone_caches(caches):
    return [
        Cache(
            history=c.history.clone() if c.history is not None else None,
            memory=c.memory.clone() if c.memory is not None else None,
            kv=tuple(x.clone() for x in c.kv) if c.kv is not None else None,
            position=c.position,
        )
        for c in caches
    ]


def _endpoint_times(ms):
    return dict(first_ms=ms[0], median_ms=float(np.median(ms[1:])), max_ms=max(ms[1:]))


def _system_cell(model, batch_size, length, guard):
    # Restart per cell so even a failed allocation cannot shift subsequent inputs.
    rng = torch.Generator(device="cuda").manual_seed(8102)
    tokens = torch.randint(
        model.cfg.vocab, (batch_size, length + 128), device="cuda", generator=rng
    )
    prefix = tokens[:, :length].contiguous()
    steps = tokens[:, length:].split(1, dim=1)
    ms = []
    for _ in range(4):
        guard()
        snap = [Cache() for _ in range(model.cfg.layers)]
        torch.cuda.synchronize()
        start = perf_counter()
        model(prefix, cache=snap, last_only=True)
        torch.cuda.synchronize()
        ms.append(1000 * (perf_counter() - start))
    prefill = dict(
        **_endpoint_times(ms),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        logical_cache_bytes=sum(c.nbytes() for c in snap),
    )
    result = dict(prefill=prefill)
    for count, repeats in ((1, 5), (128, 2)):
        ms = []
        decode = steps[:count]
        for _ in range(1 + repeats):
            guard()
            caches = _clone_caches(snap)
            torch.cuda.synchronize()
            start = perf_counter()
            for token in decode:
                model(token, cache=caches, last_only=True)
            torch.cuda.synchronize()
            ms.append(1000 * (perf_counter() - start))
            del caches
        result[f"decode_{count}"] = _endpoint_times(ms)
    return result


@torch.inference_mode()
def probe_125m_system(model, guard, report, stem):
    model.eval()
    cells = []
    for batch_size, length in ((1, 2048), (1, 32768), (8, 2048), (8, 32768)):
        guard()
        cell = dict(batch=batch_size, length=length, status="ok")
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cell.update(_system_cell(model, batch_size, length, guard))
        except torch.cuda.OutOfMemoryError:
            cell["status"] = "oom"
        # The cell's stack (including any OOM traceback) has released the caches.
        cell.update(
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
        cells.append(cell)
        if cell["status"] == "oom":
            gc.collect()
        torch.cuda.empty_cache()
    report("system_pilot", model=stem, cells=cells)
    return cells


def fit(
    plan,
    arch,
    seed,
    out,
    stories,
    report,
    guard,
    *,
    resume_from=None,
    checkpoint_every=None,
):
    """One full training run. All steps, including non-measured ones, are recorded."""
    start = perf_counter()
    br = plan.scale is not None
    v2 = plan.scale in RECALL_SCALES
    amended = plan.scale == "recall_v2b"
    curriculum = curriculum_v2b if amended else curriculum_v2
    resumable = br and plan.mode == "train"
    if (resume_from is not None or checkpoint_every is not None) and not resumable:
        raise ValueError("resume checkpoints are for B-R training, not probes")
    if checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError("checkpoint interval must be positive")
    cfg = plan.config(arch)
    stem = (
        f"{arch}-{plan.ablation}-{seed}"
        if plan.ablation != "none"
        else f"{arch}-{seed}"
    )
    model = Network(cfg).cuda().initialize(seed)
    nparams = sum(p.numel() for p in model.parameters())
    report("start", cfg=asdict(cfg), seed=seed, parameters=nparams)
    if plan.mode == "pilot":
        verify_network(model, report)
    opt = torch.optim.AdamW(
        param_groups(model) if br else model.parameters(),
        lr=plan.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=True,
    )
    timing = []
    norms = []
    supervised = 0
    stream = sha256()
    stream_digest = ""
    first = cursor = 0
    prior_seconds = 0.0
    pilot = br and plan.mode == "pilot"
    probe = {}
    if pilot:
        before = _parameter_snapshot(model)
        probe["all_finite"] = True
        if v2:
            probe["reset_cell_totals"] = [0] * 4
    log_path = out / f"{stem}.jsonl"
    if resume_from is not None:
        saved = load_checkpoint(
            resume_from, model, opt, seed=seed, total_steps=plan.total_steps
        )
        first, cursor = saved["step"], saved["data_cursor"]
        progress = saved["progress"]
        if (
            cursor != first
            or first >= plan.steps
            or not progress
            or len(progress["timing"]) != first
            or progress["peak"] != plan.lr
        ):
            raise ValueError("inconsistent training progress")
        timing = progress["timing"]
        if v2:
            norms = progress["norms"]
            if len(norms) != first % 128:
                raise ValueError("inconsistent dev monitoring window")
        supervised = progress["targets"]
        prior_seconds = progress["seconds"]
        stream_digest = saved["stream_digest"]
        log_path = out / f"{stem}.from-{first}.jsonl"
        report("resume", model=stem, step=first, stream_digest=stream_digest)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    warmup_mem = {}
    with log_path.open("x", buffering=1) as log:
        for i in range(first, plan.steps):
            guard()
            if i == 11:
                if br:
                    warmup_mem = memory()
                torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            data = batch(plan, seed, cursor, stories)
            batches = data if v2 else [(*data, None)]
            if sum(x.size for x, _, _ in batches) != TOKENS:
                raise AssertionError("effective token budget changed")
            for x, y, _ in batches:
                if br:
                    stream_digest = advance_digest(stream_digest, x, y)
                else:
                    stream.update(np.ascontiguousarray(x, dtype="<u2"))
                    stream.update(np.ascontiguousarray(y, dtype="<u2"))
            targets = sum(y.size for _, y, _ in batches)
            supervised += targets
            lr = schedule(
                i,
                plan.steps,
                plan.lr,
                total_steps=plan.total_steps,
                warmup=64 if amended else None,
            )
            if v2:
                loss, norm, acc = update_recall_v2(model, opt, lr, batches)
                norms.append(norm)
            else:
                x, y = data
                loss, norm, acc = update(
                    model,
                    opt,
                    lr,
                    to_device(x, "cuda"),
                    to_device(y, "cuda"),
                    plan.task,
                )
            cursor += 1
            torch.cuda.synchronize()
            timing.append(perf_counter() - tick)
            if i == first and cfg.arch == "hybrid_h1":
                report(
                    "swa",
                    model=stem,
                    window=cfg.swa_window,
                    backends=[
                        b.mix.swa_backend for b in model.blocks if b.mix.attention
                    ],
                )
            extra = (
                dict(clipped=norm > 1.0, stream_digest=stream_digest, **memory())
                if br
                else {}
            )
            if v2:
                extra["keys"] = batches[0].meta[0].keys
                extra["reset_targets"] = np.bincount(
                    [c for b in batches for row in b.meta for c in row.cells],
                    minlength=4,
                ).tolist()
            if pilot:
                if i == 0:
                    probe["first_loss"] = float(loss)
                probe["all_finite"] &= math.isfinite(loss) and math.isfinite(norm)
                if v2:
                    for cell, count in enumerate(extra["reset_targets"]):
                        probe["reset_cell_totals"][cell] += count
            log.write(
                json.dumps(
                    dict(
                        step=i + 1,
                        loss=loss,
                        grad_norm=norm,
                        accuracy=acc,
                        lr=lr,
                        seconds=timing[-1],
                        targets=targets,
                        length=batches[0][0].shape[1],
                        **extra,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            if i == 0:
                report(
                    "first",
                    model=stem,
                    seconds=timing[0],
                    loss=loss,
                    accuracy=acc,
                    **memory(),
                )
            if (i + 1) % 100 == 0:
                report(
                    "progress",
                    model=stem,
                    step=i + 1,
                    loss=loss,
                    accuracy=acc,
                    tps=TOKENS * 100 / sum(timing[-100:]),
                )
            dev = _dev_due(plan, arch, seed, i + 1)
            if dev:
                if v2:
                    longest = max(curriculum(s).length for s in range(1, i + 2))
                    val = validate_recall_v2(model, longest, guard)
                    val.update(
                        clip_rate=sum(n > 1 for n in norms) / 128,
                        norm_p50_p95_p99=np.percentile(norms, [50, 95, 99]).tolist(),
                        nonfinite=int(np.sum(~np.isfinite(norms))),
                    )
                    norms.clear()
                else:
                    limit = None if br else (4 * TOKENS if plan.task == "lm" else 64)
                    val = (
                        validate(model, stories, guard=guard)
                        if br
                        else validate(model, stories, limit=limit)
                    )
                report("dev", model=stem, step=i + 1, metrics=val)
            if resumable and (
                dev or (checkpoint_every and (i + 1) % checkpoint_every == 0)
            ):
                save_checkpoint(
                    out / f"{stem}.resume.pt",
                    model,
                    opt,
                    seed=seed,
                    step=i + 1,
                    total_steps=plan.total_steps,
                    data_cursor=cursor,
                    stream_digest=stream_digest,
                    progress=dict(
                        peak=plan.lr,
                        timing=timing,
                        norms=norms,
                        targets=supervised,
                        seconds=prior_seconds + perf_counter() - start,
                    ),
                )
    train_mem = memory()
    if pilot:
        probe.update(_parameter_updates(model, before))
        if plan.scale == "125m":
            opt.zero_grad(set_to_none=True)
            del opt
            gc.collect()
            torch.cuda.empty_cache()
            probe["system_pilot"] = probe_125m_system(model, guard, report, stem)
        else:
            guard()
            with TemporaryDirectory(dir="/tmp") as tmp:
                tick = perf_counter()
                save_weights(model, Path(tmp) / "weights.pt", seed, plan.steps)
                probe["save_weights_seconds"] = perf_counter() - tick
                guard()
                tick = perf_counter()
                save_checkpoint(
                    Path(tmp) / "resume.pt",
                    model,
                    opt,
                    seed=seed,
                    step=plan.steps,
                    total_steps=plan.total_steps,
                    data_cursor=cursor,
                    stream_digest=stream_digest,
                )
                probe["save_checkpoint_seconds"] = perf_counter() - tick
            guard()
            if v2:
                metrics = validate_recall_v2(model, max_length=2048, guard=guard)
                probe["dev_metrics"] = metrics
            else:
                metrics = validate(model, stories, limit=4 * TOKENS, guard=guard)
                probe["dev_tokens"] = metrics["tokens"]
            probe["dev_seconds"] = metrics["seconds"]
            report("dev", model=stem, step=plan.steps, metrics=metrics)
            # Auxiliary updates must not affect the step-61 proof, saves or dev.
            if v2:
                probe.update(probe_recall_v2_shapes(model, opt, plan, seed, guard))
    elif not v2:
        metrics = validate(
            model,
            stories,
            limit=(2 * TOKENS if plan.task == "lm" else 32)
            if plan.mode == "pilot"
            else None,
            **({"guard": guard} if br else {}),
        )
        report("dev", model=stem, step=plan.steps, metrics=metrics)
    digest = None
    if plan.mode != "pilot":
        digest = save_weights(model, out / f"{stem}.pt", seed, plan.steps)
    if br:
        train_mem = {
            **{f"steady_{k}": v for k, v in train_mem.items()},
            **{
                k: max(
                    v,
                    warmup_mem.get(k, 0),
                    train_mem[k],
                    *(cell[f"peak_{k}"] for cell in probe.get("system_pilot", ())),
                )
                for k, v in memory().items()
            },
        }
    elapsed = prior_seconds + perf_counter() - start
    result = dict(
        model=stem,
        parameters=nparams,
        weight_sha256=digest,
        data_sha256=stream_digest if br else stream.hexdigest(),
        train_tokens=plan.steps * TOKENS,
        targets=supervised,
        train_seconds=sum(timing),
        total_seconds=elapsed,
        end_to_end_tokens_s=plan.steps * TOKENS / elapsed,
        steady=times(timing[11:] or timing, TOKENS),
        final_loss=loss,
        final_accuracy=acc,
        **train_mem,
        **probe,
    )
    if pilot:
        # Exactly 50 measured updates; §8.2 uses nearest rank, not interpolation.
        result["steady"]["p95_ms"] = sorted(timing[11:])[47] * 1000
    report("complete", **result)
    return result


def test_checkpoint(plan, arch, seed, out, report):
    start = perf_counter()
    stem = f"{arch}-{seed}"
    path = out.parent / plan.source / f"{stem}.pt"
    model = restore_model(path, plan.config(arch), seed, plan.steps)
    metrics = validate(model, None, formal=True)
    write_json(out / f"{stem}-test.json", metrics)
    result = dict(
        model=stem,
        weight_sha256=digest_file(path),
        test_sha256=metrics["sha256"],
        total_seconds=perf_counter() - start,
        primary=metrics["conditions"][0]["metrics"],
    )
    report("evaluated", **result)
    return result
