"""A transparent single-GPU loop; the per-step logic is testable with stubs."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .data import TOKENS, Stage, recall_batch
from .evaluate import TEST_DIGEST, dev_grid, evaluate
from .model import ARCHS, LM_ARCHS, Config, Network
from .verify import verify_network

SEEDS = (17, 29, 43)
PILOT_STEPS = 61
PILOT_STAGE = Stage(512, 32, 16, 8, False)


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

    def __post_init__(self):
        allowed = ARCHS if self.task == "recall" else LM_ARCHS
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
        ):
            raise ValueError("unknown task/mode")
        if (
            not self.archs
            or not set(self.archs) <= set(allowed)
            or len(set(self.archs)) != len(self.archs)
        ):
            raise ValueError("invalid architecture list")
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or min(self.seeds) < 0
        ):
            raise ValueError("invalid seeds")
        if (
            not 0 < self.steps <= (3052 if self.task == "lm" else 4096)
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
        return Config.for_task(self.task, arch, bind_init=self.init)


def schedule(step, steps, peak):
    if not 0 <= step < steps:
        raise ValueError("step outside schedule")
    warmup = max(1, min(100, round(0.06 * steps)))
    if step < warmup:
        return peak * (step + 1) / warmup
    phase = (step - warmup + 1) / (steps - warmup)
    return peak * (0.55 + 0.45 * math.cos(math.pi * phase))


def batch(plan, seed, i, stories):
    if plan.task == "lm":
        return stories.batch(i)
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
def validate(model, stories, *, limit=None, formal=False):
    model.eval()
    start = perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if model.cfg.task == "lm":
            nll = tokens = 0
            for x, y, n in stories.validation(limit):
                scores = model(to_device(x, "cuda"))
                value = F.cross_entropy(
                    scores.flatten(0, 1).float(),
                    to_device(y, "cuda").flatten(),
                    reduction="sum",
                )
                nll += value.item()
                tokens += n
            outcome = dict(nll=nll / tokens, tokens=tokens, ppl=math.exp(nll / tokens))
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
    if (ckpt["cfg"], ckpt["seed"], ckpt["steps"]) != (asdict(cfg), seed, steps):
        raise ValueError("checkpoint does not match plan")
    model = Network(cfg).cuda()
    model.load_state_dict(ckpt["weights"])
    return model


def fit(plan, arch, seed, out, stories, report, guard):
    """One full training run. All steps, including non-measured ones, are recorded."""
    start = perf_counter()
    cfg = plan.config(arch)
    stem = f"{arch}-{seed}"
    model = Network(cfg).cuda().initialize(seed)
    nparams = sum(p.numel() for p in model.parameters())
    report("start", cfg=asdict(cfg), seed=seed, parameters=nparams)
    if plan.mode == "pilot":
        verify_network(model, report)
    opt = torch.optim.AdamW(
        model.parameters(), lr=plan.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )
    timing = []
    supervised = 0
    stream = sha256()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with (out / f"{stem}.jsonl").open("x", buffering=1) as log:
        for i in range(plan.steps):
            guard()
            if i == 11:
                torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            x, y = batch(plan, seed, i, stories)
            if x.size != TOKENS:
                raise AssertionError("effective token budget changed")
            stream.update(np.ascontiguousarray(x, dtype="<u2"))
            stream.update(np.ascontiguousarray(y, dtype="<u2"))
            supervised += y.size
            lr = schedule(i, plan.steps, plan.lr)
            loss, norm, acc = update(
                model, opt, lr, to_device(x, "cuda"), to_device(y, "cuda"), plan.task
            )
            torch.cuda.synchronize()
            timing.append(perf_counter() - tick)
            log.write(
                json.dumps(
                    dict(
                        step=i + 1,
                        loss=loss,
                        grad_norm=norm,
                        accuracy=acc,
                        lr=lr,
                        seconds=timing[-1],
                        targets=y.size,
                        length=x.shape[1],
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
            if (
                (i + 1) % plan.validation_every == 0
                and i + 1 != plan.steps
                and plan.mode != "pilot"
            ):
                val = validate(
                    model, stories, limit=4 * TOKENS if plan.task == "lm" else 64
                )
                report("dev", model=stem, step=i + 1, metrics=val)
    train_mem = memory()
    metrics = validate(
        model,
        stories,
        limit=(2 * TOKENS if plan.task == "lm" else 32)
        if plan.mode == "pilot"
        else None,
    )
    report("dev", model=stem, step=plan.steps, metrics=metrics)
    digest = None
    if plan.mode != "pilot":
        digest = save_weights(model, out / f"{stem}.pt", seed, plan.steps)
    elapsed = perf_counter() - start
    result = dict(
        model=stem,
        parameters=nparams,
        weight_sha256=digest,
        data_sha256=stream.hexdigest(),
        train_tokens=plan.steps * TOKENS,
        targets=supervised,
        train_seconds=sum(timing),
        total_seconds=elapsed,
        end_to_end_tokens_s=plan.steps * TOKENS / elapsed,
        steady=times(timing[11:] or timing, TOKENS),
        final_loss=loss,
        final_accuracy=acc,
        **train_mem,
    )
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
