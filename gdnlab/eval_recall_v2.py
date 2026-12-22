"""Frozen B-R §6.2–6.3 final evaluation for both no-prior recall protocols."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import torch

from .corpus import canonical, digest
from .model import ARCHS, RECALL_SCALES, Config
from .recall_v2 import (
    CELLS,
    PRESSURES,
    UNKNOWN,
    pressure_auc,
    pressure_v2_suite,
    test_v2_grid,
)
from .train import restore_model, to_device, write_json

TEST_SEED = 6209
# In generator order: C-contiguous little-endian int64 x, then y, for each cell.
TEST_GRID_SHA256 = "1a4b82aa78c006fa5be590bcf59cd6d7786770959fe7e5d310bd9605c20787bf"
POINTS = (*((m, 32) for m in PRESSURES), (128, 1), (128, 96))


def validate_targets(targets):
    fields = {"run_id", "arch", "seed", "scale", "steps", "weight_sha256"}
    if not isinstance(targets, list) or not targets:
        raise ValueError("expected a nonempty list of recall checkpoints")
    seen = set()
    for t in targets:
        if not isinstance(t, dict) or set(t) != fields:
            raise ValueError("invalid recall target fields")
        key = t["scale"], t["arch"], t["seed"]
        if (
            t["scale"] not in RECALL_SCALES
            or t["arch"] not in ARCHS
            or type(t["seed"]) is not int
            or t["seed"] not in (4101, 4202, 4303)
            or type(t["steps"]) is not int
            or t["steps"] != 3072
            or not isinstance(t["run_id"], str)
            or not re.fullmatch("[a-z0-9][a-z0-9-]{2,63}", t["run_id"])
            or not isinstance(t["weight_sha256"], str)
            or not re.fullmatch("[a-f0-9]{64}", t["weight_sha256"])
            or key in seen
        ):
            raise ValueError("invalid or duplicate final recall checkpoint")
        seen.add(key)


def _frozen_grid():
    grid = list(test_v2_grid(TEST_SEED))
    h = sha256()
    for batch in grid:
        h.update(np.ascontiguousarray(batch.x, dtype="<i8"))
        h.update(np.ascontiguousarray(batch.y, dtype="<i8"))
    if len(grid) != 36 or h.hexdigest() != TEST_GRID_SHA256:
        raise ValueError("frozen recall test grid SHA-256 mismatch")
    return grid


def _predict(model, inputs, guard):
    """Every row starts from an empty state, even when four rows share a pair."""
    device = next(model.parameters()).device
    size = 8 if inputs.shape[1] == 4096 else 16
    predictions = []
    for i in range(0, len(inputs), size):
        guard()
        x = to_device(inputs[i : i + size], device)
        predictions.append(model(x, queries=1)[:, 0].argmax(-1))
    return torch.cat(predictions).cpu().numpy()


def _score_grid(model, grid, guard):
    conditions = []
    for batch in grid:
        pred = _predict(model, batch.x, guard)
        ok = pred == batch.y
        row = dict(
            keys=batch.keys,
            length=batch.length,
            kind=batch.kind,
            length_ood=batch.length == 4096,
            prefixes=len(ok),
            accuracy=float(ok.mean()),
        )
        if batch.kind == "reset":
            cells = np.array([info.cells[0] for info in batch.meta])
            for i, name in enumerate(CELLS):
                row[name] = float(ok[cells == i].mean())
            row["reset_new"] = float(ok[cells >= 2].mean())
        else:
            row["false_unknown"] = float((pred == UNKNOWN).mean())
        conditions.append(row)
    return conditions


def _pressure_inputs():
    # Transpose pair-major generation once for all targets. Only inputs and
    # labels are reused, never hidden states, projections or KV caches.
    points = {
        p: (
            np.empty((512, 4, 2048), dtype=np.int64),
            np.empty((512, 4), dtype=np.int64),
        )
        for p in POINTS
    }
    seen = set()
    for item in pressure_v2_suite(TEST_SEED):
        point = item.m, item.diversity
        key = point, item.pair
        if point not in points or not 0 <= item.pair < 512 or key in seen:
            raise ValueError("invalid pressure point/pair")
        seen.add(key)
        x, y = points[point]
        x[item.pair], y[item.pair] = item.x, item.y
    if len(seen) != len(points) * 512:
        raise ValueError("incomplete pressure grid")
    return points


def _outcomes(pred, y):
    a_ctrl, b_ctrl, a_new, b_edit = (pred == y).T
    return dict(
        a_ctrl_ok=a_ctrl,
        b_ctrl_ok=b_ctrl,
        a_new_ok=a_new,
        a_old_err=pred[:, 2] == y[:, 0],
        b_edit_ok=b_edit,
        b_keep=b_ctrl & b_edit,
        joint_all4=a_ctrl & b_ctrl & a_new & b_edit,
        false_unk=(pred == UNKNOWN).any(axis=1),
    )


def _score_pressure(model, points, path, guard):
    rates = {}
    with path.open("wb") as output:
        for (m, d), (x, y) in points.items():
            pred = _predict(model, x.reshape(-1, 2048), guard).reshape(y.shape)
            flags = _outcomes(pred, y)
            rates[m, d] = {name: float(values.mean()) for name, values in flags.items()}
            for pair in range(len(y)):
                row = dict(pair=pair, m=m, diversity=d)
                row.update({k: int(v[pair]) for k, v in flags.items()})
                output.write(canonical(row))
    auc, equal = pressure_auc({m: rates[m, 32]["joint_all4"] for m in PRESSURES})
    return dict(
        pressure_by_m={str(m): rates[m, 32] for m in PRESSURES},
        pressure_auc=dict(auc=auc, equal_weight_mean=equal),
        diversity_control={
            str(d): {k: rates[128, d][k] for k in ("b_keep", "joint_all4")}
            for d in (1, 32, 96)
        },
    )


@torch.inference_mode()
def run_recall_v2_eval(plan, root, request, out, report, guard, *, on_complete=None):
    """Evaluate only the listed checkpoints, publishing each target atomically."""
    targets = request["targets"]
    validate_targets(targets)
    stems = Counter((t["arch"], t["seed"]) for t in targets)
    done = []
    for t in targets:
        guard()
        arch, seed, scale = t["arch"], t["seed"], t["scale"]
        stem = f"{arch}-{seed}"
        path = Path(root) / t["run_id"] / f"{stem}.pt"
        if digest(path) != t["weight_sha256"]:
            raise ValueError(f"checkpoint SHA-256 mismatch: {path.name}")
        if stems[arch, seed] > 1:
            stem = f"{scale}-{stem}"
        if not done:
            grid, points = _frozen_grid(), _pressure_inputs()
        model = restore_model(path, Config.for_br(scale, arch), seed, t["steps"]).eval()
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=next(model.parameters()).is_cuda
        ):
            conditions = _score_grid(model, grid, guard)
            pressure = _score_pressure(
                model, points, out / f"{stem}-pressure.jsonl", guard
            )
        del model
        write_json(
            out / f"{stem}-test-grid.json",
            dict(test_grid_sha256=TEST_GRID_SHA256, conditions=conditions),
        )
        entry = dict(
            model=stem,
            **t,
            test_grid_sha256=TEST_GRID_SHA256,
            test_grid=conditions,
            **pressure,
        )
        done.append(entry)
        report("evaluated", model=stem, pressure_auc=entry["pressure_auc"])
        if on_complete is not None:
            on_complete(entry)
        else:
            write_json(out / "result.json", dict(completed=done))
    return done
