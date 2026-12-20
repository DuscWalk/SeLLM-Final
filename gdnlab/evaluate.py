"""Streaming branch-independent evaluation; scoring is replayable without CUDA."""

from dataclasses import asdict
from hashlib import sha256
import struct

import numpy as np

from .metrics import RewriteProbe, summarize
from .probes import Condition, evaluation_grid, evaluation_probes

DEV_DIGEST = "f39b841d3b5239edd518e0364ccb8affd9964e223d02bf3a1d961035ba2bbfb9"
TEST_DIGEST = "bd1fe1c59c9618254df23aad86adedaebf071c3ac137da04dd0aa11b22c4a35b"


def dev_grid(n=64):
    return [
        Condition(8, 512, 0, False, n),
        Condition(32, 512, 1, False, n),
        Condition(8, 512, 0, True, n),
    ]


def flatten(probes):
    return [
        q for p in probes for q in (p.a, p.b, p.control_a, p.control_b) if q is not None
    ]


def batches(condition, split, *, max_tokens=32768, source=evaluation_probes):
    per = 4 if condition.changes else 2
    n = max_tokens // (condition.length * per)
    if n < 1:
        raise ValueError("need space for one full probe")
    buf = []
    for p in source(condition, split=split):
        buf.append(p)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def update_hash(digest, questions):
    for q in questions:
        digest.update(struct.pack(f"<{len(q.tokens) + 1}H", *q.tokens, q.label))


def manifest(split):
    h = sha256()
    for condition in evaluation_grid():
        for ps in batches(condition, split):
            update_hash(h, flatten(ps))
    return h.hexdigest()


def score(condition, answers):
    """Each row is [A label, B label, prediction A, prediction B, (old, ctrl A, ctrl B)]."""
    if len(answers) != condition.samples:
        raise ValueError("incomplete condition")
    if condition.changes:
        return summarize(
            RewriteProbe(old, a, b, ca, cb, pa, pb)
            for a, b, pa, pb, old, ca, cb in answers
        )
    correct_a, correct_b, joint = zip(
        *[(a == pa, b == pb, a == pa and b == pb) for a, b, pa, pb in answers],
        strict=True,
    )
    n = len(answers)
    return dict(
        pairs=n,
        accuracy_a=sum(correct_a) / n,
        accuracy_b=sum(correct_b) / n,
        joint_accuracy=sum(joint) / n,
    )


def evaluate(predict, *, split, grid=None, max_tokens=32768, source=evaluation_probes):
    """`predict` is a batch-of-token-IDs -> list-of-answers callable."""
    digest = sha256()
    results = []
    for c in evaluation_grid() if grid is None else grid:
        rows = []
        for ps in batches(c, split, max_tokens=max_tokens, source=source):
            questions = flatten(ps)
            update_hash(digest, questions)
            raw = np.array([q.tokens for q in questions], dtype=np.int64)
            predictions = np.asarray(predict(raw))
            if (
                predictions.shape != (len(questions),)
                or predictions.dtype.kind not in "ui"
            ):
                raise ValueError("one integer answer per independent question required")
            for p, r in zip(ps, predictions.reshape(len(ps), -1).tolist(), strict=True):
                row = [p.a.label, p.b.label, *r[:2]]
                if p.control_a:
                    row.extend([p.control_a.label, *r[2:]])
                rows.append(row)
        results.append(dict(condition=asdict(c), metrics=score(c, rows), answers=rows))
    return {"split": split, "sha256": digest.hexdigest(), "conditions": results}
