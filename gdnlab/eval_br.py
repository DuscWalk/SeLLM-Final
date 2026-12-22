"""B-R final LM endpoints. All worker inputs are already on the experiment volume."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F

from .corpus import (
    Document,
    EOS,
    VOCAB,
    ShardedCorpus,
    canonical,
    digest,
    document_metrics,
)
from .model import BR_LM_ARCHS, Cache, rms
from .retrieval_br import TOKENIZER_SHA256, materialize, evaluate_retrieval
from .stats_br import paired_doc_bootstrap
from .train import BR_LM_STEPS, restore_model, write_json

WIKI = ("wikitext2", "wikitext103")
LONG = ("pg19", "qasper")


def validate_targets(targets):
    if not isinstance(targets, list) or not targets:
        raise ValueError("expected a nonempty list of checkpoints")
    seen = set()
    for t in targets:
        if not isinstance(t, dict) or set(t) != {
            "run_id",
            "arch",
            "seed",
            "steps",
            "weight_sha256",
            "run_retrieval",
        }:
            raise ValueError("invalid evaluation target fields")
        arch, seed = t["arch"], t["seed"]
        if (
            arch not in BR_LM_ARCHS
            or type(seed) is not int
            or seed not in (1101, 1202, 1303)
            or (seed != 1101 and arch not in ("gated_delta", "delta"))
            or type(t["steps"]) is not int
            or t["steps"] != BR_LM_STEPS
            or type(t["run_retrieval"]) is not bool
            or (t["run_retrieval"] and seed != 1101)
            or not re.fullmatch("[a-z0-9][a-z0-9-]{2,63}", str(t["run_id"]))
            or not re.fullmatch("[a-f0-9]{64}", str(t["weight_sha256"]))
            or (arch, seed) in seen
        ):
            raise ValueError("invalid or duplicate B-R checkpoint")
        seen.add((arch, seed))


def load_external(root, expected):
    """Verify both files for every subset before exposing any document views."""
    raw = (root / "external.json").read_bytes()
    m = json.loads(raw)
    subsets = m["subsets"]
    if (
        raw != canonical(m)
        or (m["version"], m["split"], m["vocab"], m["dtype"], m["eos"])
        != (1, "test", VOCAB, "<u2", EOS)
        or set(subsets) != {*WIKI, *LONG, "lambada"}
        or sha256(canonical(subsets)).hexdigest() != m["encoding_sha256"]
        or expected["encoding_sha256"] != m["encoding_sha256"]
        or expected["ids_sha256"] != sha256(canonical(m["ids"])).hexdigest()
        or len(m["ids"]) != expected["count"]
    ):
        raise ValueError("invalid external manifest or FineWeb exclusion mismatch")
    data = {}
    for name, meta in subsets.items():
        for field, ext in [("binary", "bin"), ("index", "jsonl")]:
            entry = meta[field]
            p = root / f"{name}.{ext}"
            if (
                p.name != entry["file"]
                or p.stat().st_size != entry["bytes"]
                or digest(p) != entry["sha256"]
            ):
                raise ValueError(f"corrupt external file: {p.name}")
        stream = np.memmap(root / f"{name}.bin", mode="r", dtype="<u2")
        docs = data[name] = []
        offset = 0
        with (root / f"{name}.jsonl").open("rb") as index:
            for line in index:
                entry = json.loads(line)
                a, b = entry["start"], entry["end"]
                if (
                    a != offset + bool(offset)
                    or not a < b <= len(stream)
                    or entry["separator"] != (offset if offset else None)
                    or (offset and stream[offset] != EOS)
                ):
                    raise ValueError(f"invalid {name} index")
                doc = Document(entry["doc_id"], entry["utf8_bytes"], b - a, stream[a:b])
                docs.append(
                    (doc, entry["continuation_start"]) if name == "lambada" else doc
                )
                offset = b
        if (
            offset != len(stream)
            or len(stream) != meta["tokens"]
            or len(docs) != meta["documents"]
        ):
            raise ValueError(f"inconsistent {name} totals")
    return data, subsets


def _batches(rows, size, guard):
    for start in range(0, len(rows), size):
        guard()
        yield rows[start : start + size]


def _tensor(model, array):
    return torch.as_tensor(
        np.asarray(array, dtype=np.int64), device=model.embed.weight.device
    )


def _ce(logits, targets):
    return (
        F.cross_entropy(
            logits.flatten(0, 1).float(), targets.flatten(), reduction="none"
        )
        .view_as(targets)
        .double()
    )


def _head(model, x):
    return F.linear(rms(x), model.embed.weight)


@torch.inference_mode()
def evaluate_documents(model, docs, guard, *, context=2048, batch_size=16):
    docs = list(docs)
    blocks = [(i, x, y) for i, doc in enumerate(docs) for x, y in doc.blocks(context)]
    blocks.sort(key=lambda b: -len(b[2]))
    sums = np.zeros(len(docs), dtype=np.float64)
    for batch in _batches(blocks, batch_size, guard):
        inputs = np.zeros((len(batch), len(batch[0][2])), dtype=np.int64)
        targets = np.full_like(inputs, -100)
        for j, (_, x, y) in enumerate(batch):
            inputs[j, : len(x)], targets[j, : len(y)] = x, y
        losses = _ce(model(_tensor(model, inputs)), _tensor(model, targets)).sum(1)
        for (i, _, _), loss in zip(batch, losses.tolist()):
            sums[i] += loss
    rows = [
        dict(
            doc_id=d.doc_id, tokens=d.tokens, utf8_bytes=d.utf8_bytes, nll_sum=float(s)
        )
        for d, s in zip(docs, sums)
    ]
    metrics = document_metrics(
        float(sums.sum()), sum(d.tokens for d in docs), sum(d.utf8_bytes for d in docs)
    )
    return rows, dict(documents=len(docs), **metrics)


@torch.inference_mode()
def evaluate_lambada(model, docs, guard, *, context=2048, batch_size=32, total=None):
    # Right-pad only the teacher-forced stream. Gather the unpadded target positions
    # before projecting, and start all multi-token greedy caches from scratch.
    tf, greedy = defaultdict(list), defaultdict(list)
    rows = []
    for i, (doc, start) in enumerate(docs):
        rows.append(dict(doc_id=doc.doc_id, covered=start is not None))
        if start is None:
            continue
        n = doc.tokens - start
        if not 0 <= start < doc.tokens or n > context:
            raise ValueError("invalid continuation")
        prefix = (
            doc.content[max(0, start - (context + 1 - n)) : start]
            if start
            else np.array([EOS])
        )
        target = doc.content[start:]
        rows[i].update(tokens=n, target_ids=target.tolist())
        tf[n].append((i, prefix, target))
        if n > 1:
            greedy[len(prefix)].append((i, prefix, target))
    for n, group in tf.items():
        group.sort(key=lambda r: len(r[1]))
        for batch in _batches(group, batch_size, guard):
            inputs = np.zeros((len(batch), len(batch[-1][1]) + n - 1), dtype=np.int64)
            starts = []
            for j, (_, prefix, target) in enumerate(batch):
                inputs[j, : len(prefix) + n - 1] = np.concatenate((prefix, target[:-1]))
                starts.append(len(prefix) - 1)
            h = model.hidden(_tensor(model, inputs))
            pos = _tensor(model, starts)[:, None] + torch.arange(n, device=h.device)
            logits = _head(
                model, h[torch.arange(len(batch), device=h.device)[:, None], pos]
            )
            y = _tensor(model, [r[2] for r in batch])
            sums = _ce(logits, y).sum(1).tolist()
            for (i, _, _), loss, pred in zip(batch, sums, logits.argmax(-1).tolist()):
                rows[i].update(nll_sum=loss, tf_exact=pred == rows[i]["target_ids"])
                if n == 1:
                    rows[i].update(generated_ids=pred, greedy_exact=rows[i]["tf_exact"])
    for group in greedy.values():
        for batch in _batches(group, batch_size, guard):
            cache = [Cache() for _ in model.blocks]
            x = _tensor(model, [r[1] for r in batch])
            generated = []
            for _ in range(max(len(r[2]) for r in batch)):
                x = model(x, cache=cache, last_only=True)[:, -1].argmax(
                    -1, keepdim=True
                )
                generated.append(x)
            for (i, _, target), pred in zip(
                batch, torch.cat(generated, dim=1).tolist()
            ):
                pred = pred[: len(target)]
                rows[i].update(
                    generated_ids=pred, greedy_exact=pred == rows[i]["target_ids"]
                )
    covered = [r for r in rows if r["covered"]]
    count = len(covered)
    total = len(rows) if total is None else total
    tokens = sum(r["tokens"] for r in covered)
    nll = math.fsum(r["nll_sum"] for r in covered) / tokens
    return rows, dict(
        target_nll=nll,
        target_ppl=math.exp(nll),
        tokens=tokens,
        greedy_acc=sum(r["greedy_exact"] for r in covered) / count,
        tf_acc=sum(r["tf_exact"] for r in covered) / count,
        covered=count,
        total=total,
        coverage=count / total,
    )


@torch.inference_mode()
def chunked_ce(model, inputs, targets, chunk=1024):
    """One continuous stack pass; only the vocabulary head is chunked."""
    hidden = model.hidden(inputs)
    return torch.cat(
        [
            _ce(_head(model, h), y)
            for h, y in zip(hidden.split(chunk, 1), targets.split(chunk, 1))
        ],
        1,
    )


@torch.inference_mode()
def evaluate_long(
    model, docs, guard, *, lengths=(2048, 4096, 8192), tail=512, chunk=1024
):
    if any(d.tokens <= max(lengths) for d in docs) or not 1 <= tail <= min(lengths):
        raise ValueError("short document or invalid scoring span")
    labels = ("2k", "4k", "8k")
    a = {}
    for label, length in zip(labels, lengths, strict=True):
        losses = []
        for batch in _batches(docs, 2 if length == lengths[-1] else 4, guard):
            x = _tensor(model, [d.content[-length - 1 : -1] for d in batch])
            y = _tensor(model, [d.content[-tail:] for d in batch])
            losses.extend(_ce(model(x, tail_tokens=tail), y).sum(1).tolist())
        a[label] = np.array(losses)
    bins = []
    width = lengths[-1] // 4
    for batch in _batches(docs, 2, guard):
        ids = _tensor(model, [d.content[: lengths[-1] + 1] for d in batch])
        ce = chunked_ce(model, ids[:, :-1], ids[:, 1:], chunk)
        bins.extend(ce.view(len(batch), 4, width).sum(-1).tolist())
    b = np.array(bins)
    rows = [
        dict(
            doc_id=d.doc_id,
            targets=tail,
            **{"nll_" + k: float(v[i] / tail) for k, v in a.items()},
            bin_nll=(b[i] / width).tolist(),
        )
        for i, d in enumerate(docs)
    ]

    def paired(x, y, n):
        return paired_doc_bootstrap(x, y, np.full(len(docs), n))

    comparisons = {
        f"{k}-{j}": paired(a[k], a[j], tail)
        for k, j in [("4k", "2k"), ("8k", "2k"), ("8k", "4k")]
    }
    changes = [paired(col, b[:, 0], width) for col in b.T]
    return rows, dict(
        documents=len(docs),
        protocol_a=dict(
            targets=tail * len(docs),
            nll={k: float(v.mean() / tail) for k, v in a.items()},
            left_context_range={
                k: [size - tail + 1, size] for k, size in zip(labels, lengths)
            },
            diffs={k: v["delta"] for k, v in comparisons.items()},
            paired=comparisons,
        ),
        protocol_b=dict(
            targets_per_bin=width * len(docs),
            bin_width=width,
            bin_nll=(b.mean(0) / width).tolist(),
            deltas=[c["delta"] for c in changes],
            paired=changes,
        ),
    )


def _write_rows(path, result):
    rows, summary = result
    with path.open("wb") as file:
        for row in rows:
            file.write(canonical(row))
    return summary


def _evaluate_documents(model, docs, subsets, out, guard, stem):
    result = {}
    for name in ("fineweb_test", *WIKI):
        result[name] = _write_rows(
            out / f"{stem}-{name.replace('_', '-')}.jsonl",
            evaluate_documents(model, docs[name], guard),
        )
    result["lambada"] = _write_rows(
        out / f"{stem}-lambada.jsonl",
        evaluate_lambada(
            model, docs["lambada"], guard, total=subsets["lambada"]["input_documents"]
        ),
    )
    for name in LONG:
        result[name] = _write_rows(
            out / f"{stem}-{name}.jsonl", evaluate_long(model, docs[name], guard)
        )
        result[name]["passed"] = subsets[name]["passed"]
    return result


def _evaluate_target(model, target, docs, subsets, suite, recipe, out, guard):
    stem = f"{target['arch']}-{target['seed']}"
    entry = dict(model=stem, **target)
    if docs is not None:
        entry.update(_evaluate_documents(model, docs, subsets, out, guard, stem))
    if target["run_retrieval"]:
        detail, entry["retrieval"] = evaluate_retrieval(model, suite, recipe, guard)
        write_json(out / f"{stem}-retrieval.json", detail)
    return entry


def _load_documents(root, request):
    corpus = ShardedCorpus(Path(root) / request["corpus"], seed=1101, verify=True)
    manifest = corpus.manifest
    docs, subsets = load_external(corpus.root / "external", manifest["external"])
    docs["fineweb_test"] = list(corpus.iter_documents("test"))
    if (
        manifest["provenance"]["tokenizer_files"]["tokenizer.json"]["sha256"]
        != TOKENIZER_SHA256
        or len(docs["fineweb_test"]) != 4206
        or subsets["lambada"]["covered"] != 5153
        or [len(docs[k]) for k in (*WIKI, "lambada", *LONG)] != [62, 62, 5153, 95, 44]
        or [subsets[k]["passed"] for k in LONG] != [True, False]
    ):
        raise ValueError("unexpected B-R evaluation corpus")
    return docs, subsets


def run_lm_eval(plan, root, request, out, report, guard, *, on_complete=None):
    """Verify once per container. The worker persists its envelope after each target."""
    targets = request["targets"]
    validate_targets(targets)
    recipe = request.get("retrieval")
    only = request.get("retrieval_only", False)
    if only:
        targets = [t for t in targets if t["run_retrieval"]]
        if not targets or recipe is None:
            raise ValueError("retrieval-only needs a suite and eligible targets")
    suite = materialize(recipe) if any(t["run_retrieval"] for t in targets) else None
    docs, subsets = (None, None) if only else _load_documents(root, request)
    done = []
    for target in targets:
        guard()
        arch, seed = target["arch"], target["seed"]
        path = Path(root) / target["run_id"] / f"{arch}-{seed}.pt"
        if digest(path) != target["weight_sha256"]:
            raise ValueError(f"checkpoint SHA-256 mismatch: {path.name}")
        model = restore_model(path, plan.config(arch), seed, target["steps"]).eval()
        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=model.embed.weight.is_cuda
            ),
        ):
            entry = _evaluate_target(
                model, target, docs, subsets, suite, recipe, out, guard
            )
        del model
        done.append(entry)
        report(
            "evaluated",
            model=entry["model"],
            documents=0 if only else entry["fineweb_test"]["documents"],
        )
        if on_complete is not None:
            on_complete(entry)
        else:
            write_json(out / "result.json", dict(completed=done))
    return done
