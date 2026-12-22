"""Frozen B-R §5.3 prompts and cache-based scoring; no tokenizer at runtime."""

from hashlib import sha256
import re

import numpy as np
import torch

from .corpus import canonical, EOS
from .model import Cache

TOKENIZER_SHA256 = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"
LENGTHS = [1024, 2048]
DEPTHS = [0.10, 0.35, 0.65, 0.90]
CONDITIONS = ("main", "no_needle", "keyed_full", "keyed_permuted")


def _materialize(recipe):
    lengths = recipe["lengths"]
    if (
        recipe["tokenizer_sha256"] != TOKENIZER_SHA256
        or lengths not in (LENGTHS, [4096, 8192])
        or recipe["depths"] != DEPTHS
        or recipe["per_depth"] != 32
        or len(recipe["examples"]) != 128 * len(lengths)
    ):
        raise ValueError("unexpected retrieval design")
    t = recipe["templates"]
    bg = t["bg_unit"] + t["bg_join"] * (max(lengths) // len(t["bg_join"]) + 1)
    digits = recipe["digit_tokens"]

    def number(v):
        if not 100000 <= v <= 999999:
            raise ValueError("expected six digits")
        return [recipe["space_token"]] + [digits[c] for c in str(v)]

    suite = {name: [] for name in CONDITIONS}
    for pos, example in enumerate(recipe["examples"]):
        length, depth = lengths[pos // 128], DEPTHS[pos // 32 % 4]
        i = pos % 16
        group = recipe["examples"][pos - i : pos - i + 16]
        values = [r["value"] for r in group]
        orig, perm = values[i], values[(i + 1) % 16]
        if (example["length"], example["depth_idx"]) != (length, pos // 32 % 4):
            raise ValueError("wrong length/depth order")
        key = f"K{i + 1:02}"
        for name in CONDITIONS:
            keyed = name.startswith("keyed_")
            if keyed:
                prefix = (
                    t["keyed_needle_prefix"]
                    + recipe["keys"][key]
                    + t["keyed_needle_mid"]
                )
                question = (
                    t["keyed_question_prefix"]
                    + recipe["keys"][key]
                    + t["keyed_question_suffix"]
                )
                candidates = [values[j] for j in example["key_order"]]
            else:
                prefix, question = t["needle_prefix"], t["question"]
                candidates = example["cand_values"]
            if (
                len(candidates) != 16
                or len(set(candidates)) != 16
                or orig not in candidates
            ):
                raise ValueError("invalid candidate set")
            planted = perm if name == "keyed_permuted" else orig
            # Template and candidate overlap by exactly one whitespace token.
            if prefix[-1] != recipe["space_token"]:
                raise ValueError("missing needle separator")
            needle = prefix + number(planted)[1:] + t["needle_suffix"]
            available = length - len(needle) - len(question)
            start = int(available * depth)
            if not keyed and start != example["bg_prefix_len"]:
                raise ValueError("incorrect insertion point")
            if name == "no_needle":
                # Replace only the needle span. Retain the identical trailing context.
                needle = bg[start : start + len(needle)]
            prompt = bg[:start] + needle + bg[start:available] + question
            if len(prompt) != length:
                raise ValueError("incorrect prompt length")
            suite[name].append(
                dict(
                    item_id=pos,
                    length=length,
                    depth=depth,
                    key=key if keyed else None,
                    orig_value=orig,
                    perm_value=perm if keyed else None,
                    bg_prefix_len=start,
                    needle_length=len(needle),
                    prompt=prompt,
                    cand_values=candidates,
                    candidates=[number(v) for v in candidates],
                    true_idx=candidates.index(orig),
                )
            )
    return suite


def suite_sha256(suite):
    """Hash canonical, LF-delimited records in condition, length, depth, ID order."""
    h = sha256()
    for name in CONDITIONS:
        for item in suite[name]:
            h.update(canonical([name, item["prompt"], item["candidates"]]))
    return h.hexdigest()


def materialize(recipe):
    suite = _materialize(recipe)
    if suite_sha256(suite) != recipe["suite_sha256"]:
        raise ValueError("retrieval suite SHA-256 mismatch")
    return suite


def _expand_caches(snap, count):
    """Independent copies, grouped by prefix, then shuffled candidate index."""

    def fork(t):
        return None if t is None else t.repeat_interleave(count, dim=0)

    return [
        Cache(
            history=fork(c.history),
            memory=fork(c.memory),
            kv=tuple(map(fork, c.kv)) if c.kv is not None else None,
            position=c.position,
        )
        for c in snap
    ]


def parse_digits(ids, id_to_piece):
    # Non-numeric words (including those starting with a space) end the match.
    # Byte fallback IDs 3..258 encode UTF-8 bytes, not the literal '<0x..>'.
    pieces = bytearray()
    for idx in ids:
        if idx == EOS:
            break
        if 3 <= idx <= 258 and id_to_piece.get(str(idx)) is None:
            pieces.append(idx - 3)
        else:
            pieces.extend(id_to_piece.get(str(idx), "!").encode())
    match = re.match(r"\s*(\d+)", pieces.decode(errors="replace"))
    return match.group(1) if match else None


def _batches(items, max_rows):
    start = 0
    while start < len(items):
        # Keep the prefill token budget fixed as the prefix grows. Candidate
        # scoring additionally forks the cache 16 ways after each prefill.
        length = len(items[start]["prompt"])
        size = min(max_rows, max_rows * 2048 // length)
        end = start + 1
        while (
            end < min(start + size, len(items)) and len(items[end]["prompt"]) == length
        ):
            end += 1
        yield items[start:end]
        start = end


def _prefill(model, batch):
    cache = [Cache() for _ in model.blocks]
    x = torch.tensor(
        [item["prompt"] for item in batch], device=model.embed.weight.device
    )
    return model(x, cache=cache, last_only=True)[:, -1], cache


@torch.inference_mode()
def score_greedy_sniah(model, items, id_to_piece, guard):
    rows = []
    for batch in _batches(items, 8):
        guard()
        logits, cache = _prefill(model, batch)
        tokens = [logits.argmax(-1, keepdim=True)]
        for _ in range(15):
            tokens.append(
                model(tokens[-1], cache=cache, last_only=True)[:, -1].argmax(
                    -1, keepdim=True
                )
            )
        for item, ids in zip(batch, torch.cat(tokens, dim=1).tolist()):
            if EOS in ids:
                ids = ids[: ids.index(EOS) + 1]
            parsed = parse_digits(ids, id_to_piece)
            rows.append(
                dict(
                    generated_ids=ids,
                    parsed=parsed,
                    exact_match=parsed == str(item["orig_value"]),
                )
            )
    return rows


@torch.inference_mode()
def score_candidates_cond_ll(model, items, guard):
    rows = []
    for batch in _batches(items, 4):
        guard()
        logits, snap = _prefill(model, batch)
        cand = torch.tensor(
            [item["candidates"] for item in batch], device=logits.device
        )
        if cand.shape[1] != 16:
            raise ValueError("expected 16 candidates")
        scores = logits.float().log_softmax(-1).gather(1, cand[:, :, 0]).double()
        branch = _expand_caches(snap, 16)
        flat = cand.flatten(0, 1)
        for j in range(1, flat.size(1)):
            logits = model(flat[:, j - 1 : j], cache=branch, last_only=True)[:, -1]
            step = logits.float().log_softmax(-1).gather(1, flat[:, j : j + 1])
            scores += step.view_as(scores).double()
        del branch, snap
        for item, values in zip(batch, scores.tolist()):
            order = sorted(range(16), key=values.__getitem__, reverse=True)
            true = item["true_idx"]
            rank = order.index(true) + 1
            margin = values[true] - values[order[1 if rank == 1 else 0]]
            rows.append(
                dict(
                    scores=values,
                    pred_idx=order[0],
                    true_idx=true,
                    rank=rank,
                    top1=rank == 1,
                    rr=1 / rank,
                    margin=margin,
                )
            )
    return rows


def evaluate_retrieval(model, suite, recipe, guard):
    details = dict(suite_sha256=recipe["suite_sha256"])
    greedy = score_greedy_sniah(model, suite["main"], recipe["id_to_piece"], guard)
    for name, items in suite.items():
        rows = score_candidates_cond_ll(model, items, guard)
        for i, (item, row) in enumerate(zip(items, rows)):
            row.update(
                {k: v for k, v in item.items() if k not in ("prompt", "candidates")}
            )
            if name == "main":
                row["greedy"] = greedy[i]
            if name == "keyed_permuted":
                row["follow"] = (
                    item["cand_values"][row["pred_idx"]] == item["perm_value"]
                )
        details[name] = rows

    def metrics(indices):
        hits = sum(greedy[i]["exact_match"] for i in indices)
        result = dict(count=len(indices), hits=hits, exact_match=hits / len(indices))
        for name in CONDITIONS:
            rows = [details[name][i] for i in indices]
            result[name] = {
                label: float(np.mean([r[k] for r in rows]))
                for label, k in [("top1", "top1"), ("mrr", "rr"), ("margin", "margin")]
            }
        for base, control in [("main", "no_needle"), ("keyed_full", "keyed_permuted")]:
            result[control]["drop"] = {
                k: result[base][k] - result[control][k] for k in result[base]
            }
        result["keyed_permuted"]["follow_rate"] = float(
            np.mean([details["keyed_permuted"][i]["follow"] for i in indices])
        )
        return result

    summary = dict(
        suite_sha256=recipe["suite_sha256"],
        total=metrics(range(len(greedy))),
        by_length={},
    )
    for length in recipe["lengths"]:
        indices = [i for i, r in enumerate(suite["main"]) if r["length"] == length]
        summary["by_length"][str(length)] = dict(
            **metrics(indices),
            by_depth={
                str(d): metrics([i for i in indices if suite["main"][i]["depth"] == d])
                for d in DEPTHS
            },
        )
    return details, summary
