"""Build a B-R retrieval recipe entirely from the pinned local tokenizer JSON."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from gdnlab.corpus import canonical
from gdnlab.retrieval_br import (
    DEPTHS,
    LENGTHS,
    TOKENIZER_SHA256,
    _materialize,
    suite_sha256,
)

TOKENIZER = Path("artifacts/cache/tokenizer/tokenizer.json")
OUTPUT = Path("configs/br_retrieval_1k2k.json")
TEMPLATES = dict(
    bg_unit="The grass is green. The sky is blue.",
    bg_join=" The grass is green. The sky is blue.",
    needle_prefix=" The pass key is ",
    needle_suffix=". Remember it.",
    question=" What is the pass key? The pass key is",
    keyed_needle_prefix=" For key ",
    keyed_needle_mid=", the pass key is ",
    keyed_question_prefix=" For key ",
    keyed_question_suffix=", what is the pass key? The pass key is",
)


def build_recipe(path=TOKENIZER, lengths=LENGTHS):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("wrong tokenizer SHA-256")
    model = json.loads(raw)["model"]
    vocab = model["vocab"]
    ranks = {tuple(pair.split(" ")): i for i, pair in enumerate(model["merges"])}

    def encode(text, initial=False):
        # ASCII-only BPE. TinyLlama prepends a dummy space once per document,
        # not once per segment. Continuation segments supply their own spaces.
        seq = list(("▁" if initial else "") + text.replace(" ", "▁"))
        while len(seq) > 1:
            rank, i = min(
                (ranks.get(pair, len(ranks)), i)
                for i, pair in enumerate(zip(seq, seq[1:]))
            )
            if rank == len(ranks):
                break
            seq[i : i + 2] = [seq[i] + seq[i + 1]]
        return [vocab[p] for p in seq]

    # Exhaustive vocabulary check proves the length invariant for all 900,000 values.
    digits = {str(i): vocab[str(i)] for i in range(10)}
    pieces = {}
    for piece, token in vocab.items():
        if token < 259:
            continue
        if any(c in digits for c in piece) and piece not in digits:
            raise ValueError("merged digit token")
        decoded = piece.replace("▁", " ")
        if decoded.isspace() or any(c.isdecimal() for c in decoded):
            pieces[str(token)] = decoded
    space = vocab["▁"]
    templates = {k: encode(v, initial=k == "bg_unit") for k, v in TEMPLATES.items()}
    # Preserve exact template IDs. The last space also starts the candidate.
    for name in ("needle_prefix", "keyed_needle_mid"):
        if templates[name][-1] != space:
            raise ValueError("missing value separator")
    keys = {f"K{i:02}": encode(f"K{i:02}") for i in range(1, 17)}
    if len(set(map(len, keys.values()))) != 1:
        raise ValueError("unequal key lengths")
    examples = []
    base, rng = (np.random.Generator(np.random.PCG64(seed)) for seed in (7402, 7403))
    for length in lengths:
        available = (
            length
            - sum(
                len(templates[k])
                for k in ("needle_prefix", "needle_suffix", "question")
            )
            - 6  # prefix already contains the separator
        )
        for depth_idx, depth in enumerate(DEPTHS):
            for _ in range(32):
                value = int(base.integers(100000, 1000000))
                cand = [value]
                while len(cand) < 16:
                    v = int(rng.integers(100000, 1000000))
                    if v not in cand:
                        cand.append(v)
                rng.shuffle(cand)
                for v in cand:
                    assert encode(f" {v}") == [space] + [digits[c] for c in str(v)]
                examples.append(
                    dict(
                        length=length,
                        depth_idx=depth_idx,
                        value=value,
                        bg_prefix_len=int(available * depth),
                        cand_values=cand,
                    )
                )
    for item in examples:
        item["key_order"] = rng.permutation(16).tolist()
    recipe = dict(
        tokenizer_sha256=TOKENIZER_SHA256,
        lengths=lengths,
        depths=DEPTHS,
        per_depth=32,
        value_seed=7402,
        candidate_seed=7403,
        templates=templates,
        keys=keys,
        digit_tokens=digits,
        space_token=space,
        id_to_piece=pieces,
        examples=examples,
        L_val=7,
        L_key=len(keys["K01"]),
    )
    recipe["suite_sha256"] = suite_sha256(_materialize(recipe))
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--lengths", type=int, nargs=2, default=LENGTHS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    recipe = build_recipe(args.tokenizer, args.lengths)
    data = canonical(recipe)
    args.output.write_bytes(data)
    print(
        args.output,
        len(data),
        "bytes",
        len(recipe["examples"]),
        "items",
        recipe["suite_sha256"],
    )


if __name__ == "__main__":
    main()
