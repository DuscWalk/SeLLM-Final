"""Export curated, lightweight B-R summaries and compressed per-unit arrays to results/br/.

No raw text, no model weights, no tokens, no account/profile metadata.
The exported files let `python -m scripts.replay_br` independently verify every
headline statistic, bootstrap CI, Tier verdict, and publication figure offline.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdnlab.corpus import canonical  # noqa: E402
from gdnlab.stats_br import (  # noqa: E402
    multi_seed_bootstrap,
    paired_doc_bootstrap,
    paired_pressure_auc_bootstrap,
)

ART = ROOT / "artifacts"
OUT = ROOT / "results" / "br"


def _load(run_id: str, leaf: str = "result.json") -> dict:
    return json.loads((ART / run_id / leaf).read_text())


def _events(run_id: str) -> list[dict]:
    p = ART / run_id / "events.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _write_gz_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical(data)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(raw)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def export_lm_training() -> dict:
    runs = [
        ("gated_delta", 1101, "none", ["br-lm-gdn-1101"]),
        ("gated_delta", 1202, "none", ["br-lm-gdn-1202"]),
        ("gated_delta", 1303, "none", ["br-lm-gdn-1303"]),
        (
            "gated_add",
            1101,
            "none",
            ["br-lm-gated-add-1101", "br-lm-gated-add-1101-res"],
        ),
        ("delta", 1101, "none", ["br-lm-delta-1101", "br-lm-delta-1101-res"]),
        ("delta", 1202, "none", ["br-lm-delta-1202"]),
        ("delta", 1303, "none", ["br-lm-delta-1303"]),
        ("softmax", 1101, "none", ["br-lm-softmax-1101"]),
        ("hybrid_h1", 1101, "none", ["br-lm-h1-1101", "br-lm-h1-1101-res"]),
        ("gated_delta", 1101, "no_conv", ["br-abl-no-conv-1101"]),
        ("gated_delta", 1101, "no_gate", ["br-abl-no-gate-1101"]),
        ("gated_delta", 1101, "l1_norm", ["br-abl-l1-norm-1101"]),
    ]
    summary_rows = []
    milestone_rows = []
    for arch, seed, ablation, run_ids in runs:
        final_run = run_ids[-1]
        res = _load(final_run)
        c = res["completed"][0]
        req = _load(final_run, "request.json")
        # Gather all dev events across original + resumed runs (dedup by step).
        devs = {}
        swa_backends = None
        for rid in run_ids:
            for ev in _events(rid):
                if ev.get("event") == "dev":
                    devs[ev["step"]] = ev["metrics"]
                elif ev.get("event") == "swa":
                    swa_backends = ev.get("backends")
        # Count gradient clipping across jsonl step logs.
        clipped = total_steps = 0
        seen_steps = set()
        for rid in run_ids:
            for p in sorted((ART / rid).glob("*.jsonl")):
                if p.name == "events.jsonl":
                    continue
                for line in p.read_text().splitlines():
                    row = json.loads(line)
                    s = row["step"]
                    if s not in seen_steps:
                        seen_steps.add(s)
                        total_steps += 1
                        clipped += int(bool(row.get("clipped", False)))
        final_step = max(devs) if devs else c["train_tokens"] // 32768
        final_dev = devs.get(final_step, {})
        summary_rows.append(
            dict(
                arch=arch,
                seed=seed,
                ablation=ablation,
                run_id=final_run,
                parameters=c["parameters"],
                steps=total_steps,
                train_tokens=c["train_tokens"],
                final_dev_nll=round(final_dev.get("nll", float("nan")), 6),
                final_dev_ppl=round(final_dev.get("ppl", float("nan")), 4),
                final_dev_bpb=round(final_dev.get("bits_per_byte", float("nan")), 6),
                clipped_steps=clipped,
                clip_rate=round(clipped / max(total_steps, 1), 6),
                steady_tokens_s=round(c["steady"]["tokens_s"], 1),
                steady_median_ms=round(c["steady"]["median_ms"], 3),
                peak_reserved_gib=round(c["reserved"] / (2**30), 3),
                source_sha256=req["source_sha256"],
                data_sha256=c["data_sha256"],
                weight_sha256=c["weight_sha256"],
                swa_backends=",".join(swa_backends) if swa_backends else "",
            )
        )
        for step in sorted(devs):
            m = devs[step]
            milestone_rows.append(
                dict(
                    arch=arch,
                    seed=seed,
                    ablation=ablation,
                    step=step,
                    tokens=step * 32768,
                    nll=round(m["nll"], 6),
                    ppl=round(m["ppl"], 4),
                    bits_per_byte=round(m["bits_per_byte"], 6),
                )
            )
    _write_csv(OUT / "lm_training.csv", summary_rows, list(summary_rows[0].keys()))
    _write_csv(
        OUT / "lm_dev_milestones.csv", milestone_rows, list(milestone_rows[0].keys())
    )
    return dict(training=summary_rows, milestones=milestone_rows)


def export_lm_eval() -> dict:
    eval_a = _load("br-eval-lm-a")
    eval_b = _load("br-eval-lm-b")
    ret4k_a = _load("br-eval-ret4k8k-a")
    ret4k_b = _load("br-eval-ret4k8k-b")

    all_lm = eval_a["completed"] + eval_b["completed"]
    lm_by_key = {(c["arch"], c["seed"]): c for c in all_lm}

    # Export per-document FineWeb-Edu test NLL sums (compact gzipped arrays).
    doc_ids = None
    doc_tokens = None
    nll_by_model = {}
    for run_id, group in [
        ("br-eval-lm-a", eval_a["completed"]),
        ("br-eval-lm-b", eval_b["completed"]),
    ]:
        for c in group:
            stem = c["model"]
            rows = [
                json.loads(line)
                for line in (ART / run_id / f"{stem}-fineweb-test.jsonl")
                .read_text()
                .splitlines()
            ]
            ids = [r["doc_id"] for r in rows]
            toks = [r["tokens"] for r in rows]
            if doc_ids is None:
                doc_ids, doc_tokens = ids, toks
            else:
                assert ids == doc_ids and toks == doc_tokens
            nll_by_model[stem] = [r["nll_sum"] for r in rows]

    _write_gz_json(
        OUT / "fineweb_test_docs.json.gz",
        dict(doc_ids=doc_ids, tokens=doc_tokens, nll_sums=nll_by_model),
    )

    seeds = [1101, 1202, 1303]
    gdn_mat = np.array(
        [nll_by_model[f"gated_delta-{s}"] for s in seeds], dtype=np.float64
    )
    del_mat = np.array([nll_by_model[f"delta-{s}"] for s in seeds], dtype=np.float64)
    tok_arr = np.array(doc_tokens, dtype=np.float64)
    primary = multi_seed_bootstrap(
        gdn_mat, del_mat, tok_arr, n_resamples=10000, seed=7401
    )
    primary["documents"] = len(doc_ids)
    primary["total_tokens"] = int(tok_arr.sum())
    primary["eps"] = 0.005

    # Seed-1101 pairwise comparisons vs Full GDN on FineWeb-Edu test.
    seed1101_pairs = {}
    for other in ("delta", "gated_add", "softmax", "hybrid_h1"):
        seed1101_pairs[f"gated_delta-{other}"] = paired_doc_bootstrap(
            nll_by_model["gated_delta-1101"],
            nll_by_model[f"{other}-1101"],
            tok_arr,
            n_resamples=10000,
            seed=7401,
        )

    # Curated LM evaluation table across all 9 models.
    eval_rows = []
    long_rows = []
    order = [
        ("gated_delta", 1101),
        ("gated_delta", 1202),
        ("gated_delta", 1303),
        ("delta", 1101),
        ("delta", 1202),
        ("delta", 1303),
        ("gated_add", 1101),
        ("softmax", 1101),
        ("hybrid_h1", 1101),
    ]
    for arch, seed in order:
        c = lm_by_key[(arch, seed)]
        fw, w2, w103, lam = (
            c["fineweb_test"],
            c["wikitext2"],
            c["wikitext103"],
            c["lambada"],
        )
        eval_rows.append(
            dict(
                arch=arch,
                seed=seed,
                fineweb_nll=round(fw["nll"], 6),
                fineweb_ppl=round(fw["ppl"], 4),
                fineweb_bpb=round(fw["bits_per_byte"], 6),
                wikitext2_nll=round(w2["nll"], 6),
                wikitext2_ppl=round(w2["ppl"], 4),
                wikitext103_nll=round(w103["nll"], 6),
                wikitext103_ppl=round(w103["ppl"], 4),
                lambada_nll=round(lam["target_nll"], 6),
                lambada_ppl=round(lam["target_ppl"], 4),
                lambada_greedy_acc=round(lam["greedy_acc"], 6),
                lambada_tf_acc=round(lam["tf_acc"], 6),
                lambada_coverage=round(lam["coverage"], 6),
            )
        )
        for ds in ("pg19", "qasper"):
            d = c[ds]
            pa, pb = d["protocol_a"], d["protocol_b"]
            long_rows.append(
                dict(
                    dataset=ds,
                    passed=d["passed"],
                    documents=d["documents"],
                    arch=arch,
                    seed=seed,
                    nll_2k=round(pa["nll"]["2k"], 6),
                    nll_4k=round(pa["nll"]["4k"], 6),
                    nll_8k=round(pa["nll"]["8k"], 6),
                    diff_4k_2k=round(pa["diffs"]["4k-2k"], 6),
                    diff_8k_2k=round(pa["diffs"]["8k-2k"], 6),
                    diff_8k_4k=round(pa["diffs"]["8k-4k"], 6),
                    ci_8k_2k_low=round(pa["paired"]["8k-2k"]["ci_low"], 6),
                    ci_8k_2k_high=round(pa["paired"]["8k-2k"]["ci_high"], 6),
                    bin_0_2k=round(pb["bin_nll"][0], 6),
                    bin_2_4k=round(pb["bin_nll"][1], 6),
                    bin_4_6k=round(pb["bin_nll"][2], 6),
                    bin_6_8k=round(pb["bin_nll"][3], 6),
                )
            )
    _write_csv(OUT / "lm_eval_summary.csv", eval_rows, list(eval_rows[0].keys()))
    _write_csv(OUT / "long_context.csv", long_rows, list(long_rows[0].keys()))
    _write_json(
        OUT / "lm_primary_endpoint.json",
        dict(primary=primary, seed1101_pairs=seed1101_pairs),
    )

    # Retrieval 1K/2K + 4K/8K unified table (seed 1101, 5 architectures).
    ret_rows = []
    ret_depth_rows = []
    ret_map = {}
    for c in all_lm:
        if c.get("run_retrieval"):
            ret_map.setdefault(c["arch"], {}).update(c["retrieval"]["by_length"])
    for c in ret4k_a["completed"] + ret4k_b["completed"]:
        ret_map.setdefault(c["arch"], {}).update(c["retrieval"]["by_length"])

    for arch in ("gated_delta", "delta", "gated_add", "softmax", "hybrid_h1"):
        for length in ("1024", "2048", "4096", "8192"):
            m = ret_map[arch][length]
            ret_rows.append(
                dict(
                    arch=arch,
                    length=int(length),
                    count=m["count"],
                    greedy_hits=m["hits"],
                    greedy_acc=round(m["exact_match"], 6),
                    main_top1=round(m["main"]["top1"], 6),
                    main_mrr=round(m["main"]["mrr"], 6),
                    main_margin=round(m["main"]["margin"], 4),
                    no_needle_top1=round(m["no_needle"]["top1"], 6),
                    no_needle_margin=round(m["no_needle"]["margin"], 4),
                    keyed_full_top1=round(m["keyed_full"]["top1"], 6),
                    keyed_perm_top1=round(m["keyed_permuted"]["top1"], 6),
                    keyed_perm_follow=round(m["keyed_permuted"]["follow_rate"], 6),
                )
            )
            for depth, dm in m["by_depth"].items():
                ret_depth_rows.append(
                    dict(
                        arch=arch,
                        length=int(length),
                        depth=float(depth),
                        greedy_acc=round(dm["exact_match"], 6),
                        main_top1=round(dm["main"]["top1"], 6),
                        main_margin=round(dm["main"]["margin"], 4),
                        no_needle_top1=round(dm["no_needle"]["top1"], 6),
                        keyed_perm_follow=round(dm["keyed_permuted"]["follow_rate"], 6),
                    )
                )
    _write_csv(OUT / "retrieval_summary.csv", ret_rows, list(ret_rows[0].keys()))
    _write_csv(
        OUT / "retrieval_by_depth.csv", ret_depth_rows, list(ret_depth_rows[0].keys())
    )
    return dict(primary=primary, eval_rows=eval_rows, ret_rows=ret_rows)


def export_recall_v2() -> dict:
    # 1. Diagnostic br-recall-v2-4101 final dev metrics (honest negative control).
    diag_rows = []
    if (ART / "br-recall-v2-4101" / "events.jsonl").exists():
        evs = _events("br-recall-v2-4101")
        for arch in ("add", "gated_add", "delta", "gated_delta", "softmax"):
            devs = [
                e
                for e in evs
                if e.get("event") == "dev" and e.get("model") == f"{arch}-4101"
            ]
            if devs:
                last = devs[-1]
                met = last["metrics"]
                d2 = met["lengths"]["2048"]
                diag_rows.append(
                    dict(
                        protocol="recall_v2_diagnostic",
                        arch=arch,
                        seed=4101,
                        step=last["step"],
                        clip_rate=round(met["clip_rate"], 4),
                        l2048_ordinary=round(d2["ordinary"], 4),
                        l2048_rewrite=round(d2["rewrite"], 4),
                        l2048_single_unknown=round(d2["single_unknown"], 4),
                        l2048_repeat_unknown=round(d2["repeat_unknown"], 4),
                        l2048_single_new=round(d2["single_new"], 4),
                        l2048_repeat_new=round(d2["repeat_new"], 4),
                        l2048_false_unknown=round(d2["false_unknown"], 4),
                    )
                )
        if diag_rows:
            _write_csv(
                OUT / "recall_v2_diagnostic.csv", diag_rows, list(diag_rows[0].keys())
            )

    # 2. Final recall_v2b 15-checkpoint evaluation.
    ev = _load("br-eval-recall-v2b")
    grid_rows = []
    pressure_rows = []
    diversity_rows = []
    auc_rows = []
    pairs_packed = {}  # arch -> seed -> {m_d: [joint_all4...]}

    for c in ev["completed"]:
        arch, seed = c["arch"], c["seed"]
        for g in c["test_grid"]:
            grid_rows.append(
                dict(
                    arch=arch,
                    seed=seed,
                    keys=g["keys"],
                    length=g["length"],
                    kind=g["kind"],
                    length_ood=g["length_ood"],
                    accuracy=round(g["accuracy"], 6),
                    single_unknown=round(g.get("single_unknown", -1.0), 6),
                    repeat_unknown=round(g.get("repeat_unknown", -1.0), 6),
                    single_new=round(g.get("single_new", -1.0), 6),
                    repeat_new=round(g.get("repeat_new", -1.0), 6),
                    false_unknown=round(g.get("false_unknown", -1.0), 6),
                )
            )
        auc_rows.append(
            dict(
                arch=arch,
                seed=seed,
                auc=round(c["pressure_auc"]["auc"], 6),
                equal_weight_mean=round(c["pressure_auc"]["equal_weight_mean"], 6),
            )
        )
        for m_str, stats in c["pressure_by_m"].items():
            pressure_rows.append(
                dict(
                    arch=arch,
                    seed=seed,
                    m=int(m_str),
                    diversity=32,
                    joint_all4=round(stats["joint_all4"], 6),
                    b_keep=round(stats["b_keep"], 6),
                    a_new_ok=round(stats["a_new_ok"], 6),
                    a_old_err=round(stats["a_old_err"], 6),
                    false_unk=round(stats["false_unk"], 6),
                )
            )
        for d_str, stats in c["diversity_control"].items():
            diversity_rows.append(
                dict(
                    arch=arch,
                    seed=seed,
                    m=128,
                    diversity=int(d_str),
                    b_keep=round(stats["b_keep"], 6),
                    joint_all4=round(stats["joint_all4"], 6),
                )
            )
        # Pack binary joint_all4 [4, 512] for m=0,32,128,384 (diversity=32) for exact bootstrap replay.
        p_path = ART / "br-eval-recall-v2b" / f"{arch}-{seed}-pressure.jsonl"
        arr = np.zeros((4, 512), dtype=np.int8)
        m_idx = {0: 0, 32: 1, 128: 2, 384: 3}
        for line in p_path.read_text().splitlines():
            row = json.loads(line)
            if row["diversity"] == 32:
                arr[m_idx[row["m"]], row["pair"]] = row["joint_all4"]
        pairs_packed.setdefault(arch, {})[str(seed)] = arr.tolist()

    _write_csv(OUT / "recall_v2b_test_grid.csv", grid_rows, list(grid_rows[0].keys()))
    _write_csv(
        OUT / "recall_v2b_pressure.csv", pressure_rows, list(pressure_rows[0].keys())
    )
    _write_csv(
        OUT / "recall_v2b_diversity.csv", diversity_rows, list(diversity_rows[0].keys())
    )
    _write_csv(OUT / "recall_v2b_auc.csv", auc_rows, list(auc_rows[0].keys()))
    _write_gz_json(OUT / "recall_v2b_pressure_pairs.json.gz", pairs_packed)

    # Compute exact synchronous bootstrap contrasts (seed=7404, 10000 resamples).
    seeds_str = ("4101", "4202", "4303")
    contrasts = {}
    for a, b in [
        ("gated_delta", "delta"),
        ("gated_delta", "gated_add"),
        ("gated_delta", "add"),
        ("delta", "gated_add"),
        ("delta", "add"),
    ]:
        ga = np.array([pairs_packed[a][s] for s in seeds_str], dtype=np.float64)
        gb = np.array([pairs_packed[b][s] for s in seeds_str], dtype=np.float64)
        contrasts[f"{a}_minus_{b}"] = paired_pressure_auc_bootstrap(
            ga, gb, n_resamples=10000, seed=7404
        )
    _write_json(OUT / "recall_v2b_contrasts.json", contrasts)
    return contrasts


def export_sys_125m() -> dict | None:
    p_base = ART / "br-sys-125m" / "result.json"
    p_p3 = ART / "br-p3-b-r2" / "result.json"
    if not p_base.exists():
        return None
    base = json.loads(p_base.read_text())
    rows = []
    for shape in base["completed"]:
        for c in shape["cells"]:
            rows.append(
                dict(
                    run_id="br-sys-125m",
                    batch=c["batch"],
                    length=c["length"],
                    arch=c["arch"],
                    tier=c["tier"],
                    op=c["op"],
                    status=c["status"],
                    correctness=c["correctness"],
                    reason=c.get("reason") or "",
                    warmup_reps=c["warmup_reps"],
                    wall_reps=c["wall_reps"],
                    event_reps=c["event_reps"],
                    wall_median_ms=c["wall_median_ms"],
                    wall_p95_ms=c["wall_p95_ms"],
                    event_median_ms=c["event_median_ms"],
                    event_p95_ms=c["event_p95_ms"],
                    tokens_s=c["tokens_s"],
                    ms_per_token_per_seq=c["ms_per_token_per_seq"],
                    speedup_vs_prev_tier=c["speedup_vs_prev_tier"],
                    peak_allocated=c["peak_allocated"],
                    peak_reserved=c["peak_reserved"],
                    static_pool_bytes=c["static_pool_bytes"],
                    reserved_pool_bytes=c["reserved_pool_bytes"],
                    logical_cache_bytes=c["logical_cache_bytes"],
                    snapshot_location=c.get("snapshot_location") or "",
                    snapshot_in_peak=c.get("snapshot_in_peak", False),
                    cold_ms=c["cold_ms"],
                    compile_ms=c["compile_ms"],
                    graph_capture_ms=c["graph_capture_ms"],
                    first_replay_ms=c["first_replay_ms"],
                    graph_pool_bytes=c["graph_pool_bytes"],
                    host_enqueue_median_ms=c.get("host_enqueue_median_ms"),
                    dynamic_allocations_per_call=c.get("dynamic_allocations_per_call"),
                    total_seconds=c["total_seconds"],
                )
            )
    _write_csv(OUT / "sys_125m_cells.csv", rows, list(rows[0].keys()))
    # Export P3-B 125M E0 endpoint measurements (all 3 archs, B=1,8 x L=2K,32K) separately.
    p3_rows = []
    if p_p3.exists():
        p3 = json.loads(p_p3.read_text())
        for comp in p3["completed"]:
            arch = comp["model"].rsplit("-", 1)[0]
            for cell in comp.get("system_pilot", []):
                p3_rows.append(
                    dict(
                        run_id="br-p3-b-r2",
                        arch=arch,
                        batch=cell["batch"],
                        length=cell["length"],
                        status=cell["status"],
                        logical_cache_bytes=cell.get("cache_bytes"),
                        prefill_ms=cell["prefill"]["median_ms"],
                        decode_1_ms=cell["decode_1"]["median_ms"],
                        decode_128_ms=cell["decode_128"]["median_ms"],
                        peak_allocated=cell["peak_allocated"],
                        peak_reserved=cell["peak_reserved"],
                    )
                )
        if p3_rows:
            _write_csv(
                OUT / "sys_125m_p3_endpoints.csv", p3_rows, list(p3_rows[0].keys())
            )
    # Record the 12-layer BF16 drift diagnostic from br-sys-125m-dec.
    drift_diag = {}
    p_dec = ART / "br-sys-125m-dec" / "result.json"
    if p_dec.exists():
        dec = json.loads(p_dec.read_text())
        s0 = dec["completed"][0]["cells"]
        for arch in ("gated_delta", "hybrid_h1"):
            e0 = next(
                c
                for c in s0
                if c["arch"] == arch and c["tier"] == "E0" and c["op"] == "decode_1"
            )
            e1 = next(
                c
                for c in s0
                if c["arch"] == arch and c["tier"] == "E1" and c["op"] == "decode_1"
            )
            e2 = next(
                c
                for c in s0
                if c["arch"] == arch and c["tier"] == "E2" and c["op"] == "decode_1"
            )
            drift_diag[arch] = dict(e0=e0["reason"], e1=e1["reason"], e2=e2["reason"])
    _write_json(
        OUT / "sys_125m_meta.json",
        dict(
            run_id="br-sys-125m",
            status=base["status"],
            seconds=base["seconds"],
            env=base["env"],
            cells=len(rows),
            passed=sum(r["status"] == "ok" for r in rows),
            na=sum(r["status"] == "na" for r in rows),
            oom=sum(r["status"] == "oom" for r in rows),
            failed=sum(r["status"] == "failed" for r in rows),
            p3_endpoints=len(p3_rows),
            bf16_drift_diagnostic=drift_diag,
        ),
    )
    return dict(
        cells=len(rows),
        passed=sum(r["status"] == "ok" for r in rows),
        p3_endpoints=len(p3_rows),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lm_tr = export_lm_training()
    lm_ev = export_lm_eval()
    rec = export_recall_v2()
    sys_info = export_sys_125m()
    print(
        f"Exported B-R results to {OUT}: "
        f"lm_runs={len(lm_tr['training'])}, primary_tier={lm_ev['primary']['tier']}, "
        f"recall_gdn_minus_delta={rec['gated_delta_minus_delta']['mean']:+.4f}, "
        f"sys_125m={sys_info}"
    )


if __name__ == "__main__":
    main()
