"""Publication-grade figures for B-R from curated results/br/ tables only.

Requires only numpy and matplotlib (no GPU, no weights, no raw datasets).
Outputs both vector PDF (for docs/report.tex) and 220-DPI PNG (for README.md).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "br"

# Palette synchronized with docs/report.tex
INK = "#132E44"
TEAL = "#007D77"
RUST = "#BD4D29"
GOLD = "#C78B1E"
SLATE = "#506779"
VIOLET = "#6A4C93"
LIGHT = "#DBE6EC"
PANEL = "#F3F8F8"

ARCH_STYLE = {
    "gated_delta": ("Full GDN", TEAL, "-", "o"),
    "delta": ("DeltaNet", RUST, "--", "s"),
    "gated_add": ("Gated Add", GOLD, "-.", "^"),
    "hybrid_h1": ("Hybrid H1", VIOLET, "-", "D"),
    "softmax": ("Softmax", SLATE, ":", "v"),
    "add": ("Add", "#8C9AA8", ":", "P"),
}


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "DejaVu Sans",
                "Noto Sans CJK SC",
                "Arial",
            ],
            "axes.edgecolor": LIGHT,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "text.color": INK,
            "grid.color": LIGHT,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": LIGHT,
            "legend.fontsize": 8.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_csv(name: str) -> list[dict]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig1_lm_primary(out_dir: Path) -> None:
    milestones = _read_csv("lm_dev_milestones.csv")
    eval_rows = _read_csv("lm_eval_summary.csv")
    primary = json.loads((RESULTS / "lm_primary_endpoint.json").read_text())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Dev NLL curves across 40M..400M tokens
    for arch in ("hybrid_h1", "gated_delta", "gated_add", "delta", "softmax"):
        label, color, ls, mk = ARCH_STYLE[arch]
        sub = [r for r in milestones if r["arch"] == arch and r["ablation"] == "none"]
        steps = sorted(
            {
                int(r["step"])
                for r in sub
                if int(r["step"]) in (1221, 3052, 6104, 9155, 12207)
            }
        )
        xs = [s * 32768 / 1e6 for s in steps]
        means, lows, highs = [], [], []
        for s in steps:
            vals = [float(r["nll"]) for r in sub if int(r["step"]) == s]
            means.append(np.mean(vals))
            lows.append(np.min(vals))
            highs.append(np.max(vals))
        tag = (
            f"{label} (3 seeds)"
            if arch in ("gated_delta", "delta")
            else f"{label} (1101)"
        )
        ax1.plot(xs, means, color=color, ls=ls, marker=mk, ms=4.8, lw=1.9, label=tag)
        if arch in ("gated_delta", "delta"):
            ax1.fill_between(xs, lows, highs, color=color, alpha=0.14, lw=0)

    ax1.set_title("(a) FineWeb-Edu 50M Dev NLL Trajectory (400M Tokens)")
    ax1.set_xlabel("Training Tokens (Millions)")
    ax1.set_ylabel("Dev NLL (nat / content token)")
    ax1.set_xlim(30, 415)
    ax1.set_ylim(3.12, 4.08)
    ax1.grid(True, linestyle="--")
    ax1.legend(loc="upper right", ncol=1)

    # Panel (b): Test NLL across 5 archs + Primary Endpoint Tier I inset box
    archs_order = ["hybrid_h1", "gated_delta", "gated_add", "delta", "softmax"]
    y_pos = np.arange(len(archs_order))
    for i, arch in enumerate(archs_order):
        label, color, _, mk = ARCH_STYLE[arch]
        vals = [float(r["fineweb_nll"]) for r in eval_rows if r["arch"] == arch]
        mean = float(np.mean(vals))
        ax2.barh(
            i,
            mean - 3.08,
            left=3.08,
            height=0.52,
            color=color,
            alpha=0.82,
            edgecolor=INK,
            lw=0.6,
        )
        for v in vals:
            ax2.scatter(v, i, color="white", edgecolor=INK, s=26, zorder=4, lw=0.9)
        ppl = np.exp(mean)
        ax2.text(
            max(vals) + 0.003,
            i,
            f"{mean:.4f} (PPL {ppl:.2f})",
            va="center",
            ha="left",
            fontsize=8.2,
            color=INK,
            fontweight="bold" if arch in ("gated_delta", "hybrid_h1") else "normal",
        )

    p = primary["primary"]
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([ARCH_STYLE[a][0] for a in archs_order], fontweight="bold")
    ax2.set_ylim(6.35, -0.6)
    ax2.set_xlim(3.08, 3.295)
    ax2.set_xlabel("FineWeb-Edu Test NLL (4,206 docs; lower is better)")
    ax2.set_title("(b) Final Test NLL & Primary Endpoint (Tier I)")
    ax2.grid(True, axis="x", linestyle="--")

    box = (
        f"Primary Endpoint (GDN − DeltaNet, 3 seeds): "
        f"Mean Δ = {p['mean']:+.5f} ± {p['sd']:.5f} nat/tok\n"
        f"Seeds: {', '.join(f'{d:+.4f}' for d in p['per_seed'])}  |  "
        f"95% Boot CI: [{p['ci_low']:+.5f}, {p['ci_high']:+.5f}]  →  TIER {p['tier']}"
    )
    ax2.text(
        0.50,
        0.035,
        box,
        transform=ax2.transAxes,
        fontsize=7.3,
        va="bottom",
        ha="center",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PANEL, edgecolor=TEAL, lw=1.0),
    )

    _save(fig, out_dir, "br_fig1_lm_primary")


def fig2_external_ablation(out_dir: Path) -> None:
    milestones = _read_csv("lm_dev_milestones.csv")
    training = _read_csv("lm_training.csv")
    eval_rows = _read_csv("lm_eval_summary.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.0, 1.05]}
    )
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Table S.1 80M Early Single-Factor Ablations (step 2441)
    base_nll = float(
        next(
            r["nll"]
            for r in milestones
            if r["arch"] == "gated_delta"
            and int(r["seed"]) == 1101
            and r["ablation"] == "none"
            and int(r["step"]) == 2441
        )
    )
    abls = [
        ("no_conv", "w/o Conv\n(−0.12%)", RUST),
        ("no_gate", "w/o Gate\n(−5.24%*)", GOLD),
        ("l1_norm", "L1 Norm\n(0.00%)", SLATE),
    ]
    deltas, clips = [], []
    for key, _, _ in abls:
        row = next(r for r in training if r["ablation"] == key)
        deltas.append(float(row["final_dev_nll"]) - base_nll)
        clips.append(int(row["clipped_steps"]))

    x = np.arange(len(abls))
    bars = ax1.bar(
        x,
        deltas,
        width=0.52,
        color=[c for _, _, c in abls],
        edgecolor=INK,
        lw=0.7,
        alpha=0.88,
    )
    for bar, d, cl in zip(bars, deltas, clips):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            d + 0.0025,
            f"+{d:.4f} nat\n(clip {cl})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=INK,
        )
    ax1.axhline(0, color=INK, lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in abls], fontsize=8.1)
    ax1.set_ylabel("Δ Dev NLL vs Full GDN @ 80M (nat)")
    ax1.set_ylim(0, 0.118)
    ax1.set_title("(a) Table S.1 Early Ablations (Step 2,441)")
    ax1.grid(True, axis="y", linestyle="--")
    ax1.text(
        0.97,
        0.95,
        f"Full GDN @ 80M:\nNLL {base_nll:.4f}\nclip 35/2441\n*−2.62M params",
        transform=ax1.transAxes,
        va="top",
        ha="right",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL, edgecolor=LIGHT),
    )

    # Panel (b): WikiText-2 & WikiText-103 PPL (note 62/62 intersection)
    archs = ["hybrid_h1", "gated_delta", "gated_add", "softmax", "delta"]
    y = np.arange(len(archs))
    for i, a in enumerate(archs):
        label, color, _, _ = ARCH_STYLE[a]
        w2 = [float(r["wikitext2_ppl"]) for r in eval_rows if r["arch"] == a]
        m = float(np.mean(w2))
        ax2.barh(
            i,
            m - 32,
            left=32,
            height=0.52,
            color=color,
            alpha=0.84,
            edgecolor=INK,
            lw=0.6,
        )
        for v in w2:
            ax2.scatter(v, i, color="white", edgecolor=INK, s=22, zorder=4, lw=0.8)
        ax2.text(
            max(w2) + 0.25, i, f"{m:.2f}", va="center", fontsize=8.2, fontweight="bold"
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([ARCH_STYLE[a][0] for a in archs])
    ax2.invert_yaxis()
    ax2.set_xlim(32, 43.2)
    ax2.set_xlabel("WikiText-2 / 103 Test PPL (62/62 identical docs)")
    ax2.set_title("(b) WikiText Zero-Shot PPL")
    ax2.grid(True, axis="x", linestyle="--")

    # Panel (c): LAMBADA Target PPL vs Greedy Exact Match (5,153/5,153)
    for a in archs:
        label, color, _, mk = ARCH_STYLE[a]
        rows = [r for r in eval_rows if r["arch"] == a]
        ppls = [float(r["lambada_ppl"]) for r in rows]
        accs = [100 * float(r["lambada_greedy_acc"]) for r in rows]
        ax3.scatter(
            ppls,
            accs,
            color=color,
            marker=mk,
            s=56,
            edgecolor=INK,
            lw=0.7,
            label=label,
            zorder=4,
        )
        if len(rows) > 1:
            ax3.plot(ppls, accs, color=color, lw=1.0, alpha=0.5)
    ax3.set_xlabel("LAMBADA Target PPL (lower is better)")
    ax3.set_ylabel("Greedy Exact Match (%)")
    ax3.set_title("(c) LAMBADA (5,153/5,153, 100% cov.)")
    ax3.grid(True, linestyle="--")
    ax3.legend(loc="lower left", fontsize=7.6)

    _save(fig, out_dir, "br_fig2_external_ablation")


def fig3_long_context(out_dir: Path) -> None:
    rows = _read_csv("long_context.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8))
    fig.subplots_adjust(wspace=0.26, hspace=0.34)

    datasets = [
        ("pg19", "PG-19 (95 books, PASS ≥64)", 0),
        ("qasper", "Qasper (44 papers, passed=false <64)", 1),
    ]
    archs = ["gated_delta", "hybrid_h1", "gated_add", "delta", "softmax"]

    for ds, title, col in datasets:
        # Top row: Protocol A same-target ΔNLL vs 2K
        ax_top = axes[0, col]
        xs_a = [2, 4, 8]
        for a in archs:
            label, color, ls, mk = ARCH_STYLE[a]
            sub = [r for r in rows if r["dataset"] == ds and r["arch"] == a]
            ys = [
                0.0,
                float(np.mean([float(r["diff_4k_2k"]) for r in sub])),
                float(np.mean([float(r["diff_8k_2k"]) for r in sub])),
            ]
            ax_top.plot(
                xs_a, ys, color=color, ls=ls, marker=mk, ms=5.2, lw=1.9, label=label
            )
        ax_top.axhline(0.0, color=INK, lw=0.8, alpha=0.6)
        ax_top.set_xticks(xs_a)
        ax_top.set_xticklabels(["2K (ref)", "4K (2×)", "8K (4×)"])
        ax_top.set_ylabel("Protocol A: ΔNLL vs 2K (same last 512 tok)")
        ax_top.set_title(f"{title} — Protocol A")
        ax_top.grid(True, linestyle="--")
        ax_top.legend(loc="upper left", fontsize=7.8)

        # Inset zoom for the 4 non-Softmax models at 8K
        ax_in = ax_top.inset_axes([0.46, 0.36, 0.50, 0.44])
        for a in archs[:-1]:
            _, color, ls, mk = ARCH_STYLE[a]
            sub = [r for r in rows if r["dataset"] == ds and r["arch"] == a]
            ys = [
                0.0,
                float(np.mean([float(r["diff_4k_2k"]) for r in sub])),
                float(np.mean([float(r["diff_8k_2k"]) for r in sub])),
            ]
            ax_in.plot(xs_a, ys, color=color, ls=ls, marker=mk, ms=3.8, lw=1.5)
        ax_in.axhline(0.0, color=INK, lw=0.6, alpha=0.6)
        ax_in.set_xticks(xs_a)
        ax_in.set_xticklabels(["2K", "4K", "8K"], fontsize=7.0)
        ax_in.tick_params(axis="y", labelsize=7.0)
        ax_in.set_title("Zoom (excl. Softmax)", fontsize=7.5, pad=2)
        ax_in.grid(True, linestyle=":")

        # Bottom row: Protocol B 4-bin position NLL
        ax_bot = axes[1, col]
        xs_b = np.arange(4)
        for a in archs:
            label, color, ls, mk = ARCH_STYLE[a]
            sub = [r for r in rows if r["dataset"] == ds and r["arch"] == a]
            ys = [
                float(np.mean([float(r[k]) for r in sub]))
                for k in ("bin_0_2k", "bin_2_4k", "bin_4_6k", "bin_6_8k")
            ]
            ax_bot.plot(
                xs_b, ys, color=color, ls=ls, marker=mk, ms=5.2, lw=1.9, label=label
            )
        ax_bot.set_xticks(xs_b)
        ax_bot.set_xticklabels(["0–2K", "2–4K", "4–6K", "6–8K"])
        ax_bot.set_xlabel("Continuous Forward Position Bin")
        ax_bot.set_ylabel("Protocol B: Bin NLL (nat / token)")
        ax_bot.set_title(f"{title} — Protocol B")
        ax_bot.grid(True, linestyle="--")

    _save(fig, out_dir, "br_fig3_long_context")


def fig4_retrieval_1k8k(out_dir: Path) -> None:
    summ = _read_csv("retrieval_summary.csv")
    depth_rows = _read_csv("retrieval_by_depth.csv")

    fig = plt.figure(figsize=(12.4, 5.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.42)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28)
    bot = outer[1].subgridspec(1, 5, wspace=0.18)

    ax_c = fig.add_subplot(top[0, 0])
    ax_g = fig.add_subplot(top[0, 1])

    lengths = [1024, 2048, 4096, 8192]
    xs = np.arange(len(lengths))
    for arch in ("gated_delta", "delta", "gated_add", "hybrid_h1", "softmax"):
        label, color, ls, mk = ARCH_STYLE[arch]
        sub = {int(r["length"]): r for r in summ if r["arch"] == arch}
        c_ys = [100 * float(sub[L]["main_top1"]) for L in lengths]
        g_ys = [100 * float(sub[L]["greedy_acc"]) for L in lengths]
        ax_c.plot(xs, c_ys, color=color, ls=ls, marker=mk, ms=5.5, lw=2.0, label=label)
        ax_g.plot(xs, g_ys, color=color, ls=ls, marker=mk, ms=5.5, lw=2.0, label=label)

    ax_c.axhline(6.25, color=SLATE, ls=":", lw=1.0, label="Chance (1/16 = 6.25%)")
    ax_c.axvline(1.5, color=RUST, ls="--", lw=1.0, alpha=0.55)
    ax_c.text(1.55, 52, "Train len\n2048 →", fontsize=7.6, color=RUST)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(["1K", "2K", "4K", "8K"])
    ax_c.set_ylabel("16-Cand Cond-LL Top-1 (%)")
    ax_c.set_ylim(-4, 108)
    ax_c.set_title("(a) 16-Candidate Conditional Likelihood (1K–8K, Seed 1101)")
    ax_c.grid(True, linestyle="--")
    ax_c.legend(loc="lower left", ncol=2, fontsize=7.6)

    ax_g.axvline(1.5, color=RUST, ls="--", lw=1.0, alpha=0.55)
    ax_g.set_xticks(xs)
    ax_g.set_xticklabels(["1K", "2K", "4K", "8K"])
    ax_g.set_ylabel("S-NIAH-1 Greedy Exact (%)")
    ax_g.set_ylim(-4, 105)
    ax_g.set_title("(b) Greedy Generation (Memory vs Decoding)")
    ax_g.grid(True, linestyle="--")
    ax_g.text(
        0.48,
        0.65,
        "GDN / Delta / Gated Add:\n0% greedy (background\nrepetition trap) despite\n100% GDN/Delta cond-LL",
        transform=ax_g.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL, edgecolor=LIGHT),
    )

    # Bottom row: 5 Depth × Length heatmaps (16-cand top-1 %)
    depths = [0.10, 0.35, 0.65, 0.90]
    for idx, arch in enumerate(
        ("gated_delta", "delta", "gated_add", "hybrid_h1", "softmax")
    ):
        ax = fig.add_subplot(bot[0, idx])
        mat = np.zeros((len(depths), len(lengths)))
        for r in depth_rows:
            if r["arch"] == arch:
                mat[
                    depths.index(float(r["depth"])), lengths.index(int(r["length"]))
                ] = 100 * float(r["main_top1"])
        ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        for r_i in range(len(depths)):
            for c_i in range(len(lengths)):
                v = mat[r_i, c_i]
                ax.text(
                    c_i,
                    r_i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if v >= 58 else INK,
                    fontweight="bold" if v >= 95 else "normal",
                )
        ax.set_xticks(range(4))
        ax.set_xticklabels(["1K", "2K", "4K", "8K"], fontsize=7.6)
        ax.set_yticks(range(4))
        ax.set_yticklabels(
            ["10%", "35%", "65%", "90%"] if idx == 0 else [], fontsize=7.6
        )
        if idx == 0:
            ax.set_ylabel("Needle Depth")
        ax.set_title(ARCH_STYLE[arch][0], fontsize=9.0, fontweight="bold")
        if arch == "hybrid_h1":
            ax.set_xlabel("SWA W=1024 boundary", fontsize=7.4, color=VIOLET)

    _save(fig, out_dir, "br_fig4_retrieval_1k8k")


def fig5_recall_v2b(out_dir: Path) -> None:
    pressure = _read_csv("recall_v2b_pressure.csv")
    diversity = _read_csv("recall_v2b_diversity.csv")
    grid = _read_csv("recall_v2b_test_grid.csv")
    contrasts = json.loads((RESULTS / "recall_v2b_contrasts.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.05))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): L=4096 OOD Test Grid (Ordinary / Rewrite / RESET 4-cell)
    archs4 = ["gated_delta", "delta", "gated_add", "add"]
    x = np.arange(len(archs4))
    w = 0.27
    kinds = [
        ("ordinary", "Ordinary", TEAL),
        ("rewrite", "Rewrite", GOLD),
        ("reset", "RESET (4-cell)", RUST),
    ]
    for k_i, (kind, klabel, col) in enumerate(kinds):
        vals = [
            100
            * float(
                np.mean(
                    [
                        float(r["accuracy"])
                        for r in grid
                        if r["arch"] == a
                        and int(r["length"]) == 4096
                        and r["kind"] == kind
                    ]
                )
            )
            for a in archs4
        ]
        bars = ax1.bar(
            x + (k_i - 1) * w,
            vals,
            width=w,
            color=col,
            alpha=0.88,
            edgecolor=INK,
            lw=0.6,
            label=klabel,
        )
        for bar, v in zip(bars, vals):
            y_off = 1.2 + (2.5 if k_i == 1 and v > 98 else 0.0)
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + y_off,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARCH_STYLE[a][0] for a in archs4], fontsize=8.4)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Accuracy at L=4096 OOD (%)")
    ax1.set_title("(a) recall_v2b Length-OOD Grid (L=4096)")
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel (b): Frozen Interference Pressure Curve (m=0,32,128,384, d=32)
    ms = [0, 32, 128, 384]
    for arch in ("gated_delta", "delta", "add", "gated_add", "softmax"):
        label, color, ls, mk = ARCH_STYLE[arch]
        means, sds = [], []
        for m in ms:
            vs = [
                100 * float(r["joint_all4"])
                for r in pressure
                if r["arch"] == arch and int(r["m"]) == m
            ]
            means.append(np.mean(vs))
            sds.append(np.std(vs, ddof=1))
        ax2.errorbar(
            ms,
            means,
            yerr=sds,
            color=color,
            ls=ls,
            marker=mk,
            ms=5.2,
            lw=1.9,
            capsize=3,
            label=label,
        )
    c = contrasts["gated_delta_minus_delta"]
    ax2.set_xticks(ms)
    ax2.set_xlabel("Additional Distractor Writes m (32 keys, L=2048)")
    ax2.set_ylabel("Joint All-4 Pair Accuracy (%)")
    ax2.set_ylim(-5, 108)
    ax2.set_title("(b) Frozen Interference Pressure Curve")
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.2)
    ax2.text(
        0.97,
        0.67,
        f"GDN − DeltaNet AUC:\n{c['mean']:+.4f} ± {c['sd']:.4f} (3/3 > 0)\n95% CI [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]",
        transform=ax2.transAxes,
        ha="right",
        va="center",
        fontsize=7.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL, edgecolor=TEAL),
    )

    # Panel (c): Key Diversity Control (m=128 fixed, d=1, 32, 96)
    ds = [1, 32, 96]
    xd = np.arange(len(ds))
    for arch in ("gated_delta", "delta", "add", "gated_add"):
        label, color, ls, mk = ARCH_STYLE[arch]
        means, sds = [], []
        for d in ds:
            vs = [
                100 * float(r["joint_all4"])
                for r in diversity
                if r["arch"] == arch and int(r["diversity"]) == d
            ]
            means.append(np.mean(vs))
            sds.append(np.std(vs, ddof=1))
        ax3.errorbar(
            xd,
            means,
            yerr=sds,
            color=color,
            ls=ls,
            marker=mk,
            ms=5.2,
            lw=1.9,
            capsize=3,
            label=label,
        )
    ax3.set_xticks(xd)
    ax3.set_xticklabels(["d=1\n(1 key)", "d=32\n(32 keys)", "d=96\n(>d_h=64)"])
    ax3.set_xlabel("Distinct Distractor Keys (fixed m=128 writes)")
    ax3.set_ylabel("Joint All-4 Pair Accuracy (%)")
    ax3.set_ylim(-4, 108)
    ax3.set_title("(c) Key-Diversity Geometry Control")
    ax3.grid(True, linestyle="--")
    ax3.legend(loc="upper right", fontsize=7.6)

    _save(fig, out_dir, "br_fig5_recall_v2b_mechanisms")


def fig6_and_fig7_sys125m(out_dir: Path) -> bool:
    p = RESULTS / "sys_125m_cells.csv"
    if not p.exists():
        return False
    rows = _read_csv("sys_125m_cells.csv")
    if not rows:
        return False
    p3_path = RESULTS / "sys_125m_p3_endpoints.csv"
    p3_rows = _read_csv("sys_125m_p3_endpoints.csv") if p3_path.exists() else []

    def lookup(batch: int, length: int, arch: str, tier: str, op: str) -> dict | None:
        for r in rows:
            if (
                int(r["batch"]) == batch
                and int(r["length"]) == length
                and r["arch"] == arch
                and r["tier"] == tier
                and r["op"] == op
            ):
                return r
        return None

    lengths = [2048, 4096, 8192, 16384, 32768]
    xl = [L // 1024 for L in lengths]
    archs = ("softmax", "hybrid_h1", "gated_delta")

    # Fig 6: Memory Scaling + Prefill Latency (all 3 archs E3) + Decode Latency (Softmax E0/E1/E3 + P3-B E0 GDN/H1)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
    fig.subplots_adjust(wspace=0.34)

    # (a) Logical Cache MiB at B=8 (log scale)
    ax = axes[0]
    for arch in archs:
        label, color, ls, mk = ARCH_STYLE[arch]
        ys = []
        for L in lengths:
            r = lookup(8, L, arch, "E0", "prefill")
            ys.append(float(r["logical_cache_bytes"]) / (1024**2) if r else np.nan)
        ax.plot(xl, ys, color=color, ls=ls, marker=mk, ms=5.5, lw=2.0, label=label)
    ax.annotate(
        "9.00 GiB",
        xy=(32, 9216),
        xytext=(9, 9800),
        fontsize=7.8,
        fontweight="bold",
        color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8),
    )
    ax.annotate(
        "162.6 MiB\n(56.7× smaller)",
        xy=(32, 162.6),
        xytext=(7, 260),
        fontsize=7.5,
        fontweight="bold",
        color=VIOLET,
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.8),
    )
    ax.annotate(
        "37.3 MiB\n(247× smaller)",
        xy=(32, 37.3),
        xytext=(7, 14),
        fontsize=7.5,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8),
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"{x}K" for x in xl])
    ax.set_ylim(8, 22000)
    ax.set_xlabel("Prefix Length L (B=8)")
    ax.set_ylabel("Logical Cache Size (MiB, log)")
    ax.set_title("(a) 125M Logical Cache Footprint (B=8)")
    ax.grid(True, which="both", linestyle="--", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Prefill Latency (B=8, verified E3 CUDA Graph for all 3 archs)
    ax = axes[1]
    for arch in archs:
        label, color, ls, mk = ARCH_STYLE[arch]
        ys = []
        for L in lengths:
            r = lookup(8, L, arch, "E3", "prefill") or lookup(
                8, L, arch, "E0", "prefill"
            )
            ys.append(
                float(r["wall_median_ms"]) if r and r["status"] == "ok" else np.nan
            )
        ax.plot(xl, ys, color=color, ls=ls, marker=mk, ms=5.5, lw=2.0, label=label)
    ax.text(
        32, 1210, "1,177 ms", ha="right", fontsize=7.7, color=SLATE, fontweight="bold"
    )
    ax.text(
        32,
        915,
        "870 ms (1.35×)",
        ha="right",
        fontsize=7.7,
        color=TEAL,
        fontweight="bold",
    )
    ax.text(
        32,
        505,
        "665 ms (1.77×)",
        ha="right",
        fontsize=7.7,
        color=VIOLET,
        fontweight="bold",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(xl)
    ax.set_xticklabels([f"{x}K" for x in xl])
    ax.set_ylim(0, 1320)
    ax.set_xlabel("Prefix Length L (B=8)")
    ax.set_ylabel("Prefill Median Latency (ms, E3)")
    ax.set_title("(b) 125M Prefill Scaling (B=8, Verified E3)")
    ax.grid(True, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.8)

    # (c) Continuous 128-Step Decode Latency (B=8): Softmax E0/E1/E3 + P3-B E0 endpoints for GDN & H1
    ax = axes[2]
    for tier, lbl, col, ls, mk in [
        ("E0", "Softmax E0 (cat KV)", SLATE, ":", "v"),
        ("E3", "Softmax E3 (masked graph)", RUST, "--", "s"),
        ("E1", "Softmax E1 (indexed KV)", GOLD, "-", "^"),
    ]:
        ys = [
            float(lookup(8, L, "softmax", tier, "decode_128")["wall_median_ms"])
            for L in lengths
        ]
        ax.plot(xl, ys, color=col, ls=ls, marker=mk, ms=5.2, lw=1.9, label=lbl)
    if p3_rows:
        for arch, lbl, col, mk in [
            ("gated_delta", "GDN E0 (P3-B endpoints)", TEAL, "o"),
            ("hybrid_h1", "H1 E0 (P3-B endpoints)", VIOLET, "D"),
        ]:
            pts = sorted(
                (
                    (int(r["length"]) // 1024, float(r["decode_128_ms"]))
                    for r in p3_rows
                    if r["arch"] == arch and int(r["batch"]) == 8
                )
            )
            if pts:
                px, py = zip(*pts)
                ax.plot(
                    px, py, color=col, ls="-.", marker=mk, ms=6.2, lw=1.8, label=lbl
                )
    ax.set_xscale("log", base=2)
    ax.set_xticks(xl)
    ax.set_xticklabels([f"{x}K" for x in xl])
    ax.set_ylim(0, 4700)
    ax.set_xlabel("Prefix Length L (B=8)")
    ax.set_ylabel("128-Step Decode Latency (ms)")
    ax.set_title("(c) 128-Step Decode: Copy vs Mask vs O(1)")
    ax.grid(True, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.2)

    _save(fig, out_dir, "br_fig6_sys125m_scaling")

    # Fig 7: E0 -> E1 -> E2 -> E3 Waterfall (Softmax decode host-bound vs memory-bound + 3-arch Prefill CUDA Graph)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.05))
    fig.subplots_adjust(wspace=0.30)
    tiers = ("E0", "E1", "E2", "E3")
    x = np.arange(len(tiers))

    # (a) Softmax B=1 L=2K decode_128 (host-bound monotonic 2.63x gain)
    w_vals = [
        float(lookup(1, 2048, "softmax", t, "decode_128")["wall_median_ms"])
        for t in tiers
    ]
    e_vals = [
        float(lookup(1, 2048, "softmax", t, "decode_128")["event_median_ms"])
        for t in tiers
    ]
    bars = ax1.bar(
        x,
        w_vals,
        width=0.52,
        color=[SLATE, GOLD, VIOLET, TEAL],
        alpha=0.86,
        edgecolor=INK,
        lw=0.7,
    )
    ax1.scatter(
        x,
        e_vals,
        color="white",
        edgecolor=INK,
        s=30,
        zorder=5,
        lw=1.0,
        label="CUDA Event",
    )
    for bar, v, ev in zip(bars, w_vals, e_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            max(v, ev) + 28,
            f"{v:.0f} ms\n({w_vals[0] / v:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["E0\nEager", "E1\nIndexed", "E2\nStatic", "E3\nGraph"])
    ax1.set_ylim(0, 1140)
    ax1.set_ylabel("128-Step Decode Latency (ms)")
    ax1.set_title("(a) Softmax Host-Bound (B=1, L=2K)")
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="upper right", fontsize=7.6)

    # (b) Softmax B=8 L=32K decode_128 (copy vs SDPA mask fallback)
    w_vals2 = [
        float(lookup(8, 32768, "softmax", t, "decode_128")["wall_median_ms"])
        for t in tiers
    ]
    e_vals2 = [
        float(lookup(8, 32768, "softmax", t, "decode_128")["event_median_ms"])
        for t in tiers
    ]
    bars2 = ax2.bar(
        x,
        w_vals2,
        width=0.52,
        color=[SLATE, TEAL, RUST, RUST],
        alpha=0.86,
        edgecolor=INK,
        lw=0.7,
    )
    ax2.scatter(
        x,
        e_vals2,
        color="white",
        edgecolor=INK,
        s=30,
        zorder=5,
        lw=1.0,
        label="CUDA Event",
    )
    for bar, v in zip(bars2, w_vals2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 95,
            f"{v:.0f} ms\n({w_vals2[0] / v:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["E0\ncat KV", "E1\nIndexed", "E2\nBool Mask", "E3\nGraph"])
    ax2.set_ylim(0, 5650)
    ax2.set_ylabel("128-Step Decode Latency (ms)")
    ax2.set_title("(b) Softmax Memory-Bound (B=8, L=32K)")
    ax2.grid(True, axis="y", linestyle="--")
    ax2.text(
        0.97,
        0.95,
        "E1 removes torch.cat (4.12×);\nE2/E3 bool mask forces\nmasked-SDPA fallback",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL, edgecolor=LIGHT),
    )

    # (c) All 3 Archs Prefill E0 vs E3 CUDA Graph at B=1, L=2K
    xa = np.arange(3)
    w = 0.34
    e0_pre = [
        float(lookup(1, 2048, a, "E0", "prefill")["wall_median_ms"]) for a in archs
    ]
    e3_pre = [
        float(lookup(1, 2048, a, "E3", "prefill")["wall_median_ms"]) for a in archs
    ]
    b0 = ax3.bar(
        xa - w / 2,
        e0_pre,
        width=w,
        color=SLATE,
        alpha=0.82,
        edgecolor=INK,
        lw=0.6,
        label="E0 Eager",
    )
    b3 = ax3.bar(
        xa + w / 2,
        e3_pre,
        width=w,
        color=TEAL,
        alpha=0.88,
        edgecolor=INK,
        lw=0.6,
        label="E3 CUDA Graph",
    )
    for i in range(3):
        ax3.text(
            b0[i].get_x() + w / 2,
            e0_pre[i] + 0.35,
            f"{e0_pre[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
        ax3.text(
            b3[i].get_x() + w / 2,
            e3_pre[i] + 0.35,
            f"{e3_pre[i]:.1f}\n({e0_pre[i] / e3_pre[i]:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=TEAL,
        )
    ax3.set_xticks(xa)
    ax3.set_xticklabels([ARCH_STYLE[a][0] for a in archs])
    ax3.set_ylim(0, 21.5)
    ax3.set_ylabel("Prefill Median Latency (ms)")
    ax3.set_title("(c) Prefill CUDA Graph Gain (B=1, L=2K)")
    ax3.grid(True, axis="y", linestyle="--")
    ax3.legend(loc="upper left", fontsize=7.6)

    _save(fig, out_dir, "br_fig7_sys125m_tiers")
    return True


def generate_all(out_dir: Path) -> list[str]:
    _configure_mpl()
    made = []
    fig1_lm_primary(out_dir)
    made.append("br_fig1_lm_primary")
    fig2_external_ablation(out_dir)
    made.append("br_fig2_external_ablation")
    fig3_long_context(out_dir)
    made.append("br_fig3_long_context")
    fig4_retrieval_1k8k(out_dir)
    made.append("br_fig4_retrieval_1k8k")
    fig5_recall_v2b(out_dir)
    made.append("br_fig5_recall_v2b_mechanisms")
    if fig6_and_fig7_sys125m(out_dir):
        made.extend(["br_fig6_sys125m_scaling", "br_fig7_sys125m_tiers"])
    return made


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = p.parse_args()
    made = generate_all(args.out)
    print(f"Generated {len(made)} B-R figures in {args.out}: {', '.join(made)}")


if __name__ == "__main__":
    main()
