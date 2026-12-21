"""Publication figures from released tables. No network, Torch or font download."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

from scripts.paired import ARCHS, SEEDS
from scripts.summary import read

A, GA, D, G, S = ARCHS
LM = (S, D, G)
NAMES = dict(
    zip(ARCHS, ("Add", "Gated Add", "Delta", "Gated Delta", "Softmax"), strict=True)
)
INK, MUTED, LINE = "#132E44", "#54667A", "#D7E2EA"
COLORS = dict(
    zip(ARCHS, ("#A2771B", "#AA539C", "#D4562C", "#007D77", "#4869AF"), strict=True)
)
MARKERS = dict(zip(ARCHS, ("^", "v", "s", "o", "D"), strict=True))
MAP = LinearSegmentedColormap.from_list(
    "accuracy", ["#F5F8F8", "#B8E1DB", "#5DB3AD", "#127F81", "#074459"]
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": LINE,
        "axes.axisbelow": True,
        "grid.color": LINE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2.3,
        "savefig.dpi": 175,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
    }
)


def pick(rows, **kwargs):
    result = [r for r in rows if all(r[k] == str(v) for k, v in kwargs.items())]
    if not result:
        raise ValueError(f"no measurement for {kwargs}")
    return result


def avg(rows, metric, **kwargs):
    return mean(float(r[metric]) for r in pick(rows, **kwargs))


def setup(ax, title, unit=None):
    ax.set_title(title, loc="left")
    if unit:
        ax.set_ylabel(unit)
    ax.grid(axis="y", linewidth=0.75)


def line(ax, a, x, y, label=None):
    ax.plot(
        x,
        y,
        color=COLORS[a],
        marker=MARKERS[a],
        markersize=5.5,
        label=label or NAMES[a],
        markeredgecolor="white",
        markeredgewidth=0.65,
        linestyle="-" if a != D else "--",
    )


def label(fig, text):
    fig.text(0.02, 0.025, text, fontsize=9.3, color=MUTED, va="bottom")


def legend(fig, archs, y=0.995):
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[a],
            marker=MARKERS[a],
            label=NAMES[a],
            ls="--" if a == D else "-",
        )
        for a in archs
    ]
    fig.legend(
        handles=handles,
        ncols=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        columnspacing=2.5,
    )


def overview(root):
    main = read(root / "recall_summary.csv")
    pressure = read(root / "pressure_summary.csv")
    fig, axs = plt.subplots(
        1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(left=0.076, right=0.983, bottom=0.235, top=0.755, wspace=0.24)
    ax = axs[0]
    setup(ax, "A   Editing, resetting and retaining", "Both answers correct (%)")
    x = np.arange(3)
    for i, a in enumerate((D, G)):
        values = [
            avg(main, "joint_accuracy", arch=a, keys=32, length=512, changes=c, reset=r)
            for c, r in [(1, False), (0, True)]
        ]
        values.append(avg(pressure, "joint_accuracy", arch=a, keys=32, writes=128))
        bars = ax.bar(
            x + (i - 0.5) * 0.35,
            np.array(values) * 100,
            width=0.33,
            color=COLORS[a],
            label=NAMES[a],
        )
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_xticks(
        x,
        [
            "Primary edit\n512 tokens",
            "RESET\n512 tokens",
            "128 extra writes\n2,048 tokens",
        ],
    )
    ax = axs[1]
    setup(ax, "B   Replace noise with unrelated writes")
    for a in (D, G):
        w = (0, 32, 128, 384)
        vals = [
            100 * avg(pressure, "joint_accuracy", arch=a, keys=32, writes=n) for n in w
        ]
        line(ax, a, w, vals)
    ax.set_xticks(w)
    ax.set_ylim(-4, 106)
    ax.set_xlabel("Post-edit writes at fixed length 2,048")
    ax.set_ylabel("Both correct (%)")
    legend(fig, (D, G))
    label(
        fig,
        "32 original keys   /   3 training seeds   /   512 paired histories for the primary edit; 128 per diagnostic.  The same histories are reused across loads.",
    )
    return fig


def grid(root):
    rows = read(root / "recall_summary.csv")
    fig, axs = plt.subplots(4, 1, figsize=(10.6, 8.8))
    fig.subplots_adjust(left=0.149, right=0.985, top=0.941, bottom=0.108, hspace=0.52)
    for index, (ax, (c, r, task)) in enumerate(
        zip(
            axs,
            [
                (0, False, "Recall"),
                (1, False, "One edit"),
                (4, False, "Four edits"),
                (0, True, "RESET"),
            ],
            strict=True,
        )
    ):
        mat = np.array(
            [
                [
                    100
                    * avg(
                        rows,
                        "joint_accuracy",
                        arch=a,
                        keys=k,
                        length=t,
                        changes=c,
                        reset=r,
                    )
                    for k in (8, 32, 64)
                    for t in (512, 1024, 2048)
                ]
                for a in ARCHS
            ]
        )
        ax.imshow(mat, cmap=MAP, vmin=0, vmax=100, aspect="auto", interpolation="none")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                f"{v:.1f}" if v != 100 else "100",
                ha="center",
                va="center",
                color="white" if v > 62 else INK,
                fontsize=9.7,
            )
        ax.set_yticks(range(5), [NAMES[a] for a in ARCHS])
        ax.set_xticks(range(9), ["512", "1,024", "2,048"] * 3)
        ax.tick_params(axis="both", pad=3)
        ax.set_xticks(np.arange(0.5, 8.5), minor=True)
        ax.set_yticks(np.arange(0.5, 4.5), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=0.7)
        for j in (2.5, 5.5):
            ax.axvline(j, color="white", lw=3)
        for j, k in enumerate((8, 32, 64)):
            ax.text(1 + 3 * j, -0.84, f"{k} keys", ha="center", fontweight="bold")
        ax.text(
            -0.17, 1.07, task, transform=ax.transAxes, fontweight="bold", fontsize=11.2
        )
        if index == 1:
            ax.add_patch(
                Rectangle(
                    (2.52, -0.48), 0.96, 4.96, fill=False, edgecolor="#FFC052", lw=2.6
                )
            )
    label(
        fig,
        "Joint accuracy (%)  /  Columns within a key count: input length.  Gold outline: primary condition.  Cell means over seeds 17, 29, 43.",
    )
    return fig


def pressure(root):
    rows = read(root / "pressure_summary.csv")
    fig, axs = plt.subplots(
        1, 3, figsize=(12.8, 4.1), gridspec_kw={"width_ratios": [1, 1, 1.16]}
    )
    fig.subplots_adjust(left=0.063, right=0.991, top=0.763, bottom=0.24, wspace=0.27)
    writes = (0, 32, 128, 384)
    for ax, k, letter in zip(axs[:2], (8, 32), "AB", strict=True):
        setup(ax, f"{letter}   {k} original keys")
        for a in ARCHS:
            line(
                ax,
                a,
                writes,
                [
                    100 * avg(rows, "joint_accuracy", arch=a, keys=k, writes=n)
                    for n in writes
                ],
            )
        ax.set_xticks(writes)
        ax.set_xlabel("Additional writes")
        ax.set_ylim(-4, 106)
    axs[0].set_ylabel("Both correct (%)")
    ax = axs[2]
    setup(ax, "C   Harm on shared controls")
    for i, a in enumerate((D, G)):
        cells = [pick(rows, arch=a, keys=32, writes=w)[0] for w in writes]
        vals = [
            100 * float(r["pair_pooled"]) if r["pair_pooled"] else np.nan for r in cells
        ]
        positions = np.arange(4) + (i - 0.5) * 0.37
        ax.bar(positions, vals, width=0.32, color=COLORS[a])
        for x, v, r in zip(positions, vals, cells, strict=True):
            if np.isnan(v):
                if i == 0:
                    ax.text(
                        x + 0.185,
                        0.45,
                        "N/A\n0 shared",
                        ha="center",
                        color=MUTED,
                        fontsize=9,
                    )
                continue
            text = f"{r['pair_harmed']}/{r['pair_eligible']}"
            ax.text(
                x,
                v + 0.35,
                text,
                va="bottom",
                ha="center",
                rotation=90,
                fontsize=8.5,
                color=COLORS[a],
                fontweight="bold",
            )
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(np.arange(4), writes)
    ax.set_xlabel("Additional writes (32 original keys)")
    ax.set_ylim(0, max(6, ax.get_ylim()[1] + 3))
    ax.set_ylabel("B lost after edit (%)")
    legend(fig, ARCHS)
    label(
        fig,
        "2,048 tokens   /   A–B: mean of 3 seeds.  C: pooled counts where Delta and Gated Delta both got control B right; denominators shrink under load.",
    )
    return fig


def initialization(root):
    """Same examples and seeds, separately trained with/without the shift prior."""
    fig, axs = plt.subplots(
        1, 3, figsize=(12.9, 4.42), gridspec_kw={"width_ratios": [1.15, 1, 1]}
    )
    fig.subplots_adjust(left=0.058, right=0.985, top=0.766, bottom=0.225, wspace=0.26)
    ax = axs[0]
    setup(ax, "A   128 extra writes", "Both correct (%)")
    colors = ("#177976", "#8961AA")
    titles = ("Binding initialization", "Random initialization")
    for i, (group, color) in enumerate(
        zip((root, root / "nobind"), colors, strict=True)
    ):
        rows = pick(read(group / "pressure.csv"), keys=32, writes=128)
        for j, arch in enumerate(ARCHS):
            y = np.array(
                [
                    avg(rows, "joint_accuracy", arch=arch, seed=seed) * 100
                    for seed in SEEDS
                ]
            )
            x = j + (i - 0.5) * 0.38
            ax.bar(x, y.mean(), width=0.34, color=color, alpha=0.82)
            ax.scatter(
                x + np.linspace(-0.09, 0.09, 3),
                y,
                s=21,
                color=color,
                ec="white",
                lw=0.5,
                zorder=4,
            )
    ax.set_xticks(range(5), ["Add", "Gated\nAdd", "Delta", "GDN", "Softmax"])
    ax.set_ylim(-2.5, 101)
    for ax, m, name in zip(
        axs[1:],
        ("control_b_accuracy", "joint_accuracy"),
        ("B   Control B correct", "C   Both correct after edit"),
        strict=True,
    ):
        setup(ax, name, "Accuracy (%)")
        for i, (group, color) in enumerate(
            zip((root, root / "nobind"), colors, strict=True)
        ):
            data = pick(read(group / "pressure_summary.csv"), keys=32)
            for a in (D, G):
                x = (0, 32, 128, 384)
                ax.plot(
                    x,
                    [100 * avg(data, m, arch=a, writes=w) for w in x],
                    c=color,
                    marker=MARKERS[a],
                    ls="--" if a == D else "-",
                    ms=5.8,
                    mec="white",
                    mew=0.7,
                )
        ax.set_xticks(x)
        ax.set_xlabel("Additional writes")
        ax.set_ylim(-4, 107)
    fig.legend(
        handles=[Patch(color=c, label=t) for c, t in zip(colors, titles, strict=True)]
        + [
            Line2D(
                [],
                [],
                color=INK,
                marker=MARKERS[a],
                ls="--" if a == D else "-",
                label=NAMES[a] + " (B, C)",
            )
            for a in (D, G)
        ],
        loc="upper center",
        ncols=4,
        columnspacing=2.2,
    )
    label(
        fig,
        "32 original keys   /   2,048 tokens.  A: mean; dots are individual seeds.  B–C: three-seed means for Delta and Gated Delta, including the zero-load control.",
    )
    return fig


def patching(root):
    rows = read(root / "patching.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 3.85))
    fig.subplots_adjust(left=0.153, right=0.985, top=0.75, bottom=0.23, wspace=0.1)
    colors = ("#177976", "#4D6CB0", "#D9E0E7")
    keys = ("natural", "forget_1", "forget_23", "beta_1")
    for w, ax, title in zip(
        ("reset", "noise"),
        axs,
        ("A   RESET input  •  expect UNKNOWN", "B   Noise input  •  expect old value"),
        strict=True,
    ):
        ax.set_title(title, loc="left")
        pos = np.arange(4)
        left = np.zeros(4)
        for color, metric in zip(
            colors, ("b_unknown", "b_old", "b_other"), strict=True
        ):
            vals = np.array(
                [avg(rows, metric, patch=key, world=w) * 100 for key in keys]
            )
            ax.barh(pos, vals, left=left, color=color, height=0.71)
            for i, v in enumerate(vals):
                if v > 6:
                    ax.text(
                        left[i] + v / 2,
                        i,
                        f"{v:.1f}" if v != 100 else "100",
                        color=INK if color == colors[-1] else "white",
                        ha="center",
                        va="center",
                        fontsize=9.7,
                        fontweight="bold",
                    )
            left += vals
        ax.invert_yaxis()
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Answer to old key B (%)")
        ax.set_yticks(
            pos,
            ["Unmodified", "Swap decay · L1", "Swap decay · L2+3", "Swap write · L1"]
            if w == "reset"
            else [],
        )
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(
                colors, ("UNKNOWN", "Old value", "Other answer"), strict=True
            )
        ],
        ncols=3,
        loc="upper center",
        columnspacing=2.5,
    )
    label(
        fig,
        "Exploratory: at one matched position, swap gate outputs with the opposite input.  New key A stays correct in all conditions.  256 IDs × 3 seeds.",
    )
    return fig


def factorial(root):
    """One-site swaps. Report counts; color is scaled by the relevant row denominator."""
    cells = ("", "b", "k", "v", "bk", "bv", "kv", "bkv")
    keys = [prefix + cell or "natural" for prefix in ("", "a") for cell in cells]
    counts, labels, denoms = [], [], []

    def add(rows, label, num, den):
        columns = [pick(rows, patch=key) for key in keys]
        d = {sum(int(r[den]) for r in col) for col in columns}
        if len(d) != 1:
            raise ValueError("inconsistent transfer denominator")
        n = d.pop()
        counts.append([sum(num(r) for r in col) for col in columns])
        denoms.append(n)
        labels.append(f"{label}   / {n}")

    for folder in (root, root / "nobind"):
        data = read(folder / "factorial.csv")
        for world, metric, label_text in (
            ("reset", "b_old", "RESET → old"),
            ("noise", "b_unknown", "Noise → unknown"),
        ):
            add(
                pick(data, world=world),
                label_text,
                lambda r, field=metric: round(float(r[field]) * int(r["samples"])),
                "samples",
            )
        add(
            read(folder / "factor_transfers.csv"),
            "Both + correct A",
            lambda r: int(r["both_flipped_a_correct"]),
            "eligible",
        )
    shared = read(root / "shared_transfers.csv")
    for group, text in (("bind", "Binding"), ("nobind", "Random")):
        add(shared, text, lambda r, f=group: int(r[f + "_success"]), "shared_eligible")

    nums = np.asarray(counts)
    sizes = np.asarray(denoms)[:, None]
    rate = np.divide(nums, sizes, out=np.full(nums.shape, np.nan), where=sizes > 0)
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.45))
    fig.subplots_adjust(left=0.246, right=0.99, top=0.79, bottom=0.135, wspace=0.045)
    for panel, ax in enumerate(axs):
        cols = slice(8 * panel, 8 * panel + 8)
        ax.set_title(("A   Keep original α", "B   Swap α")[panel], loc="left", pad=12)
        ax.imshow(
            rate[:, cols], vmin=0, vmax=1, cmap=MAP, aspect="auto", interpolation="none"
        )
        ax.set_xticks(range(8), [s.replace("b", "β") or "–" for s in cells])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", pad=4)
        ax.set_yticks(range(len(counts)), labels if not panel else [])
        ax.set_xticks(np.arange(0.5, 7), minor=True)
        ax.set_yticks(np.arange(0.5, 7), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=0.85)
        for i in (2.5, 5.5):
            ax.axhline(i, lw=4, color="white")
        for (i, j), v in np.ndenumerate(rate[:, cols]):
            ax.text(
                j,
                i,
                str(nums[i, 8 * panel + j]) if np.isfinite(v) else "–",
                ha="center",
                va="center",
                color="white" if v > 0.61 else INK,
                fontsize=10.0,
                fontweight="bold" if i in (2, 5, 6, 7) else "normal",
            )
    for y, text in ((1, "Binding\ninit."), (4, "Random\ninit."), (6.5, "Shared\nIDs")):
        axs[0].text(
            -5.68, y, text, va="center", ha="left", fontsize=10.0, fontweight="bold"
        )
    label(
        fig,
        "Counts   /   Columns: additional swaps of β, key and value (– = none).  Last two rows: strict transfer on the same eligible seed–ID pairs.",
    )
    return fig


def lm(root):
    curves = pick(read(root / "learning.csv"), group="lm", validation_tokens=131072)
    final = pick(read(root / "training.csv"), group="lm")
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.9))
    fig.subplots_adjust(
        left=0.073, right=0.987, top=0.86, bottom=0.14, wspace=0.245, hspace=0.63
    )
    axs = axes.flat
    legend(fig, LM)
    steps = sorted({int(r["step"]) for r in curves})
    for col, (title, xlabel) in enumerate(
        (
            ("A   Validation prefix by token budget", "Training tokens (millions)"),
            ("B   Same points by update time", "Cumulative update seconds"),
        )
    ):
        ax = axs[col]
        setup(ax, title, "NLL (nats / token)")
        for a in LM:
            x = (
                [avg(curves, "update_seconds", arch=a, step=i) for i in steps]
                if col
                else np.array(steps) * 0.032768
            )
            line(ax, a, x, [avg(curves, "nll", arch=a, step=i) for i in steps])
        ax.set_xlabel(xlabel)
        ax.set_ylim(1.16, 2.2)
    ax = axs[2]
    setup(ax, "C   Full validation", "Perplexity")
    for a in LM:
        line(ax, a, np.arange(3), [avg(final, "ppl", arch=a, seed=s) for s in SEEDS])
    ax.set_xticks(range(3), SEEDS)
    ax.set_xlim(-0.2, 2.2)
    ax.set_xlabel("Paired training seed")
    ax = axs[3]
    setup(ax, "D   Update throughput", "Thousands of tokens / s")
    vals = [avg(final, "steady_tokens_s", arch=a) / 1e3 for a in LM]
    bars = ax.bar(np.arange(3), vals, width=0.63, color=[COLORS[a] for a in LM])
    ax.bar_label(bars, fmt="%.1f", padding=4, fontweight="bold")
    ax.set_ylim(0, 545)
    ax.set_xticks(range(3), ["Softmax", "Delta", "GDN"])
    ax.set_xlabel("A100 80 GB   /   context 1,024")
    label(
        fig,
        "A–B: 131,072-target prefix, means of three seeds.  B includes early updates.  C: all 6,190,593 targets.  D: steady state after step 11.",
    )
    return fig


def boundary(root):
    rows = pick(read(root / "boundary.csv"), arch=G)
    alpha = read(root / "boundary_gates.csv")
    fig, axs = plt.subplots(
        1, 2, figsize=(11.8, 4.18), gridspec_kw={"width_ratios": [0.94, 1.2]}
    )
    fig.subplots_adjust(left=0.075, right=0.983, top=0.766, bottom=0.24, wspace=0.23)
    legend_colors = (COLORS[G], "#8961AA")
    ax = axs[0]
    setup(ax, "A   Learned retention factor", "Mean α at selected position")
    layers = np.arange(1, 9)
    for mode, color, marker in zip(
        ("eos", "before"), legend_colors, ("o", "s"), strict=True
    ):
        ax.plot(
            layers,
            [avg(alpha, mode, layer=k) for k in layers],
            color=color,
            marker=marker,
            ms=5,
        )
    ax.set_xticks(layers)
    ax.set_xlabel("Gated Delta layer")
    ax.set_ylim(0, 1.045)
    ax = axs[1]
    setup(
        ax, "B   Cost of setting α = 1 at those positions", "ΔNLL (×10⁻³ nats / token)"
    )
    bins = ("1-4", "5-16", "17-64", "65+", "all")
    for i, (mode, color) in enumerate(
        zip(("eos", "before"), legend_colors, strict=True)
    ):
        xpos = np.arange(len(bins)) + (i - 0.5) * 0.33
        values = np.array(
            [
                [float(r["change"]) * 1e3 for r in pick(rows, disabled=mode, bin=k)]
                for k in bins
            ]
        )
        ax.bar(xpos, values.mean(1), width=0.31, color=color, alpha=0.82)
        for j in range(3):
            ax.scatter(
                xpos + 0.079 * (j - 1),
                values[:, j],
                s=22,
                zorder=5,
                fc=color,
                ec="white",
                lw=0.6,
            )
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_ylim(-1.2, 23.1)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xticks(range(5), ["1–4", "5–16", "17–64", "65+", "All"])
    ax.set_xlabel("Target distance after most recent EOS")
    ax.axvline(3.5, color=LINE, lw=1.2, ls="--")
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(
                legend_colors,
                ("Story separator (EOS)", "One token before EOS"),
                strict=True,
            )
        ],
        ncols=2,
        loc="upper center",
        columnspacing=3,
    )
    label(
        fig,
        "Exploratory   /   27,589 matched positions per run.  Dots: 3 training seeds.  All: token-weighted, including window prefixes and left-edge EOS.",
    )
    return fig


def speed(root):
    rows = read(root / "speed.csv")
    fig, axs = plt.subplots(2, 2, figsize=(11.7, 7.5))
    fig.subplots_adjust(
        left=0.085, right=0.983, top=0.865, bottom=0.125, wspace=0.22, hspace=0.56
    )
    legend(fig, LM, y=0.987)
    contexts = [128, 512, 2048, 8192]
    for ax, (title, kind, key, label_y) in zip(
        axs.flat,
        (
            ("A   Prefill", "prefill", "wall_median_ms", "Wall time (ms)"),
            ("B   Decode one token", "decode", "wall_median_ms", "Wall time (ms)"),
            ("C   Logical prefix cache", "decode", "cache_bytes", "MiB  •  log scale"),
            ("D   Decode peak allocated", "decode", "allocated", "MiB  •  log scale"),
        ),
        strict=True,
    ):
        setup(ax, title, label_y)
        for a in LM:
            vals = [
                avg(rows, key, arch=a, kind=kind, batch=8, context=t)
                / (1 if key.endswith("ms") else 2**20)
                for t in contexts
            ]
            line(ax, a, np.arange(4), vals)
        ax.set_xticks(np.arange(4), ["128", "512", "2,048", "8,192"])
        ax.set_xlabel("Prefix length (tokens)")
        if not key.endswith("ms"):
            ax.set_yscale("log", base=2)
            ticks = (
                [8, 32, 128, 512, 2048]
                if key == "cache_bytes"
                else [128, 256, 512, 1024, 2048]
            )
            ax.set_yticks(ticks, ticks)
            ax.set_ylim((6, 2300) if key == "cache_bytes" else (110, 2800))
        elif kind == "decode":
            ax.set_ylim(0, 9.2)
    label(
        fig,
        "A100-SXM4-80GB   /   B = 8   /   10 warmups, 50 synchronized calls.  C: Delta and GDN coincide.  D: PyTorch allocator, including weights and cache.",
    )
    return fig


def kernel(root):
    rows = pick(read(root / "speed.csv"), kind="operator")
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
    fig.subplots_adjust(left=0.081, right=0.985, top=0.76, bottom=0.23, wspace=0.22)
    batches = (1, 8, 64, 256)
    colors = ("#52678B", COLORS[G])
    for ax, dim, letter in zip(axs, (64, 128), "AB", strict=True):
        setup(
            ax,
            f"{letter}   Head dimensions {dim} × {dim}",
            "Wall time (µs)  •  log scale",
        )
        for i, a in enumerate(("torch", "triton")):
            vals = [
                1e3 * avg(rows, "wall_median_ms", arch=a, dim=dim, batch=b)
                for b in batches
            ]
            xpos = np.arange(4) + (i - 0.5) * 0.38
            bars = ax.bar(xpos, vals, width=0.36, color=colors[i])
            ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=3)
        ax.set_yscale("log")
        ax.set_ylim(35, 2000)
        ticks = [50, 100, 200, 500, 1000]
        ax.set_yticks(ticks, ticks)
        ax.minorticks_off()
        ax.set_xticks(range(4), batches)
        ax.set_xlabel("Batch size")
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(colors, ("PyTorch eager", "Fused Triton"), strict=True)
        ],
        ncols=2,
        loc="upper center",
        columnspacing=3,
    )
    label(
        fig,
        "One out-of-place Gated Delta step   /   8 heads, BF16 vectors and FP32 state.  Wall medians of 50 single calls.  No projections or MLP.",
    )
    return fig


def diversity(root):
    """Separate write count and distinct keys; the empty cell is infeasible."""
    rows = read(root / "diversity_summary.csv")
    fig, axs = plt.subplots(1, 4, figsize=(12.2, 3.52))
    fig.subplots_adjust(left=0.064, right=0.986, bottom=0.27, top=0.73, wspace=0.15)
    for i, (group, a) in enumerate(
        (("bind", D), ("bind", G), ("nobind", D), ("nobind", G))
    ):
        ax = axs[i]
        ax.set_title(NAMES[a], color=COLORS[a], fontsize=11, pad=8)
        ax.set_xticks(range(4), [1, 8, 32, 96])
        ax.set_yticks(range(3), [32, 128, 384] if not i else [])
        if not i:
            ax.set_ylabel("Extra writes (W)")
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(2.5, -0.5)
        ax.spines["bottom"].set_visible(False)
        for y, w in enumerate((32, 128, 384)):
            for x, u in enumerate((1, 8, 32, 96)):
                if u > w:
                    ax.text(
                        x, y, "N/A", color=MUTED, ha="center", va="center", fontsize=9
                    )
                    continue
                value = avg(
                    rows, "joint_accuracy", group=group, arch=a, writes=w, tail_keys=u
                )
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5),
                        1,
                        1,
                        facecolor=MAP(value),
                        edgecolor="white",
                        lw=1.8,
                    )
                )
                ax.text(
                    x,
                    y,
                    f"{100 * value:.1f}" if 0 < value < 1 else str(int(value * 100)),
                    ha="center",
                    va="center",
                    color="white" if value >= 0.65 else INK,
                    fontsize=10,
                    weight="bold" if value == 1 else "normal",
                )
    for x, title in (
        (0.286, "Binding initialization"),
        (0.765, "Without binding initialization"),
    ):
        fig.text(x, 0.94, title, ha="center", va="center", fontsize=13, weight="bold")
    fig.text(0.525, 0.13, "Distinct unrelated keys (U)", ha="center", color=MUTED)
    fig.text(
        0.525,
        0.036,
        "Both answers correct (%)   /   32 base keys, 2,048 tokens.   Means over 3 seeds × 128 paired histories.   Within a row only the unrelated key IDs change.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    return fig


CHARTS = (
    overview,
    grid,
    pressure,
    initialization,
    diversity,
    patching,
    factorial,
    lm,
    boundary,
    speed,
    kernel,
)


def render(root, output, fmt="png"):
    output.mkdir(exist_ok=True, parents=True)
    for chart in CHARTS:
        fig = chart(root)
        file = output / f"{chart.__name__}.{fmt}"
        if fmt == "pdf":
            fig.savefig(file, metadata={"CreationDate": None, "ModDate": None})
        else:
            fig.savefig(file, metadata={"Software": "gdnlab"})
        plt.close(fig)
        print(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    parser.add_argument("--format", choices=("png", "pdf"), default="png")
    args = parser.parse_args()
    render(args.root, args.output, args.format)
