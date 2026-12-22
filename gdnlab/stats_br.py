"""B-R §5.2. Inputs are aligned document *totals*, not per-token means."""

import numpy as np


def _bootstrap(a, b, tokens, n_resamples, seed):
    a, b, n = (np.asarray(x, dtype=np.float64) for x in (a, b, tokens))
    if (
        a.shape != b.shape
        or a.ndim not in (1, 2)
        or n.shape != a.shape[-1:]
        or not n.size
        or not np.all(n > 0)
        or n_resamples < 1
        or not all(np.isfinite(x).all() for x in (a, b, n))
    ):
        raise ValueError("expected finite paired document sums and positive counts")
    diff = np.atleast_2d(a - b)
    observed = diff.sum(axis=1) / n.sum()
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = np.empty(n_resamples)
    # One index matrix for *all* seeds. Bound scratch space even for full FineWeb.
    for start in range(0, n_resamples, 128):
        chunk = draws[start : start + 128]
        idx = rng.integers(n.size, size=(len(chunk), n.size))
        denom = n[idx].sum(axis=1)
        chunk[:] = np.mean([row[idx].sum(axis=1) / denom for row in diff], axis=0)
    low, high = np.quantile(draws, [0.025, 0.975])
    return observed, float(low), float(high)


def paired_doc_bootstrap(a_nll, b_nll, tokens, *, n_resamples=10000, seed=7401):
    if np.ndim(a_nll) != 1:
        raise ValueError("expected one pair of document vectors")
    delta, low, high = _bootstrap(a_nll, b_nll, tokens, n_resamples, seed)
    return dict(delta=float(delta[0]), ci_low=low, ci_high=high)


def classify_tier(per_seed, ci_low, ci_high, *, eps=0.005):
    d = np.asarray(per_seed, dtype=np.float64)
    if (
        d.shape != (3,)
        or not np.isfinite(d).all()
        or not np.isfinite([ci_low, ci_high]).all()
        or ci_low > ci_high
    ):
        raise ValueError("three valid seed pairs and an ordered CI required")
    if (d < 0).all() and ci_high < -eps:
        return "I"
    if (d > 0).all() and ci_low > eps:
        return "II"
    if (abs(d) <= eps).all() and -eps <= ci_low and ci_high <= eps:
        return "III"
    return "IV" if d.mean() < 0 else "V"


def multi_seed_bootstrap(a_nll, b_nll, tokens, *, n_resamples=10000, seed=7401):
    """Rows: 1101/1202/1303. Columns: same document IDs in identical order."""
    if np.ndim(a_nll) != 2 or len(a_nll) != 3:
        raise ValueError("the primary endpoint requires all three seed pairs")
    d, low, high = _bootstrap(a_nll, b_nll, tokens, n_resamples, seed)
    mean = float(d.mean())
    return dict(
        per_seed=d.tolist(),
        mean=mean,
        variance=float(d.var(ddof=1)),
        sd=float(d.std(ddof=1)),
        same_dir_count=int((d * mean > 0).sum()),
        ci_low=low,
        ci_high=high,
        tier=classify_tier(d, low, high),
    )


def _joint_array(pairs):
    from .recall_v2 import PRESSURES

    # Accept the evaluator's JSONL records keyed by seed, irrespective of row
    # order. The 1/96-key controls are never extra observations of m=128.
    if isinstance(pairs, dict):
        seeds = (4101, 4202, 4303)
        if set(pairs) != set(seeds):
            raise ValueError("expected three aligned recall seeds")
        data = np.full((3, 4, 512), np.nan)
        for i, seed in enumerate(seeds):
            for row in pairs[seed]:
                if row["diversity"] != 32:
                    continue
                j, k = PRESSURES.index(row["m"]), row["pair"]
                if not 0 <= k < 512 or not np.isnan(data[i, j, k]):
                    raise ValueError("invalid or duplicate pressure pair")
                data[i, j, k] = row["joint_all4"]
    else:
        data = np.asarray(pairs, dtype=np.float64)
    if data.shape != (3, 4, 512) or not ((data == 0) | (data == 1)).all():
        raise ValueError(
            "expected binary joint_all4 for 3 seeds × 4 pressures × 512 pairs"
        )
    return data


def paired_pressure_auc_bootstrap(
    gdn_pairs, delta_pairs, *, n_resamples=10000, seed=7404
):
    """GDN − DeltaNet, arrays [seed, pressure, pair] or {seed: JSONL rows}.

    Linear integration commutes with resampling: integrate the within-pair
    differences first, then draw one shared index vector for all three seeds.
    """
    from .recall_v2 import PRESSURES

    diff = _joint_array(gdn_pairs) - _joint_array(delta_pairs)
    widths = np.diff(PRESSURES)[None, :, None]
    auc = ((diff[:, 1:] + diff[:, :-1]) * widths).sum(axis=1) / (2 * PRESSURES[-1])
    d, low, high = _bootstrap(auc, np.zeros_like(auc), np.ones(512), n_resamples, seed)
    return dict(
        per_seed=d.tolist(),
        mean=float(d.mean()),
        sd=float(d.std(ddof=1)),
        equal_weight_mean_diff=float(diff.mean()),
        ci_low=low,
        ci_high=high,
    )
