"""Paired bootstrap statistics (PROJECT_PLAN Section 8 / Section 10 / D9).

Confidence intervals for compression DEGRADATION and for the subgroup CONTRAST
(difference-of-differences), computed from the saved prediction files so no model is
rerun. The resampling unit is ``group_id`` (D9): whole groups (lesion/patient) are
resampled with replacement, and the SAME resampled groups are used for the baseline and
the compressed run so every difference is paired (Section 8). Default 1,000 resamples.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import MIN_NEG, MIN_POS, auroc, ece

N_RESAMPLES = 1000
CI_LOW, CI_HIGH = 2.5, 97.5  # 95% percentile interval


def _metric_on(y: np.ndarray, p: np.ndarray, metric: str) -> float:
    """Dispatch to the single-path metric implementation."""
    return auroc(y, p) if metric == "auroc" else ece(y, p)


def _subgroup_mask(df: pd.DataFrame, group_type: str, group_value: str) -> np.ndarray:
    """Boolean mask selecting a subgroup (or everything for ``overall``).

    Rows with a missing subgroup value are excluded (NA compares False), and the result
    is a plain numpy bool array so it is safe for positional indexing.
    """
    if group_type == "overall":
        return np.ones(len(df), dtype=bool)
    eq = df[group_type].astype("string") == group_value
    return eq.fillna(False).to_numpy(dtype=bool)


def _percentile_ci(samples: np.ndarray) -> tuple[float, float, float]:
    """Return (point=mean, lo, hi) ignoring NaNs; NaN-only -> all NaN."""
    valid = samples[~np.isnan(samples)]
    if valid.size == 0:
        return float("nan"), float("nan"), float("nan")
    return (float(valid.mean()),
            float(np.percentile(valid, CI_LOW)),
            float(np.percentile(valid, CI_HIGH)))


def paired_bootstrap(
    pred_base: pd.DataFrame,
    pred_comp: pd.DataFrame,
    group_ids: pd.Series | dict[str, Any],
    groups: list[tuple[str, str]],
    metric: str = "auroc",
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap paired degradation per subgroup and all pairwise contrasts (Section 8).

    Both prediction tables must cover the SAME images (same ``image_id`` set); they are
    aligned by ``image_id``. Groups (lesion/patient) are resampled with replacement via
    ``group_ids``; the identical resample indexes both runs (paired). For each resample
    and each requested subgroup, degradation = ``metric(comp) - metric(base)`` within
    that subgroup. The subgroup CI is the percentile interval of those degradations;
    each pairwise contrast CI is the interval of ``degradation(A) - degradation(B)`` — if
    it excludes zero the compression effect is uneven between A and B (the main test).

    Args:
        pred_base: Baseline predictions (``image_id``, ``y_true``, ``p``, subgroup cols).
        pred_comp: Compressed predictions for the same images.
        group_ids: Mapping ``image_id -> group_id`` (Series indexed by image_id or dict).
        groups: Subgroups to evaluate, as ``(group_type, group_value)`` pairs; use
            ``("overall", "all")`` for the whole set.
        metric: ``"auroc"`` or ``"ece"``.
        n_resamples: Number of bootstrap resamples (default 1000).
        seed: RNG seed for reproducible resampling.

    Returns:
        A DataFrame with one row per subgroup degradation and one per pairwise contrast:
        columns ``kind`` (``degradation``/``contrast``), ``group_type``, ``group_value``
        (or ``a_*``/``b_*`` for contrasts), ``metric``, ``point``, ``ci_low``,
        ``ci_high``, ``excludes_zero``, ``reportable``.
    """
    base = pred_base.sort_values("image_id").reset_index(drop=True)
    comp = pred_comp.sort_values("image_id").reset_index(drop=True)
    if not base["image_id"].equals(comp["image_id"]):
        raise ValueError("paired_bootstrap requires identical image_id sets in both runs")

    gid_series = pd.Series(group_ids) if isinstance(group_ids, dict) else group_ids
    gid = base["image_id"].astype(str).map(gid_series.astype(str)).to_numpy()

    # Index rows by group so a resampled group contributes all its images.
    unique_groups = np.array(sorted(set(gid)))
    rows_by_group = {g: np.where(gid == g)[0] for g in unique_groups}

    yb, pb = base["y_true"].to_numpy(), base["p"].to_numpy()
    yc, pc = comp["y_true"].to_numpy(), comp["p"].to_numpy()
    masks = {g: _subgroup_mask(base, *g) for g in groups}

    # Reportability per subgroup is judged on the observed data (Section 4.4).
    reportable = {}
    for g in groups:
        m = masks[g]
        reportable[g] = int((yb[m] == 1).sum()) >= MIN_POS and int((yb[m] == 0).sum()) >= MIN_NEG

    rng = np.random.default_rng(seed)
    n_groups = len(unique_groups)
    degr = {g: np.full(n_resamples, np.nan) for g in groups}

    for b in range(n_resamples):
        drawn = unique_groups[rng.integers(0, n_groups, size=n_groups)]
        idx = np.concatenate([rows_by_group[g] for g in drawn])
        gmask_full = {g: masks[g][idx] for g in groups}  # subgroup membership of resampled rows
        for g in groups:
            sel = idx[gmask_full[g]]
            if sel.size == 0:
                continue
            base_m = _metric_on(yb[sel], pb[sel], metric)
            comp_m = _metric_on(yc[sel], pc[sel], metric)
            degr[g][b] = comp_m - base_m

    out_rows: list[dict[str, Any]] = []
    for g in groups:
        point, lo, hi = _percentile_ci(degr[g])
        out_rows.append({
            "kind": "degradation", "group_type": g[0], "group_value": g[1],
            "metric": metric, "point": point, "ci_low": lo, "ci_high": hi,
            "excludes_zero": bool(not (lo <= 0 <= hi)) if not np.isnan(lo) else False,
            "reportable": reportable[g],
        })

    # Pairwise contrasts (difference-of-differences) — the main test (Section 8).
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            ga, gb = groups[i], groups[j]
            if ga[0] == "overall" or gb[0] == "overall":
                continue  # contrasts are between subgroups, not vs overall
            diff = degr[ga] - degr[gb]
            point, lo, hi = _percentile_ci(diff)
            out_rows.append({
                "kind": "contrast", "group_type": f"{ga[0]}|{gb[0]}",
                "group_value": f"{ga[1]} - {gb[1]}", "metric": metric,
                "point": point, "ci_low": lo, "ci_high": hi,
                "excludes_zero": bool(not (lo <= 0 <= hi)) if not np.isnan(lo) else False,
                "reportable": reportable[ga] and reportable[gb],
            })

    return pd.DataFrame(out_rows)
