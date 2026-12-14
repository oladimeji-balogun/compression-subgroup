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
from scipy import stats as scipy_stats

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


# --- Camera-ready additions (Reviewer 1 points 1-3, Reviewer 2 points 3 and 5) --------------
#
# Two complementary summaries of a seed-mean difference, both computed from the saved
# predictions / logged metrics (no model is rerun):
#   * pooled_paired_bootstrap: test-sampling uncertainty of the SEED-MEAN difference, with the
#     same lesion resample applied to every seed and both runs. Conditional on the frozen split
#     and on the trained models, so it says nothing about seed-to-seed (training) variance.
#   * seed_t_interval / tost: training (seed) variance of the per-seed differences, t with
#     n_seeds - 1 df, and a two one-sided tests (TOST) equivalence check against a fixed margin.


def pooled_paired_bootstrap(
    pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    group_ids: pd.Series | dict[str, Any],
    groups: list[tuple[str, str]],
    metric: str = "auroc",
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
    levels: tuple[float, ...] = (95.0, 90.0),
    contrasts: list[tuple[tuple[str, str], tuple[str, str]]] | None = None,
) -> pd.DataFrame:
    """Paired bootstrap of the seed-mean difference ``mean_s[metric(b_s) - metric(a_s)]``.

    Each element of ``pairs`` is ``(pred_a, pred_b)`` for one seed (e.g. baseline and
    compressed run of that seed); all runs must cover the same test images. Each resample
    draws whole ``group_id`` groups once and applies that draw to every seed and both runs,
    so differences are paired within seed and the seeds share the resample.

    Args:
        pairs: One ``(pred_a, pred_b)`` tuple of prediction tables per seed.
        group_ids: Mapping ``image_id -> group_id`` (the resampling unit, D9).
        groups: Subgroups as ``(group_type, group_value)``; ``("overall", "all")`` for all.
        metric: ``"auroc"`` or ``"ece"``.
        n_resamples: Number of bootstrap resamples.
        seed: RNG seed.
        levels: Central interval levels in percent (default 95 and 90; 90 is the TOST level).
        contrasts: Optional ``(group_A, group_B)`` pairs (each in ``groups``); for each, the
            seed-mean difference of differences ``diff(A) - diff(B)`` is summarised from the
            same resamples (positive = B lost more when the differences are degradations).

    Returns:
        One row per subgroup (``kind='degradation'``) and per contrast (``kind='contrast'``,
        ``group_type`` ``"<typeA>|<typeB>"``, ``group_value`` ``"<A> - <B>"``, as in
        :func:`paired_bootstrap`), with ``metric``, ``n_seeds``, ``observed`` (on the full
        test set), ``point`` (bootstrap mean) and ``ci<level>_low`` / ``ci<level>_high``.
    """
    aligned = []
    ref_ids = None
    for pred_a, pred_b in pairs:
        a = pred_a.sort_values("image_id").reset_index(drop=True)
        b = pred_b.sort_values("image_id").reset_index(drop=True)
        if not a["image_id"].equals(b["image_id"]):
            raise ValueError("each pair must cover identical image_id sets")
        if ref_ids is None:
            ref_ids = a["image_id"]
        elif not a["image_id"].equals(ref_ids):
            raise ValueError("all seeds must share the same test images")
        aligned.append((a, b))

    gid_series = pd.Series(group_ids) if isinstance(group_ids, dict) else group_ids
    gid = ref_ids.astype(str).map(gid_series.astype(str)).to_numpy()
    unique_groups = np.array(sorted(set(gid)))
    rows_by_group = {g: np.where(gid == g)[0] for g in unique_groups}
    masks = {g: _subgroup_mask(aligned[0][0], *g) for g in groups}

    def seed_mean_diff(idx: np.ndarray, g: tuple[str, str]) -> float:
        sel = idx[masks[g][idx]]
        if sel.size == 0:
            return float("nan")
        diffs = [_metric_on(b["y_true"].to_numpy()[sel], b["p"].to_numpy()[sel], metric)
                 - _metric_on(a["y_true"].to_numpy()[sel], a["p"].to_numpy()[sel], metric)
                 for a, b in aligned]
        return float(np.mean(diffs))

    full = np.arange(len(ref_ids))
    observed = {g: seed_mean_diff(full, g) for g in groups}
    rng = np.random.default_rng(seed)
    samples = {g: np.full(n_resamples, np.nan) for g in groups}
    for r in range(n_resamples):
        drawn = unique_groups[rng.integers(0, len(unique_groups), size=len(unique_groups))]
        idx = np.concatenate([rows_by_group[g] for g in drawn])
        for g in groups:
            samples[g][r] = seed_mean_diff(idx, g)

    def summarise(kind: str, gtype: str, gvalue: str, obs: float, draws: np.ndarray) -> dict:
        valid = draws[~np.isnan(draws)]
        row = {"kind": kind, "group_type": gtype, "group_value": gvalue, "metric": metric,
               "n_seeds": len(aligned), "observed": obs,
               "point": float(valid.mean()) if valid.size else float("nan")}
        for lev in levels:
            lo, hi = (50 - lev / 2, 50 + lev / 2)
            row[f"ci{lev:g}_low"] = float(np.percentile(valid, lo)) if valid.size else float("nan")
            row[f"ci{lev:g}_high"] = float(np.percentile(valid, hi)) if valid.size else float("nan")
        return row

    out = [summarise("degradation", g[0], g[1], observed[g], samples[g]) for g in groups]
    for ga, gb in contrasts or []:
        out.append(summarise("contrast", f"{ga[0]}|{gb[0]}", f"{ga[1]} - {gb[1]}",
                             observed[ga] - observed[gb], samples[ga] - samples[gb]))
    return pd.DataFrame(out)


def seed_t_interval(diffs: np.ndarray, level: float = 95.0) -> tuple[float, float, float]:
    """Mean and central t-interval (``n - 1`` df) of per-seed differences.

    Args:
        diffs: One difference per seed.
        level: Interval level in percent.

    Returns:
        ``(mean, low, high)``; the half-width is ``t_{(1+level)/2, n-1} * s / sqrt(n)`` with
        the sample SD (ddof=1), as in the paper's resolving-power calculation.
    """
    d = np.asarray(diffs, dtype=float)
    n = d.size
    mean = float(d.mean())
    half = float(scipy_stats.t.ppf(0.5 + level / 200, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def tost(diffs: np.ndarray, margin: float, alpha: float = 0.05) -> dict[str, float | bool]:
    """Two one-sided t-tests for equivalence of the mean per-seed difference to zero.

    Equivalence within ``(-margin, +margin)`` is concluded at level ``alpha`` when both
    one-sided tests reject, which is the same as the ``1 - 2*alpha`` t-interval lying inside
    the margin.

    Args:
        diffs: One difference per seed.
        margin: Equivalence margin (> 0), fixed before the test is run.
        alpha: One-sided test level (default 0.05, i.e. a 90% interval).

    Returns:
        ``mean``, ``ci_low``/``ci_high`` (the ``1 - 2*alpha`` t-interval), ``p_tost`` (the
        larger of the two one-sided p-values) and ``equivalent``.
    """
    d = np.asarray(diffs, dtype=float)
    n = d.size
    se = d.std(ddof=1) / np.sqrt(n)
    mean, lo, hi = seed_t_interval(d, level=100 * (1 - 2 * alpha))
    if se == 0:
        p = 0.0 if abs(mean) < margin else 1.0
    else:
        p_lower = 1 - scipy_stats.t.cdf((mean + margin) / se, n - 1)
        p_upper = scipy_stats.t.cdf((mean - margin) / se, n - 1)
        p = float(max(p_lower, p_upper))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "p_tost": p,
            "equivalent": bool(p < alpha)}
