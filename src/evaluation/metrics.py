"""Metric implementations (PROJECT_PLAN Section 7 / Section 10).

This is the ONLY place metrics are computed (rule 12.2). ``auroc`` is used for
validation-based model selection during training; ``ece``, ``brier`` and
``subgroup_metrics`` produce the per-group rows logged to ``results.csv`` (Section 9).
Keeping them all here preserves the single evaluation path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# The subgroup dimensions reported in the long-format results table (Section 9).
GROUP_DIMENSIONS: tuple[str, ...] = ("sex", "age_group")

# Section 4.4 reporting rule: a subgroup is reported only if the split has at least
# this many positives AND negatives. Smaller groups are flagged, never dropped.
MIN_POS = 50
MIN_NEG = 50

# ECE bin count (Section 7.3): 15 equal-width bins on the positive-class probability.
ECE_BINS = 15


def auroc(y_true: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve for binary labels.

    Args:
        y_true: Ground-truth 0/1 labels, shape ``(n,)``.
        p: Predicted positive-class probabilities, shape ``(n,)``.

    Returns:
        The AUROC, or ``nan`` if only one class is present (undefined).
    """
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, np.asarray(p)))


def _bin_index(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-width bin index in ``[0, n_bins)`` per probability (shared by ECE/reliability).

    The right edge (p = 1.0) is clipped into the last bin.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)


def reliability_curve(y_true: np.ndarray, p: np.ndarray,
                      n_bins: int = ECE_BINS) -> pd.DataFrame:
    """Per-bin reliability (calibration) curve with the same binning as :func:`ece`.

    Args:
        y_true: Ground-truth 0/1 labels, shape ``(n,)``.
        p: Predicted positive-class probabilities, shape ``(n,)``.
        n_bins: Number of equal-width bins on [0, 1] (default 15, as for ECE).

    Returns:
        One row per bin (``n_bins`` rows) with ``bin_low``, ``bin_high``, ``mean_p``
        (mean predicted probability), ``frac_pos`` (observed positive rate) and
        ``count``. ``mean_p``/``frac_pos`` are ``nan`` for empty bins. The ECE equals
        ``sum(count / n * |mean_p - frac_pos|)`` over non-empty bins.
    """
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = _bin_index(p, n_bins)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        rows.append({"bin_low": float(edges[b]), "bin_high": float(edges[b + 1]),
                     "mean_p": float(p[mask].mean()) if count else float("nan"),
                     "frac_pos": float(y_true[mask].mean()) if count else float("nan"),
                     "count": count})
    return pd.DataFrame(rows)


def ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error with equal-width probability bins (Section 7.3).

    Uses ``n_bins`` equal-width bins over [0, 1] on the positive-class probability.
    ECE is the sample-weighted mean absolute gap between the mean predicted
    probability and the empirical positive rate within each non-empty bin.

    Args:
        y_true: Ground-truth 0/1 labels, shape ``(n,)``.
        p: Predicted positive-class probabilities, shape ``(n,)``.
        n_bins: Number of equal-width bins (default 15).

    Returns:
        The ECE in [0, 1], or ``nan`` if there are no samples.
    """
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan")
    idx = _bin_index(p, n_bins)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y_true[mask].mean())
        total += (count / n) * abs(conf - acc)
    return float(total)


def brier(y_true: np.ndarray, p: np.ndarray) -> float:
    """Brier score (mean squared error of the probability) — optional (Section 7.3).

    Args:
        y_true: Ground-truth 0/1 labels.
        p: Predicted positive-class probabilities.

    Returns:
        The Brier score, or ``nan`` if there are no samples.
    """
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean((p - y_true) ** 2))


def _group_row(group_type: str, group_value: str, sub: pd.DataFrame) -> dict[str, Any]:
    """Compute one results row for a group of predictions (Section 9 schema fields).

    Metrics that need both classes (AUROC) are ``nan`` when the Section 4.4 reporting
    rule is not met; ``n``/``n_pos``/``n_neg`` are always recorded so small groups are
    flagged by their counts rather than silently dropped.
    """
    y = sub["y_true"].to_numpy()
    p = sub["p"].to_numpy()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    reportable = n_pos >= MIN_POS and n_neg >= MIN_NEG
    return {
        "group_type": group_type,
        "group_value": group_value,
        "n": int(len(sub)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc(y, p) if reportable else float("nan"),
        "ece": ece(y, p),
        "brier": brier(y, p),
        "reportable": reportable,
    }


def subgroup_metrics(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute overall + per-subgroup metric rows for one run (Sections 7.3 / 9).

    Emits one row with ``group_type='overall'`` plus one row per distinct value of
    each dimension in :data:`GROUP_DIMENSIONS`. Rows missing a subgroup value do not
    join that subgroup (D6); the overall row always uses every prediction. The
    Section 4.4 rule (>= 50 positives AND negatives) sets the ``reportable`` flag and
    gates AUROC; counts are always populated.

    Args:
        pred_df: Prediction table with at least ``y_true``, ``p``, and the columns in
            :data:`GROUP_DIMENSIONS` (``sex``, ``age_group``).

    Returns:
        A DataFrame of metric rows (columns: ``group_type, group_value, n, n_pos,
        n_neg, auroc, ece, brier, reportable``), sorted overall-first then by
        dimension and value.
    """
    rows: list[dict[str, Any]] = [_group_row("overall", "all", pred_df)]
    for dim in GROUP_DIMENSIONS:
        if dim not in pred_df.columns:
            continue
        sub = pred_df[pred_df[dim].notna()]
        for value in sorted(sub[dim].astype(str).unique()):
            rows.append(_group_row(dim, value, sub[sub[dim].astype(str) == value]))
    return pd.DataFrame(rows)
