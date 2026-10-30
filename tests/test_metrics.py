"""Tests for metrics and the append-only results log (PROJECT_PLAN Sections 7, 9).

Known inputs -> known outputs where possible (rule 12.11). No real data or models.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    MIN_NEG,
    MIN_POS,
    auroc,
    brier,
    ece,
    reliability_curve,
    subgroup_metrics,
)
from src.utils.results_log import RESULTS_COLUMNS, append_results


def test_auroc_perfect_separation() -> None:
    """Perfectly separable scores give AUROC 1.0."""
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert auroc(y, p) == pytest.approx(1.0)


def test_auroc_single_class_is_nan() -> None:
    """AUROC is undefined (nan) when only one class is present."""
    assert math.isnan(auroc(np.array([1, 1, 1]), np.array([0.3, 0.6, 0.9])))


def test_ece_perfectly_calibrated_is_zero() -> None:
    """A set where predicted prob equals empirical rate in each bin has ECE 0.

    Half the samples at p=0.0 are all negative; half at p=1.0 are all positive, so
    confidence equals accuracy in both occupied bins -> ECE 0.
    """
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert ece(y, p) == pytest.approx(0.0, abs=1e-9)


def test_ece_known_value() -> None:
    """A fully miscalibrated set (confident but always wrong) has ECE 1.0."""
    y = np.array([0, 0])
    p = np.array([1.0, 1.0])  # predicts positive with full confidence, both negative
    assert ece(y, p) == pytest.approx(1.0)


def test_reliability_curve_known_values() -> None:
    """Hand-checked bins with n_bins=4 (edges 0, .25, .5, .75, 1)."""
    y = np.array([0, 1, 0, 1, 1, 1])
    p = np.array([0.10, 0.20, 0.60, 0.70, 0.90, 1.0])  # p=1.0 joins the last bin
    rc = reliability_curve(y, p, n_bins=4)
    assert list(rc["count"]) == [2, 0, 2, 2]
    assert rc["bin_low"].tolist() == [0.0, 0.25, 0.5, 0.75]
    assert rc.loc[0, "mean_p"] == pytest.approx(0.15)
    assert rc.loc[0, "frac_pos"] == pytest.approx(0.5)
    assert math.isnan(rc.loc[1, "mean_p"]) and math.isnan(rc.loc[1, "frac_pos"])
    assert rc.loc[2, "mean_p"] == pytest.approx(0.65)
    assert rc.loc[2, "frac_pos"] == pytest.approx(0.5)
    assert rc.loc[3, "mean_p"] == pytest.approx(0.95)
    assert rc.loc[3, "frac_pos"] == pytest.approx(1.0)


def test_reliability_curve_reproduces_ece() -> None:
    """Same binning as ece: the count-weighted |gap| over bins equals ece()."""
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 500)
    y = (rng.uniform(0, 1, 500) < p ** 2).astype(int)
    rc = reliability_curve(y, p)
    assert len(rc) == 15 and rc["count"].sum() == 500
    occ = rc[rc["count"] > 0]
    gap = (occ["count"] / 500 * (occ["mean_p"] - occ["frac_pos"]).abs()).sum()
    assert gap == pytest.approx(ece(y, p))


def test_brier_known_value() -> None:
    """Brier score matches the mean squared error by hand."""
    y = np.array([1.0, 0.0])
    p = np.array([0.75, 0.25])
    # ((0.75-1)^2 + (0.25-0)^2) / 2 = (0.0625 + 0.0625)/2 = 0.0625
    assert brier(y, p) == pytest.approx(0.0625)


def _synth_predictions(n_pos: int, n_neg: int, sex: str, age: str) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = np.array([1] * n_pos + [0] * n_neg)
    # Give positives higher scores so AUROC is well above 0.5 but not degenerate.
    p = np.clip(np.where(y == 1, rng.normal(0.7, 0.1, len(y)),
                         rng.normal(0.3, 0.1, len(y))), 0, 1)
    return pd.DataFrame({"image_id": [f"i{i}" for i in range(len(y))],
                         "y_true": y, "p": p, "sex": sex, "age_group": age})


def test_subgroup_metrics_reporting_rule() -> None:
    """A subgroup below MIN_POS positives is flagged non-reportable with NaN AUROC."""
    big = _synth_predictions(MIN_POS + 10, MIN_NEG + 10, "M", "40-65")
    small = _synth_predictions(MIN_POS - 10, MIN_NEG + 10, "F", "<40")
    df = pd.concat([big, small], ignore_index=True)
    out = subgroup_metrics(df)

    # Overall row is always present and reportable (both classes, large n).
    overall = out[out["group_type"] == "overall"].iloc[0]
    assert overall["group_value"] == "all"
    assert overall["reportable"]

    f_row = out[(out["group_type"] == "sex") & (out["group_value"] == "F")].iloc[0]
    assert not f_row["reportable"]
    assert math.isnan(f_row["auroc"])  # gated by Section 4.4
    assert f_row["n_pos"] == MIN_POS - 10  # counts still populated, row not dropped

    m_row = out[(out["group_type"] == "sex") & (out["group_value"] == "M")].iloc[0]
    assert m_row["reportable"]
    assert not math.isnan(m_row["auroc"])


def test_subgroup_metrics_excludes_missing_but_keeps_overall() -> None:
    """Rows with missing subgroup value drop from that subgroup but not from overall."""
    df = _synth_predictions(MIN_POS + 5, MIN_NEG + 5, "M", "40-65")
    df.loc[df.index[:5], "sex"] = pd.NA  # 5 rows missing sex
    out = subgroup_metrics(df)
    overall_n = out[out["group_type"] == "overall"]["n"].iloc[0]
    sex_n = out[out["group_type"] == "sex"]["n"].sum()
    assert overall_n == len(df)       # overall uses all rows (D6)
    assert sex_n == len(df) - 5       # missing-sex rows excluded from sex subgroup


def test_append_results_is_append_only(tmp_path) -> None:
    """append_results creates with header then appends without overwriting."""
    path = str(tmp_path / "results.csv")
    base = {c: 0 for c in RESULTS_COLUMNS}
    r1 = {**base, "run_id": "r1", "group_type": "overall"}
    r2 = {**base, "run_id": "r2", "group_type": "overall"}

    assert append_results([r1], path) == 1
    assert append_results([r2], path) == 1
    df = pd.read_csv(path)
    assert list(df.columns) == RESULTS_COLUMNS      # schema + order preserved
    assert len(df) == 2                              # first row not overwritten
    assert list(df["run_id"]) == ["r1", "r2"]


def test_append_results_rejects_bad_schema(tmp_path) -> None:
    """Rows that don't match the Section 9 schema are rejected."""
    path = str(tmp_path / "results.csv")
    with pytest.raises(ValueError):
        append_results([{"run_id": "x"}], path)  # missing columns
