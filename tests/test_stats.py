"""Tests for the paired bootstrap (PROJECT_PLAN Section 8 / D9).

Synthetic predictions with a KNOWN uneven degradation so the contrast CI behaviour is
checkable. No real data or models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.stats import paired_bootstrap


def _make_pair(seed: int = 0):
    """Two prediction tables where group A degrades a lot and group B barely at all.

    Group A ("sick"): baseline well-separated, compressed scores collapse toward 0.5.
    Group B ("robust"): baseline well-separated and compressed nearly unchanged.
    One image per group_id (simple), 300 images per subgroup.
    """
    rng = np.random.default_rng(seed)
    rows_base, rows_comp = [], []
    n = 300
    for grp, degrade in (("A", True), ("B", False)):
        for i in range(n):
            label = int(i < n // 2)
            # Baseline: separable for both groups.
            pb = np.clip(rng.normal(0.75 if label else 0.25, 0.08), 0, 1)
            if degrade:
                # Compressed A: push everything toward 0.5 (loses separation).
                pc = np.clip(0.5 + (pb - 0.5) * 0.1 + rng.normal(0, 0.05), 0, 1)
            else:
                pc = np.clip(pb + rng.normal(0, 0.02), 0, 1)
            iid = f"{grp}_{i:04d}"
            common = {"image_id": iid, "y_true": label, "sex": grp, "age_group": "40-65"}
            rows_base.append({**common, "p": pb})
            rows_comp.append({**common, "p": pc})
    base = pd.DataFrame(rows_base)
    comp = pd.DataFrame(rows_comp)
    gid = pd.Series(base["image_id"].values, index=base["image_id"].values)  # 1 img/group
    return base, comp, gid


def test_degradation_sign_and_pairing() -> None:
    """Group A (collapsed) shows a clearly negative AUROC degradation; B near zero."""
    base, comp, gid = _make_pair()
    groups = [("sex", "A"), ("sex", "B")]
    out = paired_bootstrap(base, comp, gid, groups, metric="auroc", n_resamples=300, seed=1)
    a = out[(out["kind"] == "degradation") & (out["group_value"] == "A")].iloc[0]
    b = out[(out["kind"] == "degradation") & (out["group_value"] == "B")].iloc[0]
    assert a["point"] < -0.1          # A degrades a lot
    assert abs(b["point"]) < 0.05     # B barely moves
    assert a["point"] < b["point"]


def test_contrast_excludes_zero_when_uneven() -> None:
    """The A-vs-B contrast CI excludes zero because the degradation is uneven."""
    base, comp, gid = _make_pair()
    groups = [("sex", "A"), ("sex", "B")]
    out = paired_bootstrap(base, comp, gid, groups, metric="auroc", n_resamples=400, seed=2)
    contrast = out[out["kind"] == "contrast"].iloc[0]
    assert contrast["excludes_zero"]
    assert contrast["ci_high"] < 0   # A - B degradation is reliably negative


def test_requires_matching_image_ids() -> None:
    """Mismatched image_id sets are rejected (pairing is mandatory)."""
    base, comp, gid = _make_pair()
    comp = comp.drop(index=0)
    with pytest.raises(ValueError):
        paired_bootstrap(base, comp, gid, [("overall", "all")], n_resamples=10)


def test_reproducible_with_seed() -> None:
    """Same seed -> identical bootstrap output."""
    base, comp, gid = _make_pair()
    groups = [("overall", "all")]
    a = paired_bootstrap(base, comp, gid, groups, n_resamples=200, seed=7)
    b = paired_bootstrap(base, comp, gid, groups, n_resamples=200, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_handles_missing_subgroup_values() -> None:
    """Rows with NaN subgroup values must not break boolean masking (D6)."""
    base, comp, gid = _make_pair()
    # Inject missing age_group on some rows (as happens in real prediction files).
    base.loc[base.index[:20], "age_group"] = np.nan
    comp.loc[comp.index[:20], "age_group"] = np.nan
    groups = [("overall", "all"), ("age_group", "40-65")]
    out = paired_bootstrap(base, comp, gid, groups, metric="auroc", n_resamples=100, seed=3)
    assert len(out) >= 2  # ran without error
    assert out["point"].notna().any()
