"""Tests for group-aware, label-stratified splitting (PROJECT_PLAN Section 4.3).

All tests run against a small SYNTHETIC DataFrame; they do not touch the real 25k
ISIC data. They check: no group leakage, ratio tolerance, per-split label balance,
exact partition of every image, and determinism.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.splits import make_splits

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Build ~200 synthetic rows: multi-image groups, ~20% positive prevalence."""
    rng = np.random.default_rng(0)
    rows = []
    n_groups = 120
    img_counter = 0
    for g in range(n_groups):
        # A group owns 1-3 images; all images in a group share one label.
        n_imgs = int(rng.integers(1, 4))
        label = int(rng.random() < 0.20)
        for _ in range(n_imgs):
            rows.append(
                {
                    "image_id": f"img_{img_counter:04d}",
                    "group_id": f"grp_{g:04d}",
                    "label": label,
                    "sex": rng.choice(["M", "F"]),
                    "age_group": rng.choice(["<40", "40-65", ">65"]),
                }
            )
            img_counter += 1
    return pd.DataFrame(rows)


def test_no_group_leakage(synthetic_df: pd.DataFrame) -> None:
    """(a) No group_id appears in more than one split."""
    out = make_splits(synthetic_df, SEED, RATIOS)
    groups = {s: set(out.loc[out["split"] == s, "group_id"]) for s in ("train", "val", "test")}
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])


def test_ratios_within_tolerance(synthetic_df: pd.DataFrame) -> None:
    """(b) Image-level split fractions are within +-0.05 of 0.70/0.15/0.15."""
    out = make_splits(synthetic_df, SEED, RATIOS)
    frac = out["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) <= 0.05
    assert abs(frac["val"] - 0.15) <= 0.05
    assert abs(frac["test"] - 0.15) <= 0.05


def test_label_balance(synthetic_df: pd.DataFrame) -> None:
    """(c) Per-split positive rate is within +-0.10 of the overall rate."""
    out = make_splits(synthetic_df, SEED, RATIOS)
    overall = out["label"].mean()
    for s in ("train", "val", "test"):
        rate = out.loc[out["split"] == s, "label"].mean()
        assert abs(rate - overall) <= 0.10


def test_exact_partition(synthetic_df: pd.DataFrame) -> None:
    """(d) Every image is in exactly one split and the union is all rows."""
    out = make_splits(synthetic_df, SEED, RATIOS)
    assert out["split"].isin({"train", "val", "test"}).all()
    assert out["split"].notna().all()
    assert len(out) == len(synthetic_df)
    assert set(out["image_id"]) == set(synthetic_df["image_id"])
    assert out["image_id"].is_unique


def test_determinism(synthetic_df: pd.DataFrame) -> None:
    """(e) Same seed yields identical assignments."""
    a = make_splits(synthetic_df, SEED, RATIOS)
    b = make_splits(synthetic_df, SEED, RATIOS)
    merged = a[["image_id", "split"]].merge(b[["image_id", "split"]], on="image_id")
    assert (merged["split_x"] == merged["split_y"]).all()


@pytest.fixture
def subgroup_df() -> pd.DataFrame:
    """Rows with a rare subgroup×label cell (young positives) to stress D16.

    Single-image groups keep the arithmetic simple; the point is that a scarce
    (age_group, label) cell must still appear in the test split under composite
    stratification, which label-only stratification does not guarantee.
    """
    rng = np.random.default_rng(1)
    rows = []
    # Many common cells: 40-65, mostly negative.
    for _ in range(400):
        rows.append({"age_group": "40-65", "label": int(rng.random() < 0.25)})
    for _ in range(300):
        rows.append({"age_group": ">65", "label": int(rng.random() < 0.30)})
    # Rare cell: young, with ~60 positives spread across the dataset.
    for i in range(200):
        rows.append({"age_group": "<40", "label": 1 if i < 60 else 0})
    df = pd.DataFrame(rows)
    df["sex"] = rng.choice(["M", "F"], size=len(df))
    df["image_id"] = [f"img_{i:04d}" for i in range(len(df))]
    df["group_id"] = df["image_id"]  # one image per group
    return df.sample(frac=1.0, random_state=2).reset_index(drop=True)


def test_composite_strata_reach_test_split(subgroup_df: pd.DataFrame) -> None:
    """(D16) The rare young-positive cell has nonzero positives in every split."""
    out = make_splits(subgroup_df, SEED, RATIOS)
    young_pos = out[(out["age_group"] == "<40") & (out["label"] == 1)]
    per_split = young_pos["split"].value_counts()
    for s in ("train", "val", "test"):
        assert per_split.get(s, 0) > 0, f"young positives absent from {s} split"
    # Test split should carry a meaningful share (not just 1 by luck): >=10% of ~60.
    assert per_split.get("test", 0) >= 6
