"""Group-aware, label-stratified splitting (PROJECT_PLAN Section 4.3 / D9, D12).

Splits are 70/15/15 by ``group_id`` so one lesion/patient never spans two splits,
stratified by ``label``, and deterministic given a fixed seed. Produced once, then
frozen and committed by a human — code never regenerates them (rule 12.3).
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _stratify_key(df: pd.DataFrame) -> pd.Series:
    """Build the composite stratification key ``label × age_group`` (D16).

    Stratifying on label alone let rare age×label cells (e.g. young melanoma) scatter
    unevenly across splits — the ``age <40`` positives fell below the Section 4.4 gate
    by chance. Combining label with ``age_group`` forces each (age band, label) cell to
    be proportionally represented in every split. ``sex`` is deliberately NOT in the key:
    adding it fragments the strata to as few as one group per cell (breaking the
    group-disjoint splitter), and sex is already well balanced without it — it is the
    rare young-positive age cell that needs protection. Missing age becomes the explicit
    token ``"NA"`` so those rows still split proportionally (D6; kept, just not assigned
    to a subgroup at eval time).

    Args:
        df: Rows with ``label`` and, where available, ``age_group``.

    Returns:
        A string Series, one composite key per row.
    """
    if "age_group" in df.columns:
        age = df["age_group"].astype("string").fillna("NA")
    else:
        age = pd.Series(["NA"] * len(df), index=df.index, dtype="string")
    return (df["label"].astype("string") + "|" + age).astype(str)


def _carve_fold(
    df: pd.DataFrame, frac: float, seed: int
) -> tuple[pd.Index, pd.Index]:
    """Carve one held-out fold of approximately ``frac`` of the rows.

    Uses ``StratifiedGroupKFold`` (group-disjoint) stratified on the composite
    ``label × age_group`` key (D16), with ``n_splits = round(1/frac)``, taking a single
    fold as the held-out set. If a composite stratum is too rare for the chosen
    ``n_splits`` (fewer groups than folds), it falls back to label-only stratification
    so the carve never fails on a sparse cell.

    Args:
        df: Rows to split; must contain ``label`` and ``group_id``.
        frac: Target fraction of rows for the held-out fold.
        seed: Random state for shuffling (determinism).

    Returns:
        ``(keep_index, holdout_index)`` as pandas Index objects.
    """
    n_splits = max(2, round(1.0 / frac))
    strata = _stratify_key(df)
    # StratifiedGroupKFold needs every class to span at least n_splits groups; if the
    # composite key is too sparse for that, fall back to the label alone.
    groups_per_stratum = df.assign(_s=strata.values).groupby("_s")["group_id"].nunique()
    y = strata if groups_per_stratum.min() >= n_splits else df["label"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep_pos, holdout_pos = next(
        iter(sgkf.split(df, y, groups=df["group_id"]))
    )
    return df.index[keep_pos], df.index[holdout_pos]


def make_splits(df: pd.DataFrame, seed: int, ratios: dict[str, float]) -> pd.DataFrame:
    """Assign each row a ``split`` of ``train``/``val``/``test`` (Section 4.3).

    Method (two cuts): rows are first sorted by ``image_id`` for determinism. A test
    fold of size ``ratios['test']`` is carved with ``StratifiedGroupKFold`` stratified
    on the composite ``label × age_group`` key (D16); then the same primitive is
    applied to the remaining rows to carve the validation fold at ``val / (train +
    val)`` of the remainder, so the global split is ~70/15/15. Both cuts keep groups
    disjoint, so no ``group_id`` ever spans two splits. Determinism comes from the
    ``image_id`` sort plus the fixed ``seed`` as ``random_state``.

    Args:
        df: Standard metadata table with ``image_id``, ``label``, ``group_id``.
        seed: Fixed seed for reproducible assignment.
        ratios: Mapping with ``train``, ``val``, ``test`` fractions summing to 1.

    Returns:
        A copy of ``df`` with an added ``split`` column.
    """
    work = df.sort_values("image_id").copy()

    # Cut 1: test vs the rest.
    rest_idx, test_idx = _carve_fold(work, ratios["test"], seed)

    # Cut 2: val out of the remainder, scaled to the remaining proportion.
    rest = work.loc[rest_idx]
    val_frac = ratios["val"] / (ratios["train"] + ratios["val"])
    train_idx, val_idx = _carve_fold(rest, val_frac, seed)

    work["split"] = pd.NA
    work.loc[train_idx, "split"] = "train"
    work.loc[val_idx, "split"] = "val"
    work.loc[test_idx, "split"] = "test"

    # Return in the original row order for stability.
    return work.loc[df.index].copy()


def write_splits(df: pd.DataFrame, path: str) -> None:
    """Write the split CSV with exactly the columns ``image_id,split`` (Section 4.3).

    Args:
        df: DataFrame with ``image_id`` and ``split`` columns.
        path: Destination CSV path; parent directories are created if needed.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df[["image_id", "split"]].to_csv(path, index=False)


def load_splits(path: str) -> pd.DataFrame:
    """Load a split CSV (columns ``image_id,split``).

    Args:
        path: Path to a ``*_split.csv`` produced by :func:`write_splits`.

    Returns:
        DataFrame with columns ``image_id`` and ``split``.
    """
    return pd.read_csv(path, dtype={"image_id": "string", "split": "string"})
