"""Tests for duplicate-image co-location (PROJECT_PLAN D15).

Covers the pure union-find merge logic (no files needed, via a precomputed duplicate
list) and the end-to-end loader step against tiny temp files, plus the downstream
guarantee that same-hash images share a split. No dependency on the real dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.metadata import _colocate_duplicates, _union_find_components
from src.data.splits import make_splits

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def test_union_find_merges_duplicate_group() -> None:
    """Two images with distinct group_ids but identical hash collapse to one group."""
    members = pd.Series(
        {"img_a": "grp_a", "img_b": "grp_b", "img_c": "grp_c"}, dtype="object"
    )
    merged = _union_find_components(members, dup_groups=[["img_a", "img_b"]])
    # img_a and img_b must share a group; the id is the min of {grp_a, grp_b} = grp_a.
    assert merged["img_a"] == merged["img_b"] == "grp_a"
    # img_c, untouched by any duplicate relation, keeps its own group.
    assert merged["img_c"] == "grp_c"


def test_union_find_unions_with_existing_group() -> None:
    """Co-location composes with lesion grouping: a duplicate pulls in a whole group."""
    # img_a and img_b already share lesion grp_x; img_c is a duplicate of img_b.
    members = pd.Series(
        {"img_a": "grp_x", "img_b": "grp_x", "img_c": "grp_z"}, dtype="object"
    )
    merged = _union_find_components(members, dup_groups=[["img_b", "img_c"]])
    # All three end up in one component (grp_x, the min).
    assert merged["img_a"] == merged["img_b"] == merged["img_c"] == "grp_x"


def test_union_find_deterministic_representative() -> None:
    """The merged group id is the minimum existing id, regardless of input order."""
    members = pd.Series({"i1": "g9", "i2": "g3", "i3": "g5"}, dtype="object")
    merged = _union_find_components(members, dup_groups=[["i3", "i1", "i2"]])
    assert set(merged.values()) == {"g3"}


def _write_bytes(path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)


def test_colocate_duplicates_assigns_shared_group(tmp_path) -> None:
    """End-to-end loader step: byte-identical files get a shared group_id; rows kept."""
    # Three "images": a and b are byte-identical; c is unique.
    pa, pb, pc = (tmp_path / f"{n}.jpg" for n in ("a", "b", "c"))
    _write_bytes(pa, b"IDENTICAL")
    _write_bytes(pb, b"IDENTICAL")
    _write_bytes(pc, b"different")
    df = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "path": [str(pa), str(pb), str(pc)],
            "group_id": ["a", "b", "c"],  # all distinct (D7 fallback situation)
            "label": [1, 1, 0],
            "sex": ["M", "F", "M"],
            "age": [50, 50, 30],
            "age_group": ["40-65", "40-65", "<40"],
        }
    )
    out = _colocate_duplicates(df)
    assert len(out) == len(df)  # D15: no rows dropped
    assert out.loc[out["image_id"] == "a", "group_id"].iloc[0] == (
        out.loc[out["image_id"] == "b", "group_id"].iloc[0]
    )
    assert out.loc[out["image_id"] == "c", "group_id"].iloc[0] == "c"
    assert out.attrs["dedupe"]["duplicate_groups"] == 1
    assert out.attrs["dedupe"]["groups_merged_away"] == 1


def test_colocated_duplicates_share_a_split() -> None:
    """After co-location, same-hash images land in the same split (leakage closed)."""
    # Build enough groups for a stable split, then inject a duplicate pair that,
    # before co-location, would carry different group_ids.
    rng = np.random.default_rng(0)
    rows = []
    for g in range(120):
        label = int(rng.random() < 0.3)
        for _ in range(int(rng.integers(1, 3))):
            iid = f"img_{len(rows):04d}"
            rows.append({"image_id": iid, "group_id": f"grp_{g:04d}", "label": label})
    df = pd.DataFrame(rows)

    # Simulate co-location having merged two specific images into one group.
    df.loc[df["image_id"] == "img_0005", "group_id"] = "merged"
    df.loc[df["image_id"] == "img_0100", "group_id"] = "merged"
    df.loc[df["image_id"].isin({"img_0005", "img_0100"}), "label"] = 1

    out = make_splits(df, SEED, RATIOS)
    splits = set(out.loc[out["image_id"].isin({"img_0005", "img_0100"}), "split"])
    assert len(splits) == 1  # both duplicates in one split
