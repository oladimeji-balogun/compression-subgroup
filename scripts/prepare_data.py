"""Data-preparation entry point (PROJECT_PLAN Sections 4.2-4.5).

Thin CLI that wires metadata -> splits -> split CSV, and prints the verification-gate
reports a human reviews BEFORE the split is frozen/committed (D1, D6, D7; Section 4.4):

  * per-column missing counts (D6),
  * ISIC exact-duplicate image hash check + lesion_id-missingness concentration (D7),
  * positives/negatives per subgroup (sex, age_group) per split (D1 / Section 4.4).

The slow 224x224 cache build is gated behind --build-cache so the gate run stays fast.
This script never commits anything (rule 12.3): the human reviews the printed numbers,
then freezes the split.
"""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd
import yaml

from src.data.metadata import load_metadata
from src.data.splits import make_splits, write_splits
from src.utils.hashing import duplicate_groups, hash_paths
from src.utils.logging import get_logger, log_missing_counts
from src.utils.seed import set_seed

logger = get_logger("prepare_data")


def report_duplicate_colocation(df: pd.DataFrame) -> list[list[str]]:
    """D7(a)/D15: report byte-identical duplicates and that they were co-located.

    The co-location itself happens in :func:`load_metadata`; here we surface the
    counts it stashed in ``df.attrs['dedupe']`` and re-derive the duplicate groups
    (for the straddle check after splitting). Returns the duplicate id groups.
    """
    print("\n=== Exact-duplicate image hash check + co-location (D15) ===")
    digests, unreadable = hash_paths(df["image_id"], df["path"])
    dup_groups = duplicate_groups(digests)
    n_images_involved = sum(len(ids) for ids in dup_groups)

    stats = df.attrs.get("dedupe", {})
    print(f"images hashed       : {len(df) - unreadable}")
    print(f"unreadable images   : {unreadable}")
    print(f"duplicate hash groups (size > 1): {len(dup_groups)}")
    print(f"images involved in duplicates   : {n_images_involved}")
    if stats:
        print(f"group_ids reassigned by co-location: {stats.get('group_ids_reassigned')}")
        print(f"distinct groups: {stats.get('groups_before')} -> {stats.get('groups_after')} "
              f"({stats.get('groups_merged_away')} merged away)")
    if dup_groups:
        print("examples (image_ids sharing a hash):")
        for ids in dup_groups[:5]:
            print(f"  {ids}")
    return dup_groups


def assert_no_duplicate_straddles_split(df: pd.DataFrame, dup_groups: list[list[str]]) -> None:
    """Confirm the D15 leakage channel is closed: duplicates share one split."""
    print("\n=== D15 leakage check: no byte-duplicate pair straddles splits ===")
    split_of = dict(zip(df["image_id"].astype(str), df["split"].astype(str)))
    offenders = []
    for grp in dup_groups:
        splits = {split_of[i] for i in grp if i in split_of}
        if len(splits) > 1:
            offenders.append((grp, sorted(splits)))
    if offenders:
        print(f"FAIL: {len(offenders)} duplicate group(s) span multiple splits:")
        for grp, splits in offenders[:10]:
            print(f"  {grp} -> {splits}")
        raise SystemExit("D15 co-location failed: duplicates straddle splits.")
    print(f"OK: all {len(dup_groups)} duplicate groups land in a single split each.")


def report_fallback_concentration(df: pd.DataFrame) -> None:
    """D7 follow-up (b): is missing-lesion_id concentrated in a sex or label?"""
    print("\n=== Missing-lesion_id (group_id fallback) concentration ===")
    # A row used the fallback iff its group_id equals its own image_id (D7).
    from_fallback = df["group_id"].astype("string") == df["image_id"].astype("string")
    n_fb = int(from_fallback.sum())
    print(f"rows using image_id fallback (missing lesion_id): {n_fb} "
          f"({100.0 * n_fb / len(df):.2f}%)")

    tmp = df.assign(fallback=from_fallback)
    print("\nby sex (count, and fraction of that sex that is fallback):")
    sex_tab = tmp.groupby("sex", dropna=False)["fallback"].agg(["sum", "count", "mean"])
    print(sex_tab.rename(columns={"sum": "n_fallback", "count": "n_total", "mean": "frac"}))

    print("\nby label (count, and fraction of that label that is fallback):")
    lbl_tab = tmp.groupby("label")["fallback"].agg(["sum", "count", "mean"])
    print(lbl_tab.rename(columns={"sum": "n_fallback", "count": "n_total", "mean": "frac"}))


def report_subgroup_per_split(df: pd.DataFrame) -> None:
    """D1 / Section 4.4: pos/neg per subgroup (sex, age_group) per split.

    Rows missing a subgroup value simply do not join that subgroup (D6). The
    TEST split needs >=50 positives and >=50 negatives for the smallest subgroup.
    """
    print("\n=== Positives/negatives per subgroup per split (Section 4.4 gate) ===")
    for dim in ("sex", "age_group"):
        print(f"\n--- subgroup dimension: {dim} ---")
        sub = df[df[dim].notna()]
        tab = (
            sub.groupby(["split", dim, "label"]).size().unstack("label", fill_value=0)
        )
        tab = tab.rename(columns={0: "neg", 1: "pos"})
        for col in ("neg", "pos"):
            if col not in tab.columns:
                tab[col] = 0
        tab = tab[["neg", "pos"]]
        print(tab)

        # Flag the smallest TEST subgroup against the >=50/>=50 rule.
        if "test" in tab.index.get_level_values("split"):
            test_tab = tab.xs("test", level="split")
            print(f"  TEST-split check for {dim} (need pos>=50 AND neg>=50):")
            for value, row in test_tab.iterrows():
                ok = row["pos"] >= 50 and row["neg"] >= 50
                flag = "OK" if ok else "BELOW THRESHOLD"
                print(f"    {value!s:>8}: pos={int(row['pos'])}, neg={int(row['neg'])}  -> {flag}")


def build_cache(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Resize every image to image_size x image_size and write it to the cache (4.5).

    Gated behind --build-cache so the verification-gate run stays fast.
    """
    import os

    from PIL import Image
    from tqdm import tqdm

    size = int(cfg["image_size"])
    cache_dir = cfg["paths"]["cache_dir"]
    ext = cfg["paths"]["image_ext"]
    os.makedirs(cache_dir, exist_ok=True)
    print(f"\n=== Building {size}x{size} image cache -> {cache_dir} ===")
    for image_id, path in tqdm(
        zip(df["image_id"], df["path"]), total=len(df), desc="caching images"
    ):
        out_path = os.path.join(cache_dir, f"{image_id}{ext}")
        if os.path.exists(out_path):
            continue
        try:
            with Image.open(path) as im:
                im = im.convert("RGB").resize((size, size))
                im.save(out_path)
        except OSError:
            logger.warning("could not cache image %s (%s)", image_id, path)


def main() -> None:
    """Parse args, build metadata + splits, print the gate reports, write the split CSV."""
    parser = argparse.ArgumentParser(description="Prepare dataset metadata and splits.")
    parser.add_argument("--config", required=True, help="Path to a dataset YAML config.")
    parser.add_argument(
        "--build-cache",
        action="store_true",
        help="Also build the 224x224 image cache (slow; off by default).",
    )
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    set_seed(cfg["split"]["seed"])

    print(f"=== Loading metadata for dataset: {cfg['dataset']} ===")
    df = load_metadata(cfg)

    print("\n=== Per-column missing counts (D6) ===")
    log_missing_counts(logger, df, ["sex", "age", "age_group", "group_id", "label"])
    print(f"group_id filled from image_id fallback (D7): "
          f"{df.attrs.get('group_id_from_fallback', 'n/a')} rows")

    # D7 follow-ups + D15 co-location report.
    dup_groups = report_duplicate_colocation(df)
    report_fallback_concentration(df)

    # Build splits and write the CSV (left on disk for human review; NOT committed).
    df = make_splits(df, cfg["split"]["seed"], cfg["split"]["ratios"])
    write_splits(df, cfg["paths"]["split_path"])
    print(f"\nWrote split CSV -> {cfg['paths']['split_path']} "
          f"({len(df)} rows, columns image_id,split)")

    # D15: prove the leakage channel is closed on the real split.
    assert_no_duplicate_straddles_split(df, dup_groups)

    # Section 4.4 gate table.
    report_subgroup_per_split(df)

    if args.build_cache:
        build_cache(df, cfg)

    print("\nDone. Review the gate numbers above before freezing/committing the split.")


if __name__ == "__main__":
    main()
