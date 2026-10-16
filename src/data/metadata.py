"""Standard metadata table builder (PROJECT_PLAN Section 4.2).

``load_metadata`` converts EITHER dataset into the one standard table that every
downstream module consumes. The dataset-specific behaviour (paths, column names,
label rule, sex mapping, group_id fallback, age bands, age outlier rule) is driven
entirely by the config dict, so this single code path serves ISIC and NIH alike
(PROJECT_PLAN rule 12.6). Rows are NEVER dropped for missing sex/age (D6).
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from src.utils.hashing import duplicate_groups, hash_paths
from src.utils.logging import get_logger, log_missing_counts

logger = get_logger(__name__)

# The exact columns of the standard table (PROJECT_PLAN Section 4.2), in order.
STANDARD_COLUMNS: list[str] = [
    "image_id",
    "path",
    "group_id",
    "label",
    "sex",
    "age",
    "age_group",
]


def _read_source(dataset_cfg: dict[str, Any]) -> pd.DataFrame:
    """Read the raw CSV(s) and return a frame holding the configured source columns.

    ISIC ships a ground-truth CSV and a metadata CSV that are merged on the image id;
    NIH ships a single CSV. Columns are selected BY NAME (never by position) so the
    trailing empty/extra columns in the NIH file are ignored.
    """
    cols = dataset_cfg["columns"]
    paths = dataset_cfg["paths"]
    image_id_col = cols["image_id"]

    if "ground_truth_csv" in paths:
        # ISIC: merge ground truth (one-hot labels) with metadata (demographics).
        gt = pd.read_csv(paths["ground_truth_csv"])
        meta = pd.read_csv(paths["metadata_csv"])
        label_col = cols["label_source"]["column"]
        gt = gt[[image_id_col, label_col]]
        meta_cols = [image_id_col, cols["sex"], cols["age"]]
        if cols.get("group_id") and cols["group_id"] in meta.columns:
            meta_cols.append(cols["group_id"])
        meta = meta[list(dict.fromkeys(meta_cols))]
        df = gt.merge(meta, on=image_id_col, how="left")
    else:
        # NIH: single CSV, select the named columns.
        raw = pd.read_csv(paths["metadata_csv"])
        wanted = [image_id_col, cols["label_source"]["column"], cols["sex"], cols["age"]]
        if cols.get("group_id"):
            wanted.append(cols["group_id"])
        df = raw[list(dict.fromkeys(wanted))].copy()
    return df


def _build_label(df: pd.DataFrame, label_source: dict[str, Any]) -> pd.Series:
    """Build the binary 0/1 label from the configured rule (D11 / D1)."""
    kind = label_source["type"]
    if kind == "onehot_equals":
        # D11: ISIC label = (MEL == value).
        return (df[label_source["column"]] == label_source["value"]).astype(int)
    if kind == "token_in_pipe":
        # D1: NIH label = token present in pipe-separated Finding Labels.
        token = label_source["token"]
        col = df[label_source["column"]].fillna("").astype(str)
        return col.apply(lambda s: int(token in s.split("|"))).astype(int)
    raise ValueError(f"unknown label_source.type: {kind!r}")


def _build_paths(df: pd.DataFrame, dataset_cfg: dict[str, Any]) -> pd.Series:
    """Build the raw-image path for each row (images are not opened here)."""
    paths = dataset_cfg["paths"]
    ext = paths["image_ext"]
    ids = df["image_id"].astype(str)

    if "image_dir" in paths:
        # ISIC: a single flat directory.
        image_dir = paths["image_dir"]
        return ids.apply(lambda i: os.path.join(image_dir, f"{i}{ext}"))

    # NIH: resolve each id against the list of archive dirs (first existing match).
    image_dirs = paths["image_dirs"]

    def resolve(image_id: str) -> str:
        fname = image_id if image_id.endswith(ext) else f"{image_id}{ext}"
        for d in image_dirs:
            candidate = os.path.join(d, fname)
            if os.path.exists(candidate):
                return candidate
        # No match found: return the first-dir path so the missing file is visible later.
        return os.path.join(image_dirs[0], fname)

    return ids.apply(resolve)


def _build_age(df: pd.DataFrame, dataset_cfg: dict[str, Any]) -> pd.Series:
    """Coerce age to numeric; apply the outlier rule (D8). Never drops rows."""
    age_col = dataset_cfg["columns"]["age"]
    age = pd.to_numeric(df[age_col], errors="coerce")
    outlier_max = dataset_cfg.get("age_outlier_max")
    if outlier_max is not None:
        # D8: values above the cap become missing; the row is kept.
        age = age.mask(age > outlier_max)
    return age


def _build_age_group(age: pd.Series, dataset_cfg: dict[str, Any]) -> pd.Series:
    """Bucket age into <40 / 40-65 / >65; missing age stays missing (Section 4.2)."""
    bounds = dataset_cfg["age_boundaries"]
    young_max = bounds["young_max_exclusive"]  # exclusive upper bound for "<40"
    mid_max = bounds["mid_max_inclusive"]       # inclusive upper bound for "40-65"
    labels = bounds["labels"]

    def bucket(a: float) -> Any:
        if pd.isna(a):
            return pd.NA
        if a < young_max:
            return labels["young"]
        if a <= mid_max:
            return labels["mid"]
        return labels["old"]

    return age.apply(bucket).astype("string")


def _build_group_id(
    df: pd.DataFrame, dataset_cfg: dict[str, Any], image_id: pd.Series
) -> pd.Series:
    """Build group_id with the D7 fallback (image is its own group if missing).

    Args:
        df: The raw source frame (holds the raw group_id column, if any).
        dataset_cfg: Dataset config.
        image_id: The already-built standard ``image_id`` series, used as the fallback.
    """
    cols = dataset_cfg["columns"]
    group_col = cols.get("group_id")
    fallback = dataset_cfg.get("group_id_fallback")

    if not group_col or group_col not in df.columns:
        gid = pd.Series([pd.NA] * len(df), index=df.index, dtype="object")
    else:
        gid = df[group_col].astype("object")
        # Normalise empty strings to NA so the fallback catches them.
        gid = gid.where(~(gid.astype("string").str.strip() == ""), other=pd.NA)

    if fallback == "image_id":
        # D7: fill missing group ids with the image's own id.
        gid = gid.where(gid.notna(), image_id.astype("object"))
    return gid.astype("string")


def _union_find_components(
    members: pd.Series, dup_groups: list[list[str]]
) -> dict[str, str]:
    """Merge existing groups and duplicate groups into connected components (D15).

    Builds a union-find over two relations on images: (1) sharing the same existing
    ``group_id`` (lesion grouping or the D7 fallback), and (2) being byte-identical
    duplicates. Any images linked by either relation collapse into one component.

    Args:
        members: Series mapping ``image_id`` (index) -> existing ``group_id`` (value),
            with no missing group ids (the D7 fallback has already run).
        dup_groups: Lists of byte-identical ``image_id`` sets (size >= 2).

    Returns:
        Mapping ``image_id -> merged group_id``, where each component's id is the
        minimum existing ``group_id`` among its members (deterministic and stable).
    """
    parent: dict[str, str] = {img: img for img in members.index}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Union by smaller id so the representative is deterministic.
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            parent[hi] = lo

    # Relation 1: images sharing an existing group_id.
    for _, grp in members.groupby(members):
        ids = list(grp.index)
        for other in ids[1:]:
            union(ids[0], other)

    # Relation 2: byte-identical duplicates.
    for grp in dup_groups:
        present = [i for i in grp if i in parent]
        for other in present[1:]:
            union(present[0], other)

    # Each component's group_id = the minimum existing group_id among its members.
    comp_min_group: dict[str, str] = {}
    for img in members.index:
        root = find(img)
        g = str(members.loc[img])
        if root not in comp_min_group or g < comp_min_group[root]:
            comp_min_group[root] = g

    return {img: comp_min_group[find(img)] for img in members.index}


def _colocate_duplicates(out: pd.DataFrame) -> pd.DataFrame:
    """Co-locate byte-identical images under a shared group_id (D15). Drops no rows.

    Hashes every image's file bytes, then unions duplicate sets with existing
    group_id sets so byte-identical images (and any lesion groups they touch) land
    in a single group and therefore a single split. Row count is unchanged.

    Args:
        out: The standard table so far (must have ``image_id``, ``path``, ``group_id``).

    Returns:
        ``out`` with ``group_id`` rewritten to merged component ids. Stashes
        ``out.attrs['dedupe']`` with hashing/merge counts for the gate report.
    """
    digests, n_unreadable = hash_paths(out["image_id"], out["path"])
    dup_groups = duplicate_groups(digests)
    n_dup_images = sum(len(g) for g in dup_groups)

    members = pd.Series(
        out["group_id"].astype("string").values, index=out["image_id"].astype(str)
    )
    merged = _union_find_components(members, dup_groups)

    new_group = out["image_id"].astype(str).map(merged).astype("string")
    n_changed = int((new_group.values != out["group_id"].astype("string").values).sum())
    n_groups_before = out["group_id"].nunique()
    out = out.copy()
    out["group_id"] = new_group.values
    n_groups_after = out["group_id"].nunique()

    out.attrs["dedupe"] = {
        "images_hashed": len(out) - n_unreadable,
        "unreadable": n_unreadable,
        "duplicate_groups": len(dup_groups),
        "duplicate_images": n_dup_images,
        "group_ids_reassigned": n_changed,
        "groups_before": int(n_groups_before),
        "groups_after": int(n_groups_after),
        "groups_merged_away": int(n_groups_before - n_groups_after),
    }
    logger.info(
        "D15 co-location: %d duplicate groups (%d images); "
        "%d group_ids reassigned; groups %d -> %d",
        len(dup_groups), n_dup_images, n_changed, n_groups_before, n_groups_after,
    )
    return out


def load_metadata(dataset_cfg: dict[str, Any]) -> pd.DataFrame:
    """Build the Section 4.2 standard metadata table for either dataset.

    The output has exactly the columns ``image_id, path, group_id, label, sex, age,
    age_group``. Cleaning follows the Section 4.2 order: load, build label, build
    paths, map sex, build age (+ outlier rule D8), build group_id (+ fallback D7),
    co-locate byte-identical duplicates under a shared group_id (D15), build
    age_group, then report per-column missing counts. Rows are never dropped for
    missing sex/age (D6).

    Args:
        dataset_cfg: Parsed YAML config for a dataset (e.g. ``configs/isic2019.yaml``).

    Returns:
        The standard metadata DataFrame. ``df.attrs['missing_counts']`` holds the
        per-column missing counts, and ``df.attrs['group_id_from_fallback']`` holds
        the number of rows whose group_id came from the D7 fallback.
    """
    cols = dataset_cfg["columns"]
    df = _read_source(dataset_cfg)

    out = pd.DataFrame(index=df.index)
    out["image_id"] = df[cols["image_id"]].astype("string")
    out["label"] = _build_label(df, cols["label_source"])

    # Map sex via config; anything unmapped/blank becomes missing (D6).
    sex_map = dataset_cfg.get("mappings", {}).get("sex", {})
    raw_sex = df[cols["sex"]].astype("string")
    out["sex"] = raw_sex.map(sex_map).astype("string")

    out["age"] = _build_age(df, dataset_cfg)
    out["age_group"] = _build_age_group(out["age"], dataset_cfg)

    group_before = _raw_group_missing(df, dataset_cfg)
    out["group_id"] = _build_group_id(df, dataset_cfg, out["image_id"])
    out["path"] = _build_paths(out, dataset_cfg)

    out = out[STANDARD_COLUMNS]

    # D15: co-locate byte-identical duplicates under a shared group_id so they cannot
    # straddle splits. On by default; a config can set dedupe: false to skip hashing.
    if dataset_cfg.get("dedupe", True):
        out = _colocate_duplicates(out)
    else:
        logger.info("D15 co-location disabled (dedupe: false) — skipping hashing")

    # Report and stash missing counts (D6). group_id should never be missing after D7.
    missing = log_missing_counts(logger, out, ["sex", "age", "age_group", "group_id", "label"])
    out.attrs["missing_counts"] = missing
    out.attrs["group_id_from_fallback"] = group_before
    logger.info("group_id filled from fallback for %d rows (D7)", group_before)
    logger.info("loaded %d rows; positives=%d (%.4f)", len(out), int(out["label"].sum()),
                float(out["label"].mean()))
    return out


def _raw_group_missing(df: pd.DataFrame, dataset_cfg: dict[str, Any]) -> int:
    """Count rows whose raw group_id column is missing/blank (pre-fallback)."""
    group_col = dataset_cfg["columns"].get("group_id")
    if not group_col or group_col not in df.columns:
        return len(df)
    raw = df[group_col].astype("string")
    return int((raw.isna() | (raw.str.strip() == "")).sum())
