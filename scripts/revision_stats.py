"""Seed-level statistics for the camera-ready revision (Reviewer 1 points 1-3; Reviewer 2
points 3-5; Reviewer 3 point 1).

For every comparison ``ref -> comp`` (same model, same seeds) this writes one row per
metric and subgroup with:

* the per-seed differences ``metric(comp) - metric(ref)`` read from ``results.csv`` (logged
  metrics, single evaluation path), their mean, the 95% seed t-interval (n_seeds - 1 df) and
  its half-width = the minimum detectable seed-mean change (paper Section 3.7);
* for AUROC, a TOST equivalence test against the configured margin (90% t-interval);
* the seed-pooled paired bootstrap of the seed-mean difference from the saved prediction
  files (95% and 90% intervals; conditional on the frozen split, test-sampling only).

Subgroup contrasts (``kind='contrast'``, difference of differences ``Δ(A) - Δ(B)``, all
pairs of the five subgroups as in ``stats.csv``) get the same seed-level and pooled
summaries.

Comparisons: every compressed setting and ``ft0`` against its baseline, the +FT pruning runs
against ``ft0``, and, when the D19 runs exist, the same for the ``last`` family plus
``base -> last``. Missing prediction files are skipped, so the script can be rerun as runs
finish. Each comparison is cached in :data:`CACHE_DIR` (prediction files are immutable once
written), so a rerun only computes new comparisons; delete the cache to recompute. Output
(derived, deterministic, safe to regenerate): ``results/tables/RV_seed_stats.csv``.

Usage:
    poetry run python scripts/revision_stats.py --config configs/isic2019.yaml
"""

from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd
import yaml

from src.analysis.aggregate import MODELS, SUBGROUPS, load_results
from src.data.metadata import load_metadata
from src.evaluation.stats import pooled_paired_bootstrap, seed_t_interval, tost
from src.utils.logging import get_logger

logger = get_logger("revision_stats")

PREDICTIONS_DIR = os.path.join("results", "predictions")
RESULTS_PATH = os.path.join("results", "results.csv")
OUT_PATH = os.path.join("results", "tables", "RV_seed_stats.csv")
CACHE_DIR = os.path.join(".agents", "tasks", "rv_cache")
GROUPS: list[tuple[str, str]] = [("overall", "all")] + SUBGROUPS
CONTRASTS = list(itertools.combinations(SUBGROUPS, 2))
COMPRESSED = ["q8", "q6", "q4", "p30", "p50", "p70",
              "p30_oneshot", "p50_oneshot", "p70_oneshot", "ft0"]
FT_PRUNED = ["p30", "p50", "p70"]


def comparisons() -> list[tuple[str, str]]:
    """All ``(ref_setting, comp_setting)`` pairs, main study first, then D19."""
    pairs = [("base", s) for s in COMPRESSED] + [("ft0", s) for s in FT_PRUNED]
    pairs += [("base", "last")]
    pairs += [("last", f"last_{s}") for s in COMPRESSED]
    pairs += [("last_ft0", f"last_{s}") for s in FT_PRUNED]
    return pairs


def _pred_path(dataset: str, model: str, setting: str, seed: int, split: str) -> str:
    return os.path.join(PREDICTIONS_DIR, f"{dataset}_{model}_{setting}_s{seed}_{split}.csv")


def _seed_diffs(results: pd.DataFrame, model: str, ref: str, comp: str, metric: str,
                group: tuple[str, str], seeds: list[int]) -> np.ndarray:
    """Per-seed ``metric(comp) - metric(ref)`` from the logged results rows."""
    r = results[(results["model"] == model) & (results["group_type"] == group[0])
                & (results["group_value"].astype(str) == group[1])]
    r = r.set_index(["setting", "seed"])[metric]
    return np.array([r.loc[(comp, s)] - r.loc[(ref, s)] for s in seeds], dtype=float)


def _seed_columns(d: np.ndarray, seeds: list[int], metric: str, margin: float,
                  equivalence: bool) -> dict:
    """Per-seed values, seed mean/SD, 95% t-interval, MDE and (optionally) TOST."""
    row = {f"d_s{s}": v for s, v in zip(seeds, d)}
    if np.isnan(d).any():  # AUROC not reportable for the group
        return row
    mean, lo, hi = seed_t_interval(d, 95.0)
    row.update({"seed_mean": mean, "seed_sd": float(d.std(ddof=1)),
                "t95_low": lo, "t95_high": hi, "mde95": hi - mean})
    if equivalence and metric == "auroc":
        t = tost(d, margin)
        row.update({"tost_margin": margin, "t90_low": t["ci_low"], "t90_high": t["ci_high"],
                    "p_tost": t["p_tost"], "equivalent": t["equivalent"]})
    return row


def _comparison_rows(results: pd.DataFrame, pairs: list, gid: pd.Series, model: str,
                     ref: str, comp: str, seeds: list[int], margin: float,
                     n_resamples: int) -> list[dict]:
    """All metric × group/contrast rows for one ``ref -> comp`` comparison."""
    rows = []
    for metric in ("auroc", "ece"):
        boot = pooled_paired_bootstrap(pairs, gid, GROUPS, metric=metric,
                                       n_resamples=n_resamples, seed=0, contrasts=CONTRASTS)
        for _, b in boot.iterrows():
            if b["kind"] == "degradation":
                g = (b["group_type"], b["group_value"])
                d = _seed_diffs(results, model, ref, comp, metric, g, seeds)
            else:
                ta, tb = b["group_type"].split("|")
                va, vb = b["group_value"].split(" - ")
                d = (_seed_diffs(results, model, ref, comp, metric, (ta, va), seeds)
                     - _seed_diffs(results, model, ref, comp, metric, (tb, vb), seeds))
            row = {"model": model, "ref": ref, "comp": comp, "metric": metric,
                   "kind": b["kind"], "group_type": b["group_type"],
                   "group_value": b["group_value"]}
            row.update(_seed_columns(d, seeds, metric, margin, b["kind"] == "degradation"))
            if "seed_mean" in row:
                row.update({k: b[k] for k in ("observed", "point", "ci95_low", "ci95_high",
                                              "ci90_low", "ci90_high")})
                row["boot_excludes_zero"] = bool(not (b["ci95_low"] <= 0 <= b["ci95_high"]))
            rows.append(row)
    return rows


def run(data_cfg_path: str, split: str = "test") -> pd.DataFrame:
    """Compute every available comparison and write :data:`OUT_PATH`."""
    with open(data_cfg_path) as fh:
        data_cfg = yaml.safe_load(fh)
    with open(os.path.join(os.path.dirname(data_cfg_path), "experiment.yaml")) as fh:
        exp_cfg = yaml.safe_load(fh)
    dataset = data_cfg["dataset"]
    seeds = [int(s) for s in exp_cfg["train_seeds"]]
    margin = float(exp_cfg["evaluation"]["equivalence_margin_auroc"])
    n_resamples = int(exp_cfg["evaluation"]["bootstrap_resamples"])

    results = load_results(RESULTS_PATH, split=split)
    meta = load_metadata(data_cfg)
    gid = pd.Series(meta["group_id"].astype(str).values,
                    index=meta["image_id"].astype(str).values)

    os.makedirs(CACHE_DIR, exist_ok=True)
    frames = []
    for model in MODELS:
        for ref, comp in comparisons():
            paths = [(_pred_path(dataset, model, ref, s, split),
                      _pred_path(dataset, model, comp, s, split)) for s in seeds]
            if not all(os.path.exists(a) and os.path.exists(b) for a, b in paths):
                continue
            cache = os.path.join(CACHE_DIR, f"{model}_{ref}__{comp}_{split}_B{n_resamples}"
                                            f"_m{margin:g}.csv")
            if os.path.exists(cache):
                frames.append(pd.read_csv(cache))
                continue
            logger.info("%s: %s -> %s", model, ref, comp)
            pairs = [(pd.read_csv(a), pd.read_csv(b)) for a, b in paths]
            df = pd.DataFrame(_comparison_rows(results, pairs, gid, model, ref, comp, seeds,
                                               margin, n_resamples))
            df.to_csv(cache, index=False)
            frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    logger.info("wrote %d rows -> %s", len(out), OUT_PATH)
    return out


def main() -> None:
    """Parse args and write the revision seed-statistics table."""
    parser = argparse.ArgumentParser(description="Seed-level revision statistics.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    run(args.config, args.split)


if __name__ == "__main__":
    main()
