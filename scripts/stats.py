"""Paired-bootstrap analysis entry point (PROJECT_PLAN Section 8 / 9).

Loads the saved baseline and compressed prediction files for a run, joins ``group_id``
from the metadata (the resampling unit, D9), runs the paired bootstrap for AUROC and
ECE degradation plus the subgroup contrasts, and appends the results to
``results/stats.csv``. No model is rerun — everything is computed from the prediction
files (D13).

Usage:
    poetry run python scripts/stats.py --config configs/isic2019.yaml \
        --model resnet18 --seed 0 --setting q4 --split test
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import pandas as pd
import yaml

from src.data.metadata import load_metadata
from src.evaluation.metrics import GROUP_DIMENSIONS
from src.evaluation.stats import paired_bootstrap
from src.utils.logging import get_logger
from src.utils.run_id import split_setting
from src.utils.seed import set_seed

logger = get_logger("stats")

PREDICTIONS_DIR = os.path.join("results", "predictions")
STATS_PATH = os.path.join("results", "stats.csv")


def _subgroup_list(pred: pd.DataFrame) -> list[tuple[str, str]]:
    """Overall + every observed subgroup value across the reporting dimensions."""
    groups: list[tuple[str, str]] = [("overall", "all")]
    for dim in GROUP_DIMENSIONS:
        for value in sorted(pred[pred[dim].notna()][dim].astype(str).unique()):
            groups.append((dim, value))
    return groups


def run_stats(data_cfg_path: str, model_name: str, seed: int, setting: str, split: str) -> str:
    """Bootstrap degradation + contrasts for one compressed run vs its baseline."""
    with open(data_cfg_path) as fh:
        data_cfg = yaml.safe_load(fh)
    set_seed(seed)
    dataset = data_cfg["dataset"]
    base_run = f"{dataset}_{model_name}_{split_setting(setting)[0]}_s{seed}"
    comp_run = f"{dataset}_{model_name}_{setting}_s{seed}"
    logger.info("bootstrap %s vs %s (%s)", comp_run, base_run, split)

    base = pd.read_csv(os.path.join(PREDICTIONS_DIR, f"{base_run}_{split}.csv"))
    comp = pd.read_csv(os.path.join(PREDICTIONS_DIR, f"{comp_run}_{split}.csv"))

    # group_id is the resampling unit (D9); join it from the metadata by image_id.
    meta = load_metadata(data_cfg)
    gid = pd.Series(meta["group_id"].astype(str).values,
                    index=meta["image_id"].astype(str).values)

    groups = _subgroup_list(base)
    frames = []
    for metric in ("auroc", "ece"):
        res = paired_bootstrap(base, comp, gid, groups, metric=metric, seed=seed)
        frames.append(res)
    stats = pd.concat(frames, ignore_index=True)
    stats = stats.assign(
        dataset=dataset, model=model_name, setting=setting, seed=seed,
        baseline_run=base_run, compressed_run=comp_run, split=split,
    )

    os.makedirs(os.path.dirname(STATS_PATH), exist_ok=True)
    write_header = not os.path.exists(STATS_PATH)
    stats.to_csv(STATS_PATH, mode="a", header=write_header, index=False)
    logger.info("appended %d stats rows -> %s", len(stats), STATS_PATH)

    # Console summary of the degradation CIs and any significant contrasts.
    for metric in ("auroc", "ece"):
        logger.info("--- %s degradation (comp - base), 95%% CI ---", metric)
        sub = stats[(stats["metric"] == metric) & (stats["kind"] == "degradation")]
        for _, r in sub.iterrows():
            star = " *" if r["excludes_zero"] else ""
            note = "" if r["reportable"] else "  [small group]"
            logger.info("  %-10s %-8s: %+.4f [%+.4f, %+.4f]%s%s",
                        r["group_type"], r["group_value"], r["point"],
                        r["ci_low"], r["ci_high"], star, note)
        sig = stats[(stats["metric"] == metric) & (stats["kind"] == "contrast")
                    & (stats["excludes_zero"])]
        for _, r in sig.iterrows():
            logger.info("  CONTRAST %s (%s): %+.4f [%+.4f, %+.4f]  excludes 0",
                        r["group_value"], r["group_type"], r["point"],
                        r["ci_low"], r["ci_high"])
    return comp_run


def main() -> None:
    """Parse args and run the bootstrap analysis for one run."""
    parser = argparse.ArgumentParser(description="Paired bootstrap for one compressed run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--setting", required=True, help="Compressed setting (e.g. q4).")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    run_stats(args.config, args.model, args.seed, args.setting, args.split)


if __name__ == "__main__":
    main()
