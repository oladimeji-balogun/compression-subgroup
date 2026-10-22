"""Evaluation entry point (PROJECT_PLAN Sections 7, 9 / Section 11).

Scores ONE run on a split through the single evaluation path: load the checkpoint,
``predict`` on the split, write the Section 7.2 prediction file, compute overall +
subgroup metrics, and append the long-format rows to ``results/results.csv``
(append-only; rule 12.4). For the baseline, ``setting='base'`` and ``sparsity=0``.

Usage:
    poetry run python scripts/evaluate.py --config configs/isic2019.yaml \
        --model resnet18 --seed 0 --setting base --split test
"""

from __future__ import annotations

import argparse
import os
import subprocess
from datetime import datetime, timezone
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import ImageDataset, build_transforms
from src.data.metadata import load_metadata
from src.data.splits import load_splits
from src.evaluation.evaluate import attach_subgroups, predict, write_predictions
from src.evaluation.metrics import subgroup_metrics
from src.models.factory import build_model
from src.utils.device import get_device
from src.utils.logging import get_logger
from src.utils.results_log import RESULTS_COLUMNS, append_results
from src.utils.seed import set_seed

logger = get_logger("evaluate")

PREDICTIONS_DIR = os.path.join("results", "predictions")
RESULTS_PATH = os.path.join("results", "results.csv")


def _git_commit() -> str:
    """Return the current short git commit hash (or 'unknown')."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def _model_size_mb(model: torch.nn.Module) -> float:
    """Nominal float32 model size in MB = #params * 4 bytes / 1e6 (baseline).

    Quantization/pruning settings compute their own nominal sizes later; the baseline
    is plain float32.
    """
    n_params = sum(p.numel() for p in model.parameters())
    return float(n_params * 4 / 1e6)


def _load_configs(data_cfg_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    with open(data_cfg_path) as fh:
        data_cfg = yaml.safe_load(fh)
    exp_path = os.path.join(os.path.dirname(data_cfg_path), "experiment.yaml")
    with open(exp_path) as fh:
        exp_cfg = yaml.safe_load(fh)
    return data_cfg, exp_cfg


def evaluate_run(
    data_cfg_path: str, model_name: str, seed: int, setting: str, split: str
) -> str:
    """Evaluate one run on a split and append its rows to results.csv. Returns run_id."""
    data_cfg, exp_cfg = _load_configs(data_cfg_path)
    set_seed(seed)
    device = get_device()
    run_id = f"{data_cfg['dataset']}_{model_name}_{setting}_s{seed}"
    logger.info("evaluating run_id=%s split=%s device=%s", run_id, split, device)

    # Metadata + frozen split.
    meta = load_metadata(data_cfg)
    meta = meta.merge(load_splits(data_cfg["paths"]["split_path"]), on="image_id", how="inner")

    # Loader for the requested split (eval transform, no shuffle).
    transform = build_transforms(
        train=False, image_size=int(data_cfg["image_size"]),
        aug_cfg=exp_cfg.get("augmentation"), is_skin=data_cfg["dataset"] == "isic2019",
    )
    ds = ImageDataset(meta, split, transform, data_cfg["paths"]["cache_dir"],
                      data_cfg["paths"]["image_ext"])
    loader = DataLoader(ds, batch_size=int(exp_cfg["optimizer"]["batch_size"]),
                        shuffle=False, num_workers=4)

    # Build model and load the checkpoint for this run.
    model = build_model(model_name, pretrained=False)
    ckpt_path = os.path.join("checkpoints", f"{run_id}.pt")
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["state_dict"])
    logger.info("loaded checkpoint %s (val_auroc=%.4f)", ckpt_path, state.get("val_auroc", float("nan")))

    # Single evaluation path: predict, attach subgroups, persist the prediction file.
    preds = predict(model, loader, device)
    preds = attach_subgroups(preds, meta)
    pred_path = write_predictions(preds, run_id, split, PREDICTIONS_DIR)
    logger.info("wrote predictions -> %s (%d rows)", pred_path, len(preds))

    # Metrics (overall + subgroups) -> long-format results rows (Section 9).
    metrics = subgroup_metrics(preds)
    commit = _git_commit()
    ts = datetime.now(timezone.utc).isoformat()
    size_mb = _model_size_mb(model)
    sparsity = 0.0  # baseline/quantization carry 0 sparsity; pruning overrides later.

    metrics = metrics.assign(
        run_id=run_id, dataset=data_cfg["dataset"], model=model_name,
        setting=setting, seed=seed, git_commit=commit, timestamp=ts,
        split=split, model_size_mb=size_mb, sparsity=sparsity,
    )
    rows = metrics[RESULTS_COLUMNS]
    n = append_results(rows, RESULTS_PATH)
    logger.info("appended %d rows -> %s", n, RESULTS_PATH)

    # Console summary.
    overall = metrics[metrics["group_type"] == "overall"].iloc[0]
    logger.info("OVERALL %s: auroc=%.4f ece=%.4f n=%d (pos=%d neg=%d)",
                split, overall["auroc"], overall["ece"], overall["n"],
                overall["n_pos"], overall["n_neg"])
    for _, r in metrics[metrics["group_type"] != "overall"].iterrows():
        flag = "" if r["reportable"] else "  [below Section 4.4 threshold -> auroc NaN]"
        logger.info("  %s=%s: auroc=%.4f ece=%.4f n_pos=%d n_neg=%d%s",
                    r["group_type"], r["group_value"], r["auroc"], r["ece"],
                    r["n_pos"], r["n_neg"], flag)
    return run_id


def main() -> None:
    """Parse args and evaluate one run."""
    parser = argparse.ArgumentParser(description="Evaluate one run and log results.")
    parser.add_argument("--config", required=True, help="Dataset YAML config.")
    parser.add_argument("--model", required=True, help="Model name (e.g. resnet18).")
    parser.add_argument("--seed", type=int, required=True, help="Run seed.")
    parser.add_argument("--setting", default="base",
                        help="Setting code (base, q8/q6/q4, p30/p50/p70, ...).")
    parser.add_argument("--split", default="test", help="Split to evaluate.")
    args = parser.parse_args()
    evaluate_run(args.config, args.model, args.seed, args.setting, args.split)


if __name__ == "__main__":
    main()
