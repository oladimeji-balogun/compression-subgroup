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

from src.compression.pruning import measure_sparsity
from src.compression.quantization import nominal_size_mb
from src.data.dataset import ImageDataset, build_transforms
from src.data.metadata import load_metadata
from src.data.splits import load_splits
from src.evaluation.evaluate import attach_subgroups, predict, write_predictions
from src.evaluation.metrics import subgroup_metrics
from src.models.factory import build_model
from src.utils.device import get_device
from src.utils.logging import get_logger
from src.utils.results_log import RESULTS_COLUMNS, append_results
from src.utils.run_id import split_setting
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


def _size_and_sparsity(
    model: torch.nn.Module, setting: str, state: dict[str, Any]
) -> tuple[float, float]:
    """Return (nominal_size_mb, sparsity) for the run, by setting (Sections 6, 9).

    - Quantization (``q8/q6/q4``): nominal size counts quantized conv/linear weights at
      ``bits`` and everything else at float32; sparsity 0.
    - Pruning (``p30/...``): float32 nominal size; sparsity = achieved sparsity (from the
      compressed checkpoint, else measured).
    - Baseline (``base``) and the no-pruning fine-tune control (``ft0``): plain float32
      size; sparsity 0.

    A baseline-family prefix (``last_q4``, D19) is stripped first, so the rule above
    applies to the compression core.
    """
    setting = split_setting(setting)[1]
    if setting.startswith("q"):
        bits = int(setting[1:].split("_")[0])
        return nominal_size_mb(model, bits), 0.0
    n_params = sum(p.numel() for p in model.parameters())
    float32_mb = float(n_params * 4 / 1e6)
    if setting.startswith("p"):
        sparsity = float(state.get("sparsity", measure_sparsity(model)))
        return float32_mb, sparsity
    return float32_mb, 0.0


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
    logger.info("loaded checkpoint %s", ckpt_path)

    # Single evaluation path: predict, attach subgroups, persist the prediction file.
    preds = predict(model, loader, device)
    preds = attach_subgroups(preds, meta)
    pred_path = write_predictions(preds, run_id, split, PREDICTIONS_DIR)
    logger.info("wrote predictions -> %s (%d rows)", pred_path, len(preds))

    # Metrics (overall + subgroups) -> long-format results rows (Section 9).
    metrics = subgroup_metrics(preds)
    commit = _git_commit()
    ts = datetime.now(timezone.utc).isoformat()
    size_mb, sparsity = _size_and_sparsity(model, setting, state)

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
