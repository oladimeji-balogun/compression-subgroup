"""Baseline hyperparameter sweep on VALIDATION metrics only (exploration).

The current baseline overfits (val AUROC peaks at epoch 1, high val ECE). This script
trains a few short configurations and reports val AUROC and val ECE per epoch so a
better-calibrated baseline config can be chosen. It writes NOTHING to checkpoints/ or
results.csv and NEVER touches the test split (model selection uses validation only,
rule 12.3). It is an exploration tool; the chosen config is then set in experiment.yaml
and the real baseline is retrained with scripts/train.py.

Usage:
    poetry run python scripts/tune_baseline.py --config configs/isic2019.yaml \
        --model resnet18 --seed 0 --epochs 8
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import ImageDataset, build_transforms
from src.data.metadata import load_metadata
from src.data.splits import load_splits
from src.evaluation.evaluate import predict
from src.evaluation.metrics import auroc, ece
from src.models.factory import build_model
from src.utils.device import get_device
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger("tune")

# Candidate configs to compare (lr, weight_decay). Each is a principled anti-overfit
# move relative to the current baseline (lr 1e-4, wd 1e-4).
CANDIDATES: list[dict[str, float]] = [
    {"lr": 1e-4, "weight_decay": 1e-4},   # current baseline (reference)
    {"lr": 5e-5, "weight_decay": 1e-4},   # lower LR
    {"lr": 3e-5, "weight_decay": 1e-4},   # lower still
    {"lr": 5e-5, "weight_decay": 1e-3},   # lower LR + stronger regularisation
]


def _loaders(data_cfg: dict[str, Any], exp_cfg: dict[str, Any]):
    df = load_metadata(data_cfg).merge(
        load_splits(data_cfg["paths"]["split_path"]), on="image_id", how="inner"
    )
    bs = int(exp_cfg["optimizer"]["batch_size"])
    is_skin = data_cfg["dataset"] == "isic2019"
    tr_tf = build_transforms(True, int(data_cfg["image_size"]), exp_cfg.get("augmentation"), is_skin)
    va_tf = build_transforms(False, int(data_cfg["image_size"]), exp_cfg.get("augmentation"), is_skin)
    cache, ext = data_cfg["paths"]["cache_dir"], data_cfg["paths"]["image_ext"]
    train = DataLoader(ImageDataset(df, "train", tr_tf, cache, ext), batch_size=bs,
                       shuffle=True, num_workers=4)
    val = DataLoader(ImageDataset(df, "val", va_tf, cache, ext), batch_size=bs,
                     shuffle=False, num_workers=4)
    pos = int(df[df["split"] == "train"]["label"].sum())
    neg = len(df[df["split"] == "train"]) - pos
    pos_weight = torch.tensor([(neg / pos) if pos else 1.0], dtype=torch.float32)
    return train, val, pos_weight


def _train_candidate(model_name, cand, epochs, train, val, pos_weight, device):
    """Train one candidate; return the best (val_auroc, its val_ece, epoch) seen."""
    model = build_model(model_name, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cand["lr"],
                                  weight_decay=cand["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best = {"val_auroc": float("-inf"), "val_ece": float("nan"), "epoch": -1}
    for epoch in range(epochs):
        model.train()
        for images, labels, _ in train:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images).squeeze(1), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()
        pred = predict(model, val, device)
        y, p = pred["y_true"].to_numpy(), pred["p"].to_numpy()
        a, e = auroc(y, p), ece(y, p)
        logger.info("  lr=%.0e wd=%.0e epoch %d/%d: val_auroc=%.4f val_ece=%.4f",
                    cand["lr"], cand["weight_decay"], epoch + 1, epochs, a, e)
        if a > best["val_auroc"]:
            best = {"val_auroc": a, "val_ece": e, "epoch": epoch + 1}
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only baseline sweep.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    with open(args.config) as fh:
        data_cfg = yaml.safe_load(fh)
    with open(os.path.join(os.path.dirname(args.config), "experiment.yaml")) as fh:
        exp_cfg = yaml.safe_load(fh)

    device = get_device()
    logger.info("baseline sweep: %s %s seed=%d epochs=%d device=%s",
                data_cfg["dataset"], args.model, args.seed, args.epochs, device)

    results = []
    for cand in CANDIDATES:
        set_seed(args.seed)  # reseed per candidate for a fair comparison
        train, val, pos_weight = _loaders(data_cfg, exp_cfg)
        logger.info("=== candidate lr=%.0e wd=%.0e ===", cand["lr"], cand["weight_decay"])
        best = _train_candidate(args.model, cand, args.epochs, train, val, pos_weight, device)
        results.append({**cand, **best})

    logger.info("\n=== SWEEP SUMMARY (best val epoch per candidate) ===")
    logger.info("%-10s %-10s %-6s %-10s %-10s", "lr", "wd", "epoch", "val_auroc", "val_ece")
    for r in sorted(results, key=lambda x: (-x["val_auroc"], x["val_ece"])):
        logger.info("%-10.0e %-10.0e %-6d %-10.4f %-10.4f",
                    r["lr"], r["weight_decay"], r["epoch"], r["val_auroc"], r["val_ece"])


if __name__ == "__main__":
    main()
