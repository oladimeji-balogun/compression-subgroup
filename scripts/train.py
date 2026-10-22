"""Baseline training entry point (PROJECT_PLAN Section 5 / Section 11).

Trains ONE full-precision baseline for a single (dataset, model, seed): full fine-tune
with AdamW, class-weighted BCE, cosine schedule, selecting the epoch with the best
VALIDATION AUROC (computed through the single evaluation path). Saves the best
checkpoint to ``checkpoints/<run_id>.pt`` where ``run_id = <dataset>_<model>_base_s<seed>``.

Usage:
    poetry run python scripts/train.py --config configs/isic2019.yaml \
        --model resnet18 --seed 0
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

logger = get_logger("train")


def _load_configs(data_cfg_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the dataset config and the shared experiment config."""
    with open(data_cfg_path) as fh:
        data_cfg = yaml.safe_load(fh)
    exp_path = os.path.join(os.path.dirname(data_cfg_path), "experiment.yaml")
    with open(exp_path) as fh:
        exp_cfg = yaml.safe_load(fh)
    return data_cfg, exp_cfg


def _attach_splits(df, split_path: str):
    """Join the frozen split CSV onto the metadata table by image_id."""
    splits = load_splits(split_path)
    merged = df.merge(splits, on="image_id", how="inner")
    if len(merged) != len(splits):
        logger.warning(
            "split/metadata row mismatch: %d split rows, %d joined", len(splits), len(merged)
        )
    return merged


def _pos_weight(df) -> torch.Tensor:
    """Class-weight for BCE from TRAIN-set class counts (Section 5)."""
    train = df[df["split"] == "train"]
    n_pos = int(train["label"].sum())
    n_neg = len(train) - n_pos
    weight = (n_neg / n_pos) if n_pos else 1.0
    return torch.tensor([weight], dtype=torch.float32)


def _make_loader(df, split, data_cfg, exp_cfg, train: bool, batch_size: int) -> DataLoader:
    """Build a DataLoader for one split with the appropriate transform."""
    is_skin = data_cfg["dataset"] == "isic2019"
    transform = build_transforms(
        train=train,
        image_size=int(data_cfg["image_size"]),
        aug_cfg=exp_cfg.get("augmentation"),
        is_skin=is_skin,
    )
    ds = ImageDataset(
        df=df,
        split=split,
        transform=transform,
        cache_dir=data_cfg["paths"]["cache_dir"],
        image_ext=data_cfg["paths"]["image_ext"],
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=4)


def train_one(
    data_cfg_path: str, model_name: str, seed: int, epochs_override: int | None = None
) -> str:
    """Train one baseline and save the best-val-AUROC checkpoint. Returns run_id.

    Args:
        data_cfg_path: Path to the dataset YAML config.
        model_name: Backbone name (e.g. ``resnet18``).
        seed: Training seed.
        epochs_override: If set, overrides ``optimizer.epochs`` (for smoke runs).
    """
    data_cfg, exp_cfg = _load_configs(data_cfg_path)
    set_seed(seed)
    device = get_device()
    opt = exp_cfg["optimizer"]
    run_id = f"{data_cfg['dataset']}_{model_name}_base_s{seed}"
    logger.info("run_id=%s device=%s", run_id, device)

    df = _attach_splits(load_metadata(data_cfg), data_cfg["paths"]["split_path"])
    bs = int(opt["batch_size"])
    train_loader = _make_loader(df, "train", data_cfg, exp_cfg, True, bs)
    val_loader = _make_loader(df, "val", data_cfg, exp_cfg, False, bs)

    model = build_model(model_name, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(df).to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(opt["lr"]), weight_decay=float(opt["weight_decay"])
    )
    epochs = int(epochs_override) if epochs_override else int(opt["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auroc = float("-inf")
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = os.path.join("checkpoints", f"{run_id}.pt")

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
        scheduler.step()

        # Model selection through the single evaluation path (Section 7.1).
        val_pred = predict(model, val_loader, device)
        y, p = val_pred["y_true"].to_numpy(), val_pred["p"].to_numpy()
        val_auroc = auroc(y, p)
        val_ece = ece(y, p)  # visibility only; selection is on AUROC (Section 5)
        train_loss = running / len(train_loader.dataset)
        logger.info(
            "epoch %d/%d: train_loss=%.4f val_auroc=%.4f val_ece=%.4f",
            epoch + 1, epochs, train_loss, val_auroc, val_ece,
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            torch.save(
                {"run_id": run_id, "model_name": model_name, "seed": seed,
                 "epoch": epoch, "val_auroc": val_auroc, "state_dict": model.state_dict()},
                ckpt_path,
            )
            logger.info("  new best val_auroc=%.4f -> saved %s", val_auroc, ckpt_path)

    logger.info("done. best val_auroc=%.4f  checkpoint=%s", best_auroc, ckpt_path)
    return run_id


def main() -> None:
    """Parse args and train one baseline."""
    parser = argparse.ArgumentParser(description="Train one baseline (dataset, model, seed).")
    parser.add_argument("--config", required=True, help="Dataset YAML config.")
    parser.add_argument("--model", required=True, help="Model name (e.g. resnet18).")
    parser.add_argument("--seed", type=int, required=True, help="Training seed.")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override optimizer.epochs (e.g. for a short smoke run).",
    )
    args = parser.parse_args()
    train_one(args.config, args.model, args.seed, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
