"""Compression entry point (PROJECT_PLAN Section 6 / Section 11).

Applies ONE compression setting to the trained baseline of the SAME seed and saves a
compressed checkpoint, which ``scripts/evaluate.py`` then scores through the single
evaluation path. Settings (Section 9):

  * ``q8`` / ``q6`` / ``q4``   -> simulated per-channel weight quantization, no retraining
  * ``p30`` / ``p50`` / ``p70`` -> global magnitude pruning + 3-epoch fine-tune (D14 lr)
  * ``p30_oneshot`` / ...       -> optional one-shot pruning, NO fine-tune (ablation)
  * ``ft0``                     -> control: NO pruning, then the identical +FT fine-tune
  * ``last_<setting>``          -> the same setting applied to the final-epoch ``last``
                                   baseline instead of ``base`` (D19 sensitivity analysis)

Usage:
    poetry run python scripts/compress.py --config configs/isic2019.yaml \
        --model resnet18 --seed 0 --setting q4
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.compression.pruning import finalize_pruning, measure_sparsity, prune_global
from src.compression.quantization import quantize_weights
from src.data.dataset import ImageDataset, build_transforms
from src.data.metadata import load_metadata
from src.data.splits import load_splits
from src.models.factory import build_model
from src.utils.device import get_device
from src.utils.logging import get_logger
from src.utils.run_id import split_setting
from src.utils.seed import set_seed

logger = get_logger("compress")


def _load_configs(data_cfg_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    with open(data_cfg_path) as fh:
        data_cfg = yaml.safe_load(fh)
    with open(os.path.join(os.path.dirname(data_cfg_path), "experiment.yaml")) as fh:
        exp_cfg = yaml.safe_load(fh)
    return data_cfg, exp_cfg


def _parse_setting(setting: str) -> tuple[str, float, bool]:
    """Parse a setting code into (kind, amount, oneshot).

    Returns kind in {'quant','prune','finetune'}, amount = bits or sparsity-fraction, and
    whether pruning is one-shot (no fine-tune). ``ft0`` is the no-pruning control: kind
    'finetune', sparsity 0, fine-tuned exactly like the pruned +FT runs.
    """
    if setting == "ft0":
        return "finetune", 0.0, False
    oneshot = setting.endswith("_oneshot")
    core = setting[: -len("_oneshot")] if oneshot else setting
    if core.startswith("q"):
        return "quant", float(int(core[1:])), False
    if core.startswith("p"):
        return "prune", int(core[1:]) / 100.0, oneshot
    raise ValueError(f"unknown setting {setting!r} (expected q<bits> or p<pct>[_oneshot])")


def _make_train_loader(meta, data_cfg, exp_cfg) -> DataLoader:
    """Train-split loader for the pruning fine-tune (same transforms as training)."""
    transform = build_transforms(
        train=True, image_size=int(data_cfg["image_size"]),
        aug_cfg=exp_cfg.get("augmentation"), is_skin=data_cfg["dataset"] == "isic2019",
    )
    ds = ImageDataset(meta, "train", transform, data_cfg["paths"]["cache_dir"],
                      data_cfg["paths"]["image_ext"])
    return DataLoader(ds, batch_size=int(exp_cfg["optimizer"]["batch_size"]),
                      shuffle=True, num_workers=4)


def _pos_weight(meta) -> torch.Tensor:
    train = meta[meta["split"] == "train"]
    n_pos = int(train["label"].sum())
    n_neg = len(train) - n_pos
    return torch.tensor([(n_neg / n_pos) if n_pos else 1.0], dtype=torch.float32)


def _finetune_pruned(model, meta, data_cfg, exp_cfg, device) -> None:
    """Fine-tune a masked model for the configured epochs at the D14 lr (mask fixed)."""
    pcfg = exp_cfg["pruning"]
    epochs = int(pcfg["finetune_epochs"])
    lr = float(pcfg["finetune_lr"])  # D14: small constant LR
    loader = _make_train_loader(meta, data_cfg, exp_cfg)
    criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(meta).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)  # constant LR, no scheduler
    model.to(device).train()
    for epoch in range(epochs):
        running = 0.0
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images).squeeze(1), labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
        logger.info("  finetune epoch %d/%d: train_loss=%.4f (sparsity=%.4f)",
                    epoch + 1, epochs, running / len(loader.dataset), measure_sparsity(model))


def compress_run(data_cfg_path: str, model_name: str, seed: int, setting: str) -> str:
    """Apply one compression setting to the same-seed baseline; save the checkpoint."""
    data_cfg, exp_cfg = _load_configs(data_cfg_path)
    set_seed(seed)
    device = get_device()
    dataset = data_cfg["dataset"]
    base_setting, core = split_setting(setting)
    base_run = f"{dataset}_{model_name}_{base_setting}_s{seed}"
    out_run = f"{dataset}_{model_name}_{setting}_s{seed}"
    kind, amount, oneshot = _parse_setting(core)
    logger.info("compress %s -> %s (kind=%s amount=%s oneshot=%s) device=%s",
                base_run, out_run, kind, amount, oneshot, device)

    # Load the trained baseline of the SAME seed (Section 6).
    model = build_model(model_name, pretrained=False)
    base_ckpt = os.path.join("checkpoints", f"{base_run}.pt")
    state = torch.load(base_ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"])

    sparsity = 0.0
    if kind == "quant":
        bits = int(amount)
        model = quantize_weights(model, bits)
        logger.info("quantized conv+linear weights to %d bits (D5)", bits)
    elif kind == "finetune":
        # ft0 control: the same fine-tune as p30/p50/p70, with no pruning mask.
        _finetune_pruned(model, _attach_meta(data_cfg), data_cfg, exp_cfg, device)
        logger.info("ft0 control: fine-tuned without pruning; measured sparsity=%.4f",
                    measure_sparsity(model))
    else:
        prune_global(model, amount)
        if not oneshot:
            _finetune_pruned(model, _attach_meta(data_cfg), data_cfg, exp_cfg, device)
        finalize_pruning(model)
        sparsity = measure_sparsity(model)
        logger.info("pruned to target %.2f; ACHIEVED sparsity=%.4f%s",
                    amount, sparsity, " (one-shot, no fine-tune)" if oneshot else "")

    os.makedirs("checkpoints", exist_ok=True)
    out_ckpt = os.path.join("checkpoints", f"{out_run}.pt")
    torch.save({"run_id": out_run, "model_name": model_name, "seed": seed,
                "setting": setting, "sparsity": sparsity,
                "state_dict": model.state_dict()}, out_ckpt)
    logger.info("saved compressed checkpoint -> %s", out_ckpt)
    return out_run


def _attach_meta(data_cfg):
    """Load metadata joined to the frozen split (train split needed for fine-tune)."""
    meta = load_metadata(data_cfg)
    return meta.merge(load_splits(data_cfg["paths"]["split_path"]), on="image_id", how="inner")


def main() -> None:
    """Parse args and run one compression setting."""
    parser = argparse.ArgumentParser(description="Apply one compression setting to a baseline.")
    parser.add_argument("--config", required=True, help="Dataset YAML config.")
    parser.add_argument("--model", required=True, help="Model name (e.g. resnet18).")
    parser.add_argument("--seed", type=int, required=True, help="Seed (matches the baseline).")
    parser.add_argument("--setting", required=True,
                        help="q8/q6/q4, p30/p50/p70, *_oneshot, or ft0 (control); "
                             "prefix last_ for the D19 final-epoch baseline.")
    args = parser.parse_args()
    compress_run(args.config, args.model, args.seed, args.setting)


if __name__ == "__main__":
    main()
