"""The single evaluation path (PROJECT_PLAN Section 7.1 / Section 10).

``predict`` is the ONLY function that runs a model over a loader and returns per-image
probabilities (rule 12.2). Baseline and compressed models are scored by this same code.
``attach_subgroups`` adds the ``sex``/``age_group`` columns from the metadata table and
``write_predictions`` persists the Section 7.2 prediction file; all downstream metrics
and bootstrap statistics are computed from those files.
"""

from __future__ import annotations

import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

# Columns of the persisted prediction file (PROJECT_PLAN Section 7.2).
PREDICTION_COLUMNS: list[str] = ["image_id", "y_true", "p", "sex", "age_group"]


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    """Run ``model`` over ``loader`` and return per-image probabilities.

    Args:
        model: A single-logit binary classifier.
        loader: Yields ``(image_tensor, label, image_id)`` batches.
        device: Device to run inference on.

    Returns:
        DataFrame with columns ``image_id``, ``y_true``, ``p`` (positive-class
        probability via sigmoid), one row per image, in loader order.
    """
    model.eval()
    model.to(device)
    image_ids: list[str] = []
    y_true: list[float] = []
    probs: list[float] = []
    for images, labels, ids in loader:
        images = images.to(device)
        logits = model(images).squeeze(1)
        p = torch.sigmoid(logits).float().cpu()
        probs.extend(p.tolist())
        y_true.extend(labels.float().tolist())
        image_ids.extend(list(ids))
    return pd.DataFrame({"image_id": image_ids, "y_true": y_true, "p": probs})


def attach_subgroups(pred_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """Join ``sex`` and ``age_group`` onto predictions by ``image_id`` (Section 7.2).

    Args:
        pred_df: Output of :func:`predict` (``image_id``, ``y_true``, ``p``).
        meta_df: Standard metadata table (must have ``image_id``, ``sex``, ``age_group``).

    Returns:
        ``pred_df`` with ``sex`` and ``age_group`` columns added, in the Section 7.2
        column order.
    """
    sub = meta_df[["image_id", "sex", "age_group"]].copy()
    sub["image_id"] = sub["image_id"].astype(str)
    out = pred_df.copy()
    out["image_id"] = out["image_id"].astype(str)
    out = out.merge(sub, on="image_id", how="left")
    return out[PREDICTION_COLUMNS]


def write_predictions(pred_df: pd.DataFrame, run_id: str, split: str, out_dir: str) -> str:
    """Write the Section 7.2 prediction file ``<out_dir>/<run_id>_<split>.csv``.

    Args:
        pred_df: Predictions with the Section 7.2 columns.
        run_id: Run identifier (Section 9), e.g. ``isic2019_resnet18_base_s0``.
        split: Split name (e.g. ``test``).
        out_dir: Directory for prediction files (e.g. ``results/predictions``).

    Returns:
        The path written.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{run_id}_{split}.csv")
    pred_df[PREDICTION_COLUMNS].to_csv(path, index=False)
    return path
