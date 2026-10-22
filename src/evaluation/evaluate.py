"""The single evaluation path (PROJECT_PLAN Section 7.1 / Section 10).

``predict`` is the ONLY function that runs a model over a loader and returns per-image
probabilities (rule 12.2). Baseline and compressed models are scored by this same code.
Phase 2 returns the minimal prediction table (``image_id``, ``y_true``, ``p``) used for
validation model selection; Phase 3 enriches it with the ``sex``/``age_group`` columns
and writes the Section 7.2 prediction files.
"""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import DataLoader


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
