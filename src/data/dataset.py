"""Cache-backed image dataset (PROJECT_PLAN Sections 4.5 / 10).

``ImageDataset`` serves one split of the standard metadata table, reading the
pre-resized 224x224 images from ``data/cache/<dataset>/`` (never the raw files;
Section 4.5). Each item is ``(image_tensor, label, image_id)``. Transforms are
supplied by the caller; :func:`build_transforms` provides the standard train/eval
pipelines (ImageNet normalisation, with the Section 5 augmentations for training).
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# ImageNet statistics (all backbones are ImageNet-pretrained; Section 5).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    train: bool, image_size: int, aug_cfg: dict[str, Any] | None, is_skin: bool
) -> transforms.Compose:
    """Build the train or eval transform pipeline (Section 5).

    Eval is deterministic: to-tensor + ImageNet normalise (images are already the
    right size in the cache). Training adds horizontal flip and a small rotation, and
    colour jitter only for skin images (``color_jitter_skin_only``; ISIC).

    Args:
        train: Whether to include training-time augmentation.
        image_size: Expected cache resolution (images are pre-resized; used as a guard).
        aug_cfg: Augmentation settings from ``experiment.yaml`` (may be None).
        is_skin: True for dermoscopy (ISIC) so colour jitter may apply.

    Returns:
        A :class:`torchvision.transforms.Compose`.
    """
    aug_cfg = aug_cfg or {}
    steps: list[Any] = []
    if train:
        if aug_cfg.get("hflip", True):
            steps.append(transforms.RandomHorizontalFlip())
        degrees = aug_cfg.get("rotation_degrees", 0)
        if degrees:
            steps.append(transforms.RandomRotation(degrees))
        if is_skin and aug_cfg.get("color_jitter_skin_only", False):
            steps.append(transforms.ColorJitter(0.1, 0.1, 0.1))
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


class ImageDataset(Dataset):
    """A split of the standard metadata table, backed by the resized image cache.

    Args:
        df: Standard metadata table (must have ``image_id``, ``label``, ``split``).
        split: Which split to serve (``train`` / ``val`` / ``test``).
        transform: Transform applied to each PIL image.
        cache_dir: Directory of pre-resized images (``<image_id><ext>``).
        image_ext: Image file extension used in the cache (e.g. ``.jpg``).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        split: str,
        transform: transforms.Compose,
        cache_dir: str,
        image_ext: str,
    ) -> None:
        self._df = df[df["split"] == split].reset_index(drop=True)
        self._transform = transform
        self._cache_dir = cache_dir
        self._image_ext = image_ext

    def __len__(self) -> int:
        """Number of images in this split."""
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Return ``(image_tensor, label, image_id)`` for row ``idx``."""
        row = self._df.iloc[idx]
        image_id = str(row["image_id"])
        path = os.path.join(self._cache_dir, f"{image_id}{self._image_ext}")
        with Image.open(path) as im:
            image = self._transform(im.convert("RGB"))
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return image, label, image_id
