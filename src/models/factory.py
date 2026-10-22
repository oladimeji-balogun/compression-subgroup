"""Model factory (PROJECT_PLAN Section 5 / Section 10).

``build_model`` returns an ImageNet-pretrained backbone with its classifier replaced
by a single-logit head, so probability = ``sigmoid(logit)`` for the binary task. Three
backbones are supported by name: ``resnet18``, ``mobilenetv3_small`` (D4) and
``deit_tiny``. ResNet18 and MobileNetV3 come from torchvision; DeiT-Tiny from timm.
"""

from __future__ import annotations

import timm
import torch.nn as nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)

# Canonical model names accepted by build_model (PROJECT_PLAN Section 5).
SUPPORTED_MODELS: tuple[str, ...] = ("resnet18", "mobilenetv3_small", "deit_tiny")


def _build_resnet18(pretrained: bool) -> nn.Module:
    """ResNet18 with the final fc replaced by a one-logit head."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def _build_mobilenetv3_small(pretrained: bool) -> nn.Module:
    """MobileNetV3-small (D4) with the final classifier layer set to one logit."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 1)
    return model


def _build_deit_tiny(pretrained: bool) -> nn.Module:
    """DeiT-Tiny (timm) with a one-logit classification head."""
    return timm.create_model(
        "deit_tiny_patch16_224", pretrained=pretrained, num_classes=1
    )


_BUILDERS = {
    "resnet18": _build_resnet18,
    "mobilenetv3_small": _build_mobilenetv3_small,
    "deit_tiny": _build_deit_tiny,
}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Build a pretrained backbone with a single-logit binary head.

    Args:
        name: One of ``resnet18``, ``mobilenetv3_small``, ``deit_tiny``.
        pretrained: Load ImageNet-pretrained weights (default True).

    Returns:
        A :class:`torch.nn.Module` whose output is a single logit per image;
        apply ``sigmoid`` for the positive-class probability.

    Raises:
        ValueError: If ``name`` is not a supported model.
    """
    if name not in _BUILDERS:
        raise ValueError(
            f"unknown model {name!r}; supported: {', '.join(SUPPORTED_MODELS)}"
        )
    return _BUILDERS[name](pretrained)
