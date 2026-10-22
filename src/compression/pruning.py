"""Global unstructured magnitude pruning (PROJECT_PLAN Section 6.2 / Section 10 / D5).

Global unstructured magnitude pruning of conv and linear weights at 30/50/70% using
``torch.nn.utils.prune``, EXCLUDING the final classification layer (D5). The main
setting prunes, then fine-tunes for 3 epochs with the mask held fixed (D14: lr 1e-5),
then makes the pruning permanent. ``measure_sparsity`` reports the sparsity actually
achieved — it is measured, never assumed (Section 6.2). No inference-speed claims are
made for unstructured pruning (rule 12.12).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

# Layer types eligible for pruning (conv + linear), minus the final classifier (D5).
_PRUNABLE = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)


def _final_classifier(model: nn.Module) -> nn.Module | None:
    """Best-effort identify the final classification Linear to EXCLUDE (D5).

    Handles the three project backbones: resnet18 (``model.fc``), mobilenetv3_small
    (``model.classifier[-1]``) and deit_tiny (``model.head``). Falls back to the last
    ``nn.Linear`` encountered in module order.
    """
    for attr in ("fc", "head"):
        layer = getattr(model, attr, None)
        if isinstance(layer, nn.Linear):
            return layer
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Sequential) and isinstance(classifier[-1], nn.Linear):
        return classifier[-1]
    if isinstance(classifier, nn.Linear):
        return classifier
    last_linear = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    return last_linear


def _prunable_params(model: nn.Module) -> list[tuple[nn.Module, str]]:
    """Return (module, 'weight') pairs for all prunable layers except the classifier."""
    excluded = _final_classifier(model)
    params = []
    for module in model.modules():
        if isinstance(module, _PRUNABLE) and module is not excluded and module.weight is not None:
            params.append((module, "weight"))
    return params


def prune_global(model: nn.Module, sparsity: float) -> nn.Module:
    """Apply global unstructured L1 magnitude pruning in place; returns the model.

    Installs pruning masks (weights are not yet removed permanently) so a subsequent
    fine-tune can run with the mask held fixed. Call :func:`finalize_pruning` afterward
    to bake the mask into the weights.

    Args:
        model: The model to prune (modified in place).
        sparsity: Target global fraction of prunable weights to zero (e.g. 0.70).

    Returns:
        The same model, now carrying pruning reparametrizations.
    """
    params = _prunable_params(model)
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=sparsity)
    return model


def finalize_pruning(model: nn.Module) -> nn.Module:
    """Make pruning permanent by removing the reparametrization; returns the model.

    After this the zeros are baked into ``weight`` and the ``weight_orig``/``weight_mask``
    buffers are gone, so the checkpoint is a plain sparse-valued model.

    Args:
        model: A model that has been through :func:`prune_global`.

    Returns:
        The same model with pruning made permanent.
    """
    for module, name in _prunable_params(model):
        if prune.is_pruned(module):
            prune.remove(module, name)
    return model


def measure_sparsity(model: nn.Module) -> float:
    """Measure the achieved sparsity over PRUNABLE weights (Section 6.2).

    Counts zero-valued elements among the weights of prunable layers (excluding the
    classifier), handling both the masked state (``weight_mask`` present) and the
    finalized state (zeros baked into ``weight``).

    Args:
        model: The model to measure.

    Returns:
        Fraction of prunable weight elements that are zero, in [0, 1].
    """
    total = 0
    zeros = 0
    for module, _ in _prunable_params(model):
        mask = getattr(module, "weight_mask", None)
        if mask is not None:
            total += mask.numel()
            zeros += int((mask == 0).sum())
        else:
            w = module.weight
            total += w.numel()
            zeros += int((w == 0).sum())
    return float(zeros / total) if total else 0.0
