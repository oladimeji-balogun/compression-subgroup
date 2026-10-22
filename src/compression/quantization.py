"""Simulated weight quantization (PROJECT_PLAN Section 6.1 / Section 10 / D5).

Symmetric, uniform, per-output-channel quantization of conv and linear WEIGHTS only,
at 8/6/4 bits. "Simulated" = weights are quantized then dequantized back to float, so
the identical procedure applies to CNNs and ViTs and activations stay in float
(Section 6.1). Per D5 every convolution and linear layer is quantized INCLUDING the
first and last; batch-norm / layer-norm and all biases stay in float. The input model
is never mutated — a quantized copy is returned.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

# Layer types whose weights are quantized (D5: conv + linear only).
_QUANTIZABLE = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)


def quantize_tensor_per_channel(weight: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-output-channel quantize-dequantize of a weight tensor.

    Each slice along dim 0 (output channel / output feature) gets its own scale
    ``max(|w|) / (2**(bits-1) - 1)``; values are rounded to the signed integer grid,
    clamped, then scaled back to float (simulated quantization).

    Args:
        weight: The weight tensor, shape ``(out_channels, ...)``.
        bits: Bit width (e.g. 8, 6, 4).

    Returns:
        A float tensor the same shape as ``weight``, quantized-then-dequantized.
    """
    qmax = 2 ** (bits - 1) - 1  # symmetric signed range [-qmax, qmax]
    out_channels = weight.shape[0]
    flat = weight.reshape(out_channels, -1)
    # Per-channel absolute max -> scale; guard zero-norm channels against div-by-zero.
    max_abs = flat.abs().amax(dim=1)
    scale = (max_abs / qmax).clamp_min(torch.finfo(weight.dtype).eps)
    scale = scale.reshape([out_channels] + [1] * (weight.dim() - 1))
    q = torch.clamp(torch.round(weight / scale), -qmax, qmax)
    return q * scale


def quantize_weights(model: nn.Module, bits: int) -> nn.Module:
    """Return a copy of ``model`` with conv/linear weights simulated-quantized (D5).

    Args:
        model: A trained model. It is NOT modified.
        bits: Bit width for all quantizable weights (8, 6 or 4).

    Returns:
        A deep-copied model whose conv and linear weights (including first and last
        layers) are quantized-then-dequantized; biases and norm layers are untouched.
    """
    qmodel = copy.deepcopy(model)
    with torch.no_grad():
        for module in qmodel.modules():
            if isinstance(module, _QUANTIZABLE) and module.weight is not None:
                module.weight.copy_(quantize_tensor_per_channel(module.weight.data, bits))
    return qmodel


def nominal_size_mb(model: nn.Module, bits: int) -> float:
    """Nominal size in MB: quantized layers at ``bits``, everything else float32.

    Section 6.1: size = parameters x bits / 8 for quantized (conv/linear weight)
    parameters, plus float32 (32-bit) size for all other parameters (biases, norm
    layers). Reported as a nominal figure; simulated quantization does not shrink the
    in-memory float tensors.

    Args:
        model: The model (quantized or its float twin — param COUNTS are identical).
        bits: The quantization bit width used for conv/linear weights.

    Returns:
        Nominal model size in megabytes.
    """
    quant_bits = 0
    other_bits = 0
    quantized_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, _QUANTIZABLE) and module.weight is not None:
            quantized_ids.add(id(module.weight))
    for param in model.parameters():
        if id(param) in quantized_ids:
            quant_bits += param.numel() * bits
        else:
            other_bits += param.numel() * 32
    return float((quant_bits + other_bits) / 8 / 1e6)
