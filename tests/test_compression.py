"""Tests for compression (PROJECT_PLAN Section 6 / D5).

Known-input behaviour for quantization and pruning; no real data or training.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from src.compression.quantization import (
    nominal_size_mb,
    quantize_tensor_per_channel,
    quantize_weights,
)


def test_quantize_tensor_values_on_grid() -> None:
    """Quantized values must land on the per-channel integer * scale grid."""
    w = torch.tensor([[1.0, -1.0, 0.5], [0.2, -0.2, 0.1]])
    bits = 4
    q = quantize_tensor_per_channel(w, bits)
    qmax = 2 ** (bits - 1) - 1  # = 7
    # Row 0: scale = 1.0/7; row 1: scale = 0.2/7. Each value / scale is a near-integer.
    for row in range(2):
        scale = w[row].abs().max() / qmax
        ratios = q[row] / scale
        assert torch.allclose(ratios, ratios.round(), atol=1e-4)
        assert int(ratios.abs().max().round()) <= qmax


def test_quantize_preserves_shape_and_max() -> None:
    """The per-channel max element is preserved (it maps to the grid endpoint)."""
    w = torch.randn(8, 16)
    q = quantize_tensor_per_channel(w, 8)
    assert q.shape == w.shape
    # The largest-magnitude entry per row is quantized to ~itself at the grid endpoint.
    assert torch.allclose(q.abs().amax(1), w.abs().amax(1), rtol=0.02)


def test_quantize_weights_does_not_mutate_original() -> None:
    """quantize_weights returns a new model; the original weights are unchanged."""
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Linear(4, 1))
    before = copy.deepcopy(model.state_dict())
    q = quantize_weights(model, 4)
    # Original untouched.
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
    # Quantized conv weight actually changed; BatchNorm params identical.
    assert not torch.equal(q[0].weight, model[0].weight)
    assert torch.equal(q[1].weight, model[1].weight)  # BN weight (gamma) untouched


def test_lower_bits_quantize_more_coarsely() -> None:
    """4-bit quantization deviates from the float weights at least as much as 8-bit."""
    w = torch.randn(16, 32)
    err8 = (quantize_tensor_per_channel(w, 8) - w).abs().mean()
    err4 = (quantize_tensor_per_channel(w, 4) - w).abs().mean()
    assert err4 >= err8


def test_nominal_size_shrinks_with_bits() -> None:
    """Nominal size at 4 bits is smaller than at 8 bits, which is < float32."""
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Linear(8, 1))
    s4 = nominal_size_mb(model, 4)
    s8 = nominal_size_mb(model, 8)
    n_params = sum(p.numel() for p in model.parameters())
    float32_mb = n_params * 4 / 1e6
    assert s4 < s8 < float32_mb


# --- pruning -------------------------------------------------------------------

from src.compression.pruning import (  # noqa: E402
    finalize_pruning,
    measure_sparsity,
    prune_global,
)


class _TinyNet(nn.Module):
    """A small net with a named final classifier to test D5 exclusion."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Conv2d(8, 16, 3))
        self.fc = nn.Linear(16, 1)  # final classifier -> must be excluded from pruning

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        return self.fc(self.features(x).mean((2, 3)))


def test_prune_achieves_target_sparsity() -> None:
    """Global pruning zeros ~the requested fraction of prunable weights."""
    model = _TinyNet()
    prune_global(model, 0.5)
    assert abs(measure_sparsity(model) - 0.5) < 0.01


def test_prune_excludes_final_classifier() -> None:
    """The final classifier (fc) weight is never pruned (D5)."""
    model = _TinyNet()
    prune_global(model, 0.7)
    finalize_pruning(model)
    # fc has no zeros introduced by pruning (dense random init ~never exactly 0).
    assert int((model.fc.weight == 0).sum()) == 0
    # Conv layers did get pruned.
    assert measure_sparsity(model) > 0.6


def test_finalize_makes_pruning_permanent() -> None:
    """After finalize, masks are gone but the zeros persist in weight."""
    model = _TinyNet()
    prune_global(model, 0.5)
    finalize_pruning(model)
    for m in model.modules():
        assert not hasattr(m, "weight_mask")
    assert abs(measure_sparsity(model) - 0.5) < 0.01


# --- ft0 control (no pruning, same fine-tune) -------------------------------------

def test_ft0_parses_as_unpruned_finetune() -> None:
    """ft0 is its own setting kind with sparsity 0; pruning codes are unchanged."""
    from scripts.compress import _parse_setting
    assert _parse_setting("ft0") == ("finetune", 0.0, False)
    assert _parse_setting("p70") == ("prune", 0.7, False)
    assert _parse_setting("p70_oneshot") == ("prune", 0.7, True)


def test_ft0_logged_as_float32_size_and_zero_sparsity() -> None:
    """results.csv size/sparsity for ft0 = float32 nominal size and sparsity 0."""
    from scripts.evaluate import _size_and_sparsity
    model = _TinyNet()
    n_params = sum(p.numel() for p in model.parameters())
    size, sparsity = _size_and_sparsity(model, "ft0", {"sparsity": 0.0})
    assert size == n_params * 4 / 1e6
    assert sparsity == 0.0
