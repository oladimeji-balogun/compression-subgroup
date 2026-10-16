"""Device selection (PROJECT_PLAN Section 10 / rule 12.9)."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return the best available torch device: MPS, else CUDA, else CPU.

    On the project's M1 Max this returns ``mps``. ``PYTORCH_ENABLE_MPS_FALLBACK=1``
    is expected to be set at runtime for ops without an MPS implementation.

    Returns:
        The selected :class:`torch.device`.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
