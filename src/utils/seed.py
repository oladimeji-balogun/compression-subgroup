"""Global seeding for reproducibility (PROJECT_PLAN Section 10 / rule 12.5)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU + MPS/CUDA) for reproducible runs.

    Also sets ``PYTHONHASHSEED`` and requests deterministic algorithms where the
    current backend supports it. cuDNN flags are guarded with ``hasattr`` because
    MPS/CPU-only builds do not expose them.

    Args:
        seed: The integer seed to apply across all random number generators.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    # Prefer deterministic kernels; warn_only avoids hard failures on ops that
    # lack a deterministic implementation (notably on MPS).
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
