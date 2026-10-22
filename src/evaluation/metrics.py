"""Metric implementations (PROJECT_PLAN Section 7 / Section 10).

This is the ONLY place metrics are computed (rule 12.2). Phase 2 provides ``auroc``
for validation-based model selection; ECE, subgroup metrics and the full results-schema
rows are added in Phase 3. Keeping them here from the start preserves the single
evaluation path so training selects on the same code the final evaluation uses.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(y_true: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve for binary labels.

    Args:
        y_true: Ground-truth 0/1 labels, shape ``(n,)``.
        p: Predicted positive-class probabilities, shape ``(n,)``.

    Returns:
        The AUROC, or ``nan`` if only one class is present (undefined).
    """
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, np.asarray(p)))
