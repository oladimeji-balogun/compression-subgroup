"""Append-only results logging (PROJECT_PLAN Section 9 / rule 12.4).

``results.csv`` is long-format and append-only: one row per run per group. Rows are
never overwritten or deleted. ``append_results`` adds rows, writing the header only
when creating the file, and validates the schema so malformed rows cannot enter.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

# The exact long-format schema of results.csv (PROJECT_PLAN Section 9), in order.
RESULTS_COLUMNS: list[str] = [
    "run_id",
    "dataset",
    "model",
    "setting",
    "seed",
    "git_commit",
    "timestamp",
    "split",
    "group_type",
    "group_value",
    "n",
    "n_pos",
    "n_neg",
    "auroc",
    "ece",
    "brier",
    "model_size_mb",
    "sparsity",
]


def append_results(rows: pd.DataFrame | list[dict[str, Any]], path: str) -> int:
    """Append result rows to ``results.csv`` without ever overwriting (rule 12.4).

    The file is created (with header) on first write; subsequent calls append with no
    header. Every row must carry exactly the Section 9 columns. This function never
    truncates, rewrites or deletes existing rows — it opens the file in append mode.

    Args:
        rows: The rows to append, as a DataFrame or a list of dicts. Must contain
            exactly the columns in :data:`RESULTS_COLUMNS`.
        path: Destination ``results.csv`` path; parent dirs are created if needed.

    Returns:
        The number of rows appended.

    Raises:
        ValueError: If the rows do not match the Section 9 schema exactly.
    """
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
    missing = [c for c in RESULTS_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in RESULTS_COLUMNS]
    if missing or extra:
        raise ValueError(
            f"results rows must match the Section 9 schema exactly; "
            f"missing={missing}, unexpected={extra}"
        )
    df = df[RESULTS_COLUMNS]  # enforce column order

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.exists(path)
    # Append mode: existing rows are never touched (rule 12.4).
    df.to_csv(path, mode="a", header=write_header, index=False)
    return len(df)
