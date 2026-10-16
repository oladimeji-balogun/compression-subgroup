"""Minimal logging helpers reused by metadata loading and the prepare-data script."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pandas as pd

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a single stream handler configured once.

    Args:
        name: Logger name, typically ``__name__`` of the caller.

    Returns:
        A configured :class:`logging.Logger`.
    """
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        _CONFIGURED = True
    return logging.getLogger(name)


def log_missing_counts(
    logger: logging.Logger, df: pd.DataFrame, columns: Iterable[str]
) -> dict[str, int]:
    """Log and return per-column missing-value counts (PROJECT_PLAN Section 4.2 / D6).

    Args:
        logger: Logger to write the counts to.
        df: The metadata table.
        columns: Column names whose missing counts should be reported.

    Returns:
        Mapping of column name to its missing-value count.
    """
    counts: dict[str, int] = {}
    total = len(df)
    for col in columns:
        n_missing = int(df[col].isna().sum()) if col in df.columns else -1
        counts[col] = n_missing
        if n_missing < 0:
            logger.warning("column %r not present in dataframe", col)
        else:
            pct = (100.0 * n_missing / total) if total else 0.0
            logger.info("missing %-12s %7d / %d (%.2f%%)", col, n_missing, total, pct)
    return counts
