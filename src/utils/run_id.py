"""Setting codes and baseline families (PROJECT_PLAN Section 9, D19).

The main study compresses the best-validation-AUROC baseline (setting ``base``). The
camera-ready sensitivity analysis (D19) adds a second baseline family, the final-epoch
checkpoint (setting ``last``), whose compressed runs carry the family as a prefix:
``last_q4``, ``last_p70_oneshot``, ``last_ft0``. :func:`split_setting` is the one place
that maps a setting code to its baseline and its compression core, so every script pairs a
run with the right same-seed baseline.
"""

from __future__ import annotations

# Baseline families other than ``base`` (D19). A setting starting with "<prefix>_" is a
# compression of that family's baseline; the bare prefix is the baseline itself.
BASELINE_FAMILIES: tuple[str, ...] = ("last",)


def split_setting(setting: str) -> tuple[str, str]:
    """Split a setting code into ``(baseline_setting, core_setting)``.

    Examples: ``"q4"`` -> ``("base", "q4")``; ``"base"`` -> ``("base", "base")``;
    ``"last"`` -> ``("last", "base")``; ``"last_p70_oneshot"`` -> ``("last", "p70_oneshot")``.

    Args:
        setting: A setting code (Section 9), optionally prefixed by a baseline family.

    Returns:
        The setting of the same-seed baseline to compare against, and the compression
        setting with the family prefix removed (``"base"`` for a baseline itself).
    """
    head, _, rest = setting.partition("_")
    if head in BASELINE_FAMILIES:
        return head, (rest or "base")
    return "base", setting
