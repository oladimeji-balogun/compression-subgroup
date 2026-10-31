"""Print the ft0 control summary: overall test AUROC/ECE per seed and seed mean.

For each model, shows ``ft0`` next to ``base``, ``p30``, ``p50`` and ``p70`` (logged
values from results.csv, overall group, test split), plus the overall ΔAUROC and ΔECE of
each setting vs the same-seed baseline from stats.csv with the consistent k/3. Reads
logged values only; nothing is recomputed.

Usage:
    poetry run python scripts/ft0_summary.py
"""

from __future__ import annotations

import os

from src.analysis.aggregate import (
    MODEL_LABELS, MODELS, degradation_summary, load_results, load_stats,
)

RESULTS = os.path.join("results", "results.csv")
STATS = os.path.join("results", "stats.csv")
SHOWN = ["base", "ft0", "p30", "p50", "p70"]
SEEDS = [0, 1, 2]


def main() -> None:
    """Print one block per model and metric."""
    r = load_results(RESULTS)
    o = r[(r["group_type"] == "overall") & (r["setting"].isin(SHOWN))]
    deg = degradation_summary(load_stats(STATS), "overall").set_index(
        ["model", "metric", "setting"])
    print("ft0 control summary — ISIC 2019 test, overall; values logged in results.csv")
    print("(mean = seed mean; Δ = paired-bootstrap point vs same-seed baseline, "
          "stats.csv; k = consistent significant seeds)")
    for model in MODELS:
        m = o[o["model"] == model]
        for metric in ("auroc", "ece"):
            print(f"\n{MODEL_LABELS[model]} — {metric.upper()}")
            print(f"  {'setting':8s} " + " ".join(f"{'s' + str(s):>8s}" for s in SEEDS)
                  + f" {'mean':>8s} {'Δ mean':>8s} {'k':>4s}")
            for setting in SHOWN:
                v = m[m["setting"] == setting].set_index("seed")[metric]
                vals = " ".join(f"{v.get(s, float('nan')):8.4f}" for s in SEEDS)
                key = (model, metric, setting)
                if setting != "base" and key in deg.index:
                    d = f"{deg.loc[key, 'point_mean']:+8.4f} {int(deg.loc[key, 'k_sig'])}/3"
                else:
                    d = f"{'—':>8s} {'—':>4s}"
                print(f"  {setting:8s} {vals} {v.mean():8.4f} {d}")


if __name__ == "__main__":
    main()
