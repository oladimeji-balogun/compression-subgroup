"""Print every k/3 count from stats.csv with the Table 1 rule (``_consistent_k``).

k = number of seeds whose paired-bootstrap 95% CI excludes zero AND whose point estimate
agrees in sign with the majority of significant seeds. Printed for both models, every
setting, both metrics, overall and per subgroup, plus all subgroup contrasts, and the
FINDINGS F10 "ΔAUROC sig (of 3)" column as markdown. Reads logged statistics only.

Usage:
    poetry run python scripts/k_audit.py
"""

from __future__ import annotations

import os

import pandas as pd

from src.analysis.aggregate import (
    MODEL_LABELS, MODELS, SETTINGS, _consistent_k, degradation_summary, load_stats,
)

STATS = os.path.join("results", "stats.csv")


def main() -> None:
    """Print the degradation and contrast k tables and the F10 column."""
    stats = load_stats(STATS)
    deg = pd.concat([degradation_summary(stats, gt) for gt in ("overall", "sex", "age_group")])
    order = {s: i for i, s in enumerate(SETTINGS + ["ft0"])}
    deg = deg.sort_values(["model", "metric", "group_type", "group_value", "setting"],
                          key=lambda c: c.map(order) if c.name == "setting" else c)
    pd.set_option("display.width", 200)
    for model in MODELS:
        for metric in ("auroc", "ece"):
            d = deg[(deg["model"] == model) & (deg["metric"] == metric)]
            t = d.pivot(index="setting", columns="group_value", values="k_sig")
            t = t.reindex([s for s in order if s in t.index])
            print(f"\n=== {MODEL_LABELS[model]} Δ{metric.upper()} consistent k (of 3) ===")
            print(t[["all", "F", "M", "<40", "40-65", ">65"]].to_string())

    c = stats[stats["kind"] == "contrast"]
    keys = ["model", "setting", "metric", "group_value"]
    ck = c.groupby(keys)[["point", "excludes_zero"]].apply(_consistent_k).rename("k_sig")
    cm = c.groupby(keys)["point"].mean().rename("mean")
    ct = pd.concat([cm, ck], axis=1).reset_index()
    print("\n=== Contrasts with consistent k >= 1 ===")
    print(ct[ct["k_sig"] >= 1].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n=== F10 column: MobileNetV3-S overall ΔAUROC sig (of 3) ===")
    o = deg[(deg["model"] == "mobilenetv3_small") & (deg["metric"] == "auroc")
            & (deg["group_type"] == "overall")].set_index("setting")
    print("| setting | ΔAUROC sig (of 3) |")
    for s in SETTINGS:
        k = "—" if s == "base" else f"{int(o.loc[s, 'k_sig'])}/3"
        print(f"| {s} | {k} |")


if __name__ == "__main__":
    main()
