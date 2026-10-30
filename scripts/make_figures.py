"""Build the paper's tables and figures from results.csv, stats.csv and prediction files.

Reads logged results only (no model runs, no metric recomputation) and writes:
  results/tables/T1_main.{csv,tex}              overall AUROC/ECE mean ± std over seeds
  results/tables/T2_contrasts_auroc.{csv,tex}   AUROC subgroup contrasts, ≥2/3 seeds
  results/tables/T2b_contrasts_all.csv          all metrics (supplementary)
  results/figures/F1_auroc_strength.{pdf,png}   overall AUROC vs compression strength
  results/figures/F2_subgroup_bars.{pdf,png}    per-subgroup AUROC, baseline vs compressed
  results/figures/F3_prediction_collapse.{pdf,png}  predicted-probability histograms

AUROC/ECE values come from results.csv (stats.csv for the tables). Figure 3 plots the raw
predicted probabilities from results/predictions/, which are not a metric.

Usage:
    poetry run python scripts/make_figures.py
"""

from __future__ import annotations

import os

import pandas as pd

from src.analysis.aggregate import (
    MODEL_LABELS, SETTING_LABELS, auroc_seed_summary, build_contrast_table, build_main_table,
    contrast_summary, degradation_summary, load_results, load_stats, most_typical_seed,
    seed_summary, subgroup_drops, to_latex,
)
from src.analysis.plots import (
    fig_auroc_strength, fig_prediction_collapse, fig_subgroup_bars, save, set_style,
)

RESULTS = os.path.join("results", "results.csv")
STATS = os.path.join("results", "stats.csv")
PRED_DIR = os.path.join("results", "predictions")
FIG_DIR = os.path.join("results", "figures")
TAB_DIR = os.path.join("results", "tables")
DATASET = "isic2019"
SEEDS = [0, 1, 2]

F2_MODEL = "mobilenetv3_small"
F2_SETTINGS = ["q4", "p70_oneshot"]
F3_MODEL = "mobilenetv3_small"
F3_SETTINGS = ["base", "p70_oneshot"]   # shown as panels
F3_CHECKED = ["base", "q4", "p70_oneshot"]  # spread printed for all three
F3_PANEL = {"base": "Baseline", "p70_oneshot": "P 70% one-shot"}


def _predictions(model: str, setting: str, seed: int) -> pd.DataFrame:
    """Load one run's test prediction file (Section 7.2)."""
    run_id = f"{DATASET}_{model}_{setting}_s{seed}"
    return pd.read_csv(os.path.join(PRED_DIR, f"{run_id}_test.csv"))


def _tables(summary: pd.DataFrame, stats: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Write T1, T2 and T2b; return them."""
    overall_deg = degradation_summary(stats, "overall")
    contrasts = contrast_summary(stats, min_k=2)
    os.makedirs(TAB_DIR, exist_ok=True)
    t1 = build_main_table(summary, overall_deg)
    t1.to_csv(os.path.join(TAB_DIR, "T1_main.csv"), index=False)
    with open(os.path.join(TAB_DIR, "T1_main.tex"), "w") as fh:
        fh.write(to_latex(t1, "Overall test AUROC and ECE (mean $\\pm$ std over 3 seeds).",
                          "tab:main"))
    # T2 (main text): AUROC contrasts only. T2b (supplementary): every contrast, both
    # metrics. ECE intervals are narrow, so many small ECE gaps pass; they go to T2b.
    t2_all = build_contrast_table(contrasts)
    t2 = t2_all[t2_all["metric"] == "AUROC"].reset_index(drop=True)
    t2.to_csv(os.path.join(TAB_DIR, "T2_contrasts_auroc.csv"), index=False)
    with open(os.path.join(TAB_DIR, "T2_contrasts_auroc.tex"), "w") as fh:
        fh.write(to_latex(t2, "Subgroup AUROC contrasts (difference of degradations) whose "
                              "95\\% CI excludes zero in the same direction in at least 2 of "
                              "3 seeds.", "tab:contrasts"))
    t2_all.to_csv(os.path.join(TAB_DIR, "T2b_contrasts_all.csv"), index=False)
    return t1, t2, t2_all


def main() -> None:
    """Load, aggregate, write tables, draw figures, and print the numbers behind them."""
    results = load_results(RESULTS)
    stats = load_stats(STATS)
    print(f"loaded {len(results)} result rows, {len(stats)} stats rows")

    summary = seed_summary(results)
    t1, t2, t2_all = _tables(summary, stats)

    print("\n=== T1 check: overall test AUROC (mean ± std) ===")
    key = t1.set_index("setting")
    for model in ("ResNet18", "MobileNetV3-S"):
        for s in ("base", "q4", "p70_oneshot"):
            print(f"  {model:14s} {s:12s} {key.loc[SETTING_LABELS[s], f'{model} AUROC']}")
    print("\n=== T2 (AUROC contrasts, sign-consistent in >=2/3 seeds) ===")
    print(t2.to_string(index=False) if len(t2) else "none")
    print(f"\nT2b (all metrics): {len(t2_all)} contrasts "
          f"({(t2_all['metric'] == 'ECE').sum()} ECE, "
          f"{(t2_all['metric'] == 'AUROC').sum()} AUROC)")

    auroc = auroc_seed_summary(results)

    # Figure 2 numbers: per-subgroup baseline / compressed / drop (seed means).
    f2_panels = []
    print("\n=== Figure 2: per-subgroup AUROC, mean ± std over seeds ===")
    for i, setting in enumerate(F2_SETTINGS):
        d = subgroup_drops(auroc, F2_MODEL, setting)
        label = f"({'ab'[i]}) {MODEL_LABELS[F2_MODEL]}, {SETTING_LABELS[setting]}"
        f2_panels.append((label, d))
        print(f"  {label}")
        for r in d.itertuples(index=False):
            print(f"    {r.group_value:6s} baseline {r.base_mean:.3f} ± {r.base_std:.3f}  "
                  f"compressed {r.comp_mean:.3f} ± {r.comp_std:.3f}  drop {r.drop:+.3f}")

    # Figure 3: check the prediction spread of every seed before choosing one.
    overall = results[(results["group_type"] == "overall") & (results["model"] == F3_MODEL)]
    rows = []
    for setting in F3_CHECKED:
        for seed in SEEDS:
            p = _predictions(F3_MODEL, setting, seed)["p"]
            m = overall[(overall["setting"] == setting) & (overall["seed"] == seed)].iloc[0]
            rows.append({"setting": setting, "seed": seed, "pred_mean": p.mean(),
                         "pred_std": p.std(), "auroc": m["auroc"], "ece": m["ece"]})
    spread = pd.DataFrame(rows)
    print("\n=== Figure 3: prediction spread per seed (MobileNetV3-S, test) ===")
    print("  (pred mean/std from prediction files; AUROC/ECE from results.csv)")
    print(spread.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    cols = ["pred_mean", "pred_std", "auroc", "ece"]
    seed = most_typical_seed(spread[spread["setting"].isin(F3_SETTINGS)], cols)
    print(f"  most typical seed over {F3_SETTINGS} ({', '.join(cols)}): seed {seed}")

    base_row = overall[(overall["setting"] == "base") & (overall["seed"] == seed)].iloc[0]
    base_rate = base_row["n_pos"] / base_row["n"]  # logged test prevalence
    f3_panels = []
    print(f"  base rate (n_pos / n, results.csv): {base_rate:.4f}")
    for i, setting in enumerate(F3_SETTINGS):
        s = spread[(spread["setting"] == setting) & (spread["seed"] == seed)].iloc[0]
        label = f"({'ab'[i]}) {F3_PANEL[setting]}"
        f3_panels.append((label, _predictions(F3_MODEL, setting, seed), s["auroc"], s["ece"]))
        print(f"  label {label}: AUROC {s['auroc']:.3f}  ECE {s['ece']:.3f}  (seed {seed})")

    set_style()
    written = []
    written += save(fig_auroc_strength(auroc), FIG_DIR, "F1_auroc_strength")
    written += save(fig_subgroup_bars(f2_panels), FIG_DIR, "F2_subgroup_bars")
    written += save(fig_prediction_collapse(f3_panels, base_rate), FIG_DIR,
                    "F3_prediction_collapse")
    print("\nwrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
