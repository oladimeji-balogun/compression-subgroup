"""Build the paper's tables and figures from results.csv, stats.csv and prediction files.

Reads logged results only (no model runs, no metric recomputation) and writes:
  results/tables/T1_main.{csv,tex}              overall AUROC/ECE mean ± std over seeds
                                                (+ ft0 control row; figures exclude it)
  results/tables/T2_contrasts_auroc.{csv,tex}   AUROC subgroup contrasts, ≥2/3 seeds
  results/tables/T2b_contrasts_all.csv          all metrics (supplementary)
  results/tables/F12_normalised_loss{,_damaging}.csv  fraction of above-chance subgroup
                                                AUROC lost (FINDINGS F12)
  results/figures/F1_auroc_strength.{pdf,png}   overall AUROC vs compression strength
  results/figures/F2_subgroup_bars.{pdf,png}    per-subgroup AUROC, baseline vs compressed
  results/figures/F3_prediction_collapse.{pdf,png}  predicted-probability histograms
  results/figures/F4_calibration_by_seed.{pdf,png}  per-seed overall ΔECE and ΔAUROC
  results/figures/F5_size_vs_auroc.{pdf,png}        AUROC vs nominal size (quantization)
  results/figures/S1_subgroup_heatmap.{pdf,png}     mean subgroup ΔAUROC per setting
  results/figures/S2_subgroup_bars_resnet18.{pdf,png}  F2 design for ResNet18
  results/figures/S3_reliability.{pdf,png}          reliability diagrams
  results/figures/S4_size_vs_degradation.{pdf,png}  subgroup n_pos vs ΔAUROC (Spearman)
  results/figures/S5_prediction_collapse_q4.{pdf,png}  F3 design for MobileNetV3-S Q4
  results/figures/S6_baseline_seed_variability.{pdf,png}  baseline AUROC/ECE per seed
  results/figures/S7_dece_vs_baseline_ece.{pdf,png}  per-seed ΔECE vs baseline ECE
  results/figures/S8_subgroup_heatmap_ece.{pdf,png}  mean subgroup ΔECE per setting

AUROC/ECE values come from results.csv (stats.csv for degradations and the tables).
Every "± std" is the sample std over seeds (ddof=1, ``aggregate.sample_std``).
Figures 3/S5 plot raw predicted probabilities from results/predictions/, which are not a
metric; S3's reliability curves use src.evaluation.metrics.reliability_curve only.

Usage:
    poetry run python scripts/make_figures.py
"""

from __future__ import annotations

import os

import pandas as pd
from scipy.stats import spearmanr

from src.analysis.aggregate import (
    COMPRESSED, MIN_ABOVE_CHANCE, MODEL_LABELS, MODELS, SETTING_LABELS, auroc_seed_summary,
    build_contrast_table, build_main_table, compression_only, contrast_summary,
    damaging_settings, degradation_summary,
    delta_vs_baseline, heatmap_matrix, load_results, load_stats, most_typical_seed,
    normalised_loss, normalised_loss_summary, sample_std,
    seed_deltas, seed_summary, size_vs_degradation, subgroup_drops, to_latex,
    tradeoff_summary,
)
from src.analysis.plots import (
    fig_auroc_strength, fig_calibration_by_seed, fig_prediction_collapse,
    fig_size_vs_auroc, fig_subgroup_bars, save, set_style,
)
from src.analysis.plots_supp import (
    fig_baseline_seeds, fig_delta_vs_baseline, fig_reliability, fig_size_vs_degradation,
    fig_subgroup_heatmap,
)
from src.evaluation.metrics import reliability_curve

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
S2_MODEL = "resnet18"
S5_SETTING = "q4"
# S3 panels: (model, compressed setting, seed). ResNet18 Q4 seeds 0 and 1 have opposite
# ΔECE signs; MobileNetV3-S P70 one-shot seed 0 is the collapse shown in Figure 3.
S3_RUNS = [("resnet18", "q4", 0), ("resnet18", "q4", 1), ("mobilenetv3_small", "p70_oneshot", 0)]


def _predictions(model: str, setting: str, seed: int) -> pd.DataFrame:
    """Load one run's test prediction file (Section 7.2)."""
    run_id = f"{DATASET}_{model}_{setting}_s{seed}"
    return pd.read_csv(os.path.join(PRED_DIR, f"{run_id}_test.csv"))


def _tables(summary: pd.DataFrame, stats: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Write T1, T2 and T2b; return them."""
    overall_deg = degradation_summary(stats, "overall")
    # T2 covers compression settings only; control rows (ft0) appear in T1 alone.
    contrasts = contrast_summary(compression_only(stats), min_k=2)
    os.makedirs(TAB_DIR, exist_ok=True)
    t1 = build_main_table(summary, overall_deg)
    t1.to_csv(os.path.join(TAB_DIR, "T1_main.csv"), index=False)
    with open(os.path.join(TAB_DIR, "T1_main.tex"), "w") as fh:
        fh.write(to_latex(t1, "Overall test AUROC and ECE (mean $\\pm$ sample std, "
                              "ddof=1, over 3 seeds). Last row: no-pruning fine-tune "
                              "control (ft0).", "tab:main"))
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


def _normalised_loss_tables(results: pd.DataFrame, stats: pd.DataFrame) -> None:
    """Write the FINDINGS F12 normalised-subgroup-loss tables and print them.

    Key table: MobileNetV3-S at :data:`F2_SETTINGS`; supplementary: every damaging
    setting (overall ΔAUROC < 0 in 3/3 seeds) of both models. Logged AUROC only.
    """
    pd_fmt = {"float_format": lambda v: f"{v:.3f}"}
    for name, pairs in (("F12_normalised_loss", [(F2_MODEL, s) for s in F2_SETTINGS]),
                        ("F12_normalised_loss_damaging", damaging_settings(stats))):
        t = normalised_loss_summary(normalised_loss(results, pairs))
        t.to_csv(os.path.join(TAB_DIR, f"{name}.csv"), index=False, float_format="%.6f")
        print(f"\n=== {name}: (base − comp) / (base − 0.5), per seed and seed mean ===")
        print(f"  guard: frac_lost undefined if base − 0.5 < {MIN_ABOVE_CHANCE}; "
              f"guarded cells: {int(t['n_guarded'].sum())}; smallest base − 0.5: "
              f"{t['min_above_chance'].min():.3f}")
        print(t.to_string(index=False, **pd_fmt))


def main() -> None:
    """Load, aggregate, write tables, draw figures, and print the numbers behind them."""
    results = load_results(RESULTS)
    stats = load_stats(STATS)
    print(f"loaded {len(results)} result rows, {len(stats)} stats rows")

    summary = seed_summary(results)
    t1, t2, t2_all = _tables(summary, stats)
    # Figures show the baseline and compression settings only; the ft0 control is a
    # Table 1 row and is kept out of every figure family.
    results, stats = compression_only(results), compression_only(stats)
    _normalised_loss_tables(results, stats)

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
                         "pred_std": sample_std(p), "auroc": m["auroc"], "ece": m["ece"]})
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
    written += _new_figures(results, stats, auroc, spread)
    print("\nwrote:\n  " + "\n  ".join(written))


def _logged(results: pd.DataFrame, model: str, setting: str, seed: int) -> pd.Series:
    """The overall results.csv row for one run."""
    o = results[(results["group_type"] == "overall") & (results["model"] == model)
                & (results["setting"] == setting) & (results["seed"] == seed)]
    return o.iloc[0]


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    """Spearman rho, two-sided p and n (scipy)."""
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue), int(len(x))


def _new_figures(results: pd.DataFrame, stats: pd.DataFrame, auroc: pd.DataFrame,
                 spread: pd.DataFrame) -> list[str]:
    """Figures F4, F5 and S1–S8; prints the numbers behind each."""
    written: list[str] = []
    fmt = {"float_format": lambda v: f"{v:+.3f}"}

    # ---- F4: per-seed overall ΔECE and ΔAUROC ----
    d_ece, d_auc = seed_deltas(stats, "ece"), seed_deltas(stats, "auroc")
    k = degradation_summary(stats, "overall").set_index(["model", "metric", "setting"])
    for name, d in (("ECE", d_ece), ("AUROC", d_auc)):
        t = d.pivot_table(index=["model", "setting"], columns="seed", values="point")
        t = t.reindex([(m, s) for m in MODELS for s in COMPRESSED])
        t["mean"] = t[[0, 1, 2]].mean(axis=1)
        t["seeds>0"] = d.assign(pos=d["point"] > 0).pivot_table(
            index=["model", "setting"], values="pos", aggfunc="sum").reindex(t.index)["pos"]
        t["k_consistent"] = [int(k.loc[(m, name.lower(), s), "k_sig"]) for m, s in t.index]
        print(f"\n=== F4: per-seed overall Δ{name} (compressed − same-seed baseline) ===")
        print("  (seeds>0 = seeds with a positive change; k = same-sign significant seeds)")
        print(t.to_string(**fmt))
    worse_all = [(m, s) for (m, s), g in d_ece.groupby(["model", "setting"])
                 if (g["point"] > 0).all()]
    print(f"  settings with ΔECE > 0 in all 3 seeds: {worse_all}")
    print(f"  max |ΔECE| over all seeds: {d_ece['point'].abs().max():.3f}")
    written += save(fig_calibration_by_seed(d_ece, d_auc), FIG_DIR, "F4_calibration_by_seed")

    # ---- F5: quantization, nominal size vs AUROC (pruned rows printed for reference) ----
    trade = tradeoff_summary(results)
    print("\n=== F5: overall AUROC (mean [min, max]) vs nominal size and sparsity ===")
    print("  (figure plots base and q8/q6/q4 only)")
    for r in trade.itertuples(index=False):
        print(f"  {r.model:18s} {r.setting:12s} size {r.size_mb:6.2f} MB  sparsity "
              f"{r.sparsity:.2f}  AUROC {r.auroc_mean:.3f} [{r.auroc_min:.3f}, "
              f"{r.auroc_max:.3f}]")
    written += save(fig_size_vs_auroc(trade), FIG_DIR, "F5_size_vs_auroc")

    # ---- S1 / S8: subgroup degradation heatmaps ----
    for metric, name in (("auroc", "S1_subgroup_heatmap"), ("ece", "S8_subgroup_heatmap_ece")):
        panels = []
        print(f"\n=== {name}: mean subgroup Δ{metric.upper()} over seeds (k = consistent "
              f"seeds) ===")
        for i, model in enumerate(MODELS):
            mean, kk = heatmap_matrix(stats, model, metric)
            panels.append((f"({'ab'[i]}) {MODEL_LABELS[model]}", mean, kk))
            print(f"  {MODEL_LABELS[model]} mean:\n{mean.to_string(**fmt)}")
            print(f"  {MODEL_LABELS[model]} cells with k = 3: {int((kk == 3).sum().sum())} "
                  f"of {kk.size}")
        written += save(fig_subgroup_heatmap(panels, metric), FIG_DIR, name)

    # ---- F12 numbers and S2: ResNet18 version of Figure 2 ----
    print("\n=== F12 check (MobileNetV3-S, seed means): baseline -> compressed AUROC ===")
    for setting in F2_SETTINGS:
        d = subgroup_drops(auroc, F2_MODEL, setting)
        comp = d["comp_mean"]
        worst = d.loc[d["drop"].idxmin(), "group_value"]
        least = d.loc[d["drop"].idxmax(), "group_value"]
        print(f"  {setting}: largest drop {d['drop'].min():+.3f} ({worst}), smallest "
              f"{d['drop'].max():+.3f} ({least}); compressed AUROC range "
              f"{comp.min():.3f}–{comp.max():.3f}; baseline range "
              f"{d['base_mean'].min():.3f}–{d['base_mean'].max():.3f}")
        age = d[d["group_type"] == "age_group"].set_index("group_value")
        print("    age: " + "; ".join(f"{g} {age.loc[g, 'base_mean']:.3f} -> "
                                      f"{age.loc[g, 'comp_mean']:.3f}"
                                      for g in ("<40", "40-65", ">65")))
    s2_panels = []
    print("\n=== S2: ResNet18 per-subgroup AUROC, mean ± std over seeds ===")
    for i, setting in enumerate(F2_SETTINGS):
        d = subgroup_drops(auroc, S2_MODEL, setting)
        label = f"({'ab'[i]}) {MODEL_LABELS[S2_MODEL]}, {SETTING_LABELS[setting]}"
        s2_panels.append((label, d))
        print(f"  {label}")
        for r in d.itertuples(index=False):
            print(f"    {r.group_value:6s} baseline {r.base_mean:.3f} ± {r.base_std:.3f}  "
                  f"compressed {r.comp_mean:.3f} ± {r.comp_std:.3f}  drop {r.drop:+.3f}")
    written += save(fig_subgroup_bars(s2_panels, model=S2_MODEL), FIG_DIR,
                    "S2_subgroup_bars_resnet18")

    # ---- S3: reliability diagrams ----
    s3_panels = []
    print("\n=== S3: reliability panels (AUROC/ECE logged in results.csv) ===")
    for i, (model, setting, seed) in enumerate(S3_RUNS):
        bp, cp = _predictions(model, "base", seed), _predictions(model, setting, seed)
        bm, cm = _logged(results, model, "base", seed), _logged(results, model, setting, seed)
        label = f"({'abc'[i]}) {MODEL_LABELS[model]}, seed {seed}\n{SETTING_LABELS[setting]}"
        s3_panels.append((label,
                          reliability_curve(bp["y_true"], bp["p"]),
                          reliability_curve(cp["y_true"], cp["p"]),
                          {"auroc": bm["auroc"], "ece": bm["ece"]},
                          {"auroc": cm["auroc"], "ece": cm["ece"]}, model))
        print(f"  {label.replace(chr(10), ', ')}: base AUROC {bm['auroc']:.3f} ECE {bm['ece']:.3f} | "
              f"{setting} AUROC {cm['auroc']:.3f} ECE {cm['ece']:.3f} "
              f"(ΔECE {cm['ece'] - bm['ece']:+.3f})")
    written += save(fig_reliability(s3_panels), FIG_DIR, "S3_reliability")

    # ---- S4: subgroup size vs degradation ----
    joined = size_vs_degradation(results, stats)
    rho = {m: _spearman(g["n_pos"], g["point"]) for m, g in joined.groupby("model")}
    pooled = _spearman(joined["n_pos"], joined["point"])
    print("\n=== S4: Spearman(subgroup test n_pos, subgroup ΔAUROC), all compressed "
          "settings × seeds ===")
    print("  (H1 predicts rho > 0: smaller groups lose more)")
    for m, (r, p, n) in rho.items():
        print(f"  {MODEL_LABELS[m]:14s} rho {r:+.3f}  p {p:.3f}  n {n}")
    print(f"  pooled         rho {pooled[0]:+.3f}  p {pooled[1]:.3f}  n {pooled[2]}")
    print("  median ΔAUROC per subgroup:")
    print(joined.groupby(["model", "group_value", "n_pos"])["point"].median()
          .to_string(float_format=lambda v: f"{v:+.3f}"))
    written += save(fig_size_vs_degradation(joined, rho), FIG_DIR, "S4_size_vs_degradation")

    # ---- S5: Figure 3 design for MobileNetV3-S Q4 ----
    q4 = spread[spread["setting"] == S5_SETTING]
    print(f"\n=== S5: MobileNetV3-S {S5_SETTING} prediction spread per seed ===")
    print(q4.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    s5_seed = most_typical_seed(q4, ["pred_mean", "pred_std", "auroc", "ece"])
    print(f"  most typical {S5_SETTING} seed (pred_mean, pred_std, auroc, ece): seed {s5_seed}")
    b5 = _logged(results, F3_MODEL, "base", s5_seed)
    s5_rate = b5["n_pos"] / b5["n"]
    s5_panels = []
    for i, setting in enumerate(["base", S5_SETTING]):
        m = _logged(results, F3_MODEL, setting, s5_seed)
        label = f"({'ab'[i]}) {'Baseline' if setting == 'base' else SETTING_LABELS[setting]}"
        s5_panels.append((label, _predictions(F3_MODEL, setting, s5_seed), m["auroc"],
                          m["ece"]))
        print(f"  label {label}: AUROC {m['auroc']:.3f}  ECE {m['ece']:.3f}  (seed {s5_seed})")
    written += save(fig_prediction_collapse(s5_panels, s5_rate), FIG_DIR,
                    "S5_prediction_collapse_q4")

    # ---- S6: baseline seed variability ----
    base = results[(results["group_type"] == "overall") & (results["setting"] == "base")]
    base = base[["model", "seed", "auroc", "ece"]].sort_values(["model", "seed"])
    print("\n=== S6: baseline overall AUROC / ECE per seed (results.csv) ===")
    print(base.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(base.groupby("model")[["auroc", "ece"]].agg(["mean", sample_std])
          .to_string(float_format=lambda v: f"{v:.3f}"))
    written += save(fig_baseline_seeds(base), FIG_DIR, "S6_baseline_seed_variability")

    # ---- S7: ΔECE vs the seed's baseline ECE ----
    dvb = delta_vs_baseline(results, stats, "ece")
    rho7 = {m: _spearman(g["base_value"], g["point"]) for m, g in dvb.groupby("model")}
    pooled7 = _spearman(dvb["base_value"], dvb["point"])
    print("\n=== S7: Spearman(baseline ECE of seed, overall ΔECE), 9 settings × 3 seeds ===")
    for m, (r, p, n) in rho7.items():
        print(f"  {MODEL_LABELS[m]:14s} rho {r:+.3f}  p {p:.3f}  n {n}")
    print(f"  pooled         rho {pooled7[0]:+.3f}  p {pooled7[1]:.3f}  n {pooled7[2]}")
    print("  settings with ΔECE > 0, per seed (of 9):")
    print(dvb.assign(worse=dvb["point"] > 0).groupby(["model", "seed", "base_value"])["worse"]
          .sum().to_string())
    written += save(fig_delta_vs_baseline(dvb, rho7), FIG_DIR, "S7_dece_vs_baseline_ece")
    return written


if __name__ == "__main__":
    main()
