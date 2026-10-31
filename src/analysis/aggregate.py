"""Seed aggregation and table building from results.csv / stats.csv.

Metric values are read from the logged results (single evaluation path, rule 12.2);
nothing here recomputes AUROC or ECE from predictions. Only aggregation happens here:
means/stds over seeds and counts of seeds whose bootstrap CI excludes zero.
"""

from __future__ import annotations

import pandas as pd

MODELS: list[str] = ["resnet18", "mobilenetv3_small"]
MODEL_LABELS: dict[str, str] = {"resnet18": "ResNet18", "mobilenetv3_small": "MobileNetV3-S"}

SETTINGS: list[str] = [
    "base", "q8", "q6", "q4", "p30", "p50", "p70",
    "p30_oneshot", "p50_oneshot", "p70_oneshot",
]
SETTING_LABELS: dict[str, str] = {
    "base": "Baseline", "q8": "Q 8-bit", "q6": "Q 6-bit", "q4": "Q 4-bit",
    "p30": "P 30% +FT", "p50": "P 50% +FT", "p70": "P 70% +FT",
    "p30_oneshot": "P 30% one-shot", "p50_oneshot": "P 50% one-shot",
    "p70_oneshot": "P 70% one-shot",
    "ft0": "FT only, 0% (control)",
}
# Control settings: shown as extra rows in Table 1 only, kept out of every figure family
# and of the compression contrasts (see :func:`compression_only`).
CONTROLS: list[str] = ["ft0"]
# Compression families for the strength figure: (family label, settings weakest→strongest).
FAMILIES: list[tuple[str, list[str]]] = [
    ("Quantization", ["q8", "q6", "q4"]),
    ("Pruning + fine-tune", ["p30", "p50", "p70"]),
    ("Pruning one-shot", ["p30_oneshot", "p50_oneshot", "p70_oneshot"]),
]
SUBGROUPS: list[tuple[str, str]] = [
    ("sex", "F"), ("sex", "M"),
    ("age_group", "<40"), ("age_group", "40-65"), ("age_group", ">65"),
]

_RESULT_KEY = ["model", "setting", "seed", "split", "group_type", "group_value"]
_STATS_KEY = ["model", "setting", "seed", "split", "kind", "metric", "group_type", "group_value"]


def load_results(path: str, split: str = "test") -> pd.DataFrame:
    """Load results.csv for one split, keeping the last row per run and group.

    results.csv is append-only, so a re-evaluated run would appear twice; the most
    recent row (by timestamp) is the one kept.
    """
    df = pd.read_csv(path)
    df = df[(df["split"] == split) & (df["model"].isin(MODELS))]
    df = df.sort_values("timestamp").drop_duplicates(_RESULT_KEY, keep="last")
    return df.reset_index(drop=True)


def load_stats(path: str, split: str = "test") -> pd.DataFrame:
    """Load stats.csv for one split, keeping the last row per comparison."""
    df = pd.read_csv(path)
    df = df[(df["split"] == split) & (df["model"].isin(MODELS))]
    df = df.drop_duplicates(_STATS_KEY, keep="last")
    return df.reset_index(drop=True)


def compression_only(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the baseline and the compression settings (drops :data:`CONTROLS`)."""
    return df[df["setting"].isin(SETTINGS)].reset_index(drop=True)


def seed_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Overall AUROC/ECE/Brier mean and std over seeds, per model and setting."""
    o = results[results["group_type"] == "overall"]
    g = o.groupby(["model", "setting"]).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        ece_mean=("ece", "mean"), ece_std=("ece", "std"),
        brier_mean=("brier", "mean"),
        size_mb=("model_size_mb", "first"), sparsity=("sparsity", "mean"),
        n_seeds=("seed", "nunique"),
    )
    return g.reset_index()


def _consistent_k(group: pd.DataFrame) -> int:
    """Seeds whose CI excludes zero AND that agree in sign with the majority direction.

    Two seeds that are each significant but point in opposite directions are not a
    replication, so only the larger same-sign count of significant seeds is returned.
    """
    sig = group[group["excludes_zero"].astype(bool)]
    return int(max((sig["point"] > 0).sum(), (sig["point"] < 0).sum()))


def degradation_summary(stats: pd.DataFrame, group_type: str = "overall") -> pd.DataFrame:
    """Per model/setting/metric/group: mean and std of the per-seed degradation, and k/3.

    ``k_sig`` counts seeds whose paired-bootstrap 95% CI excludes zero in a consistent
    direction (see :func:`_consistent_k`).
    """
    d = stats[(stats["kind"] == "degradation") & (stats["group_type"] == group_type)]
    keys = ["model", "setting", "metric", "group_type", "group_value"]
    g = d.groupby(keys).agg(point_mean=("point", "mean"), point_std=("point", "std"),
                            n_seeds=("seed", "nunique"))
    g["k_sig"] = d.groupby(keys)[["point", "excludes_zero"]].apply(_consistent_k)
    return g.reset_index()


def contrast_summary(stats: pd.DataFrame, min_k: int = 2) -> pd.DataFrame:
    """Subgroup contrasts significant in a consistent direction in ≥ ``min_k`` seeds."""
    c = stats[stats["kind"] == "contrast"]
    keys = ["model", "setting", "metric", "group_value"]
    g = c.groupby(keys).agg(point_mean=("point", "mean"), n_seeds=("seed", "nunique"))
    g["k_sig"] = c.groupby(keys)[["point", "excludes_zero"]].apply(_consistent_k)
    g = g.reset_index()
    return g[g["k_sig"] >= min_k].reset_index(drop=True)


def auroc_seed_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Logged AUROC mean, std, min and max over seeds per model, setting and group.

    Used by Figures 1 (``group_type == 'overall'``) and 2 (sex / age_group rows).
    """
    keys = ["model", "setting", "group_type", "group_value"]
    g = results.groupby(keys).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
        n_seeds=("seed", "nunique"),
    )
    return g.reset_index()


def subgroup_drops(auroc_summary: pd.DataFrame, model: str, setting: str,
                   baseline: str = "base") -> pd.DataFrame:
    """Per-subgroup baseline vs compressed AUROC (seed mean ± std) and the drop.

    ``drop`` = compressed mean − baseline mean, which equals the mean of the per-seed
    drops because both settings share the same seeds. Rows follow :data:`SUBGROUPS`.
    """
    a = auroc_summary[auroc_summary["model"] == model].set_index(
        ["setting", "group_type", "group_value"])
    rows = []
    for gtype, gval in SUBGROUPS:
        b, c = a.loc[(baseline, gtype, gval)], a.loc[(setting, gtype, gval)]
        rows.append({"group_type": gtype, "group_value": gval,
                     "base_mean": b["auroc_mean"], "base_std": b["auroc_std"],
                     "comp_mean": c["auroc_mean"], "comp_std": c["auroc_std"],
                     "drop": c["auroc_mean"] - b["auroc_mean"]})
    return pd.DataFrame(rows)


def most_typical_seed(spread: pd.DataFrame, cols: list[str]) -> int:
    """Seed closest to the across-seed mean of ``cols``, summed over settings.

    ``spread`` has one row per (setting, seed). The score is the relative deviation
    ``|x − mean| / |mean|`` per column and setting, summed; the mean is what the tables
    report, so the chosen seed is the one that best matches them. Relative (not
    range-scaled) deviation keeps negligible absolute differences from dominating.
    Ties go to the lowest seed.
    """
    score = pd.Series(0.0, index=sorted(spread["seed"].unique()))
    for _, s in spread.groupby("setting"):
        s = s.set_index("seed")
        for col in cols:
            mean = s[col].mean()
            if mean != 0:
                score = score.add((s[col] - mean).abs() / abs(mean), fill_value=0.0)
    return int(score.idxmin())


COMPRESSED: list[str] = [s for s in SETTINGS if s != "base"]
# Heatmap columns (Fig. S1/S8): overall first, then the five subgroups.
HEATMAP_COLS: list[tuple[str, str]] = [("overall", "all")] + SUBGROUPS


def seed_deltas(stats: pd.DataFrame, metric: str, group_type: str = "overall") -> pd.DataFrame:
    """Per-seed degradation rows (compressed − same-seed baseline) from stats.csv.

    Returns one row per model, setting, seed and group with ``point``, ``ci_low``,
    ``ci_high`` and ``excludes_zero``; no aggregation, so every seed stays visible.
    """
    d = stats[(stats["kind"] == "degradation") & (stats["metric"] == metric)
              & (stats["group_type"] == group_type)]
    cols = ["model", "setting", "seed", "group_type", "group_value", "point", "ci_low",
            "ci_high", "excludes_zero"]
    return d[cols].sort_values(["model", "setting", "seed"]).reset_index(drop=True)


def heatmap_matrix(stats: pd.DataFrame, model: str,
                   metric: str = "auroc") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seed-mean degradation and consistent-k per compressed setting × group.

    Returns ``(mean, k)``: both indexed by :data:`COMPRESSED` (rows) with columns
    ``group_value`` of :data:`HEATMAP_COLS` (``all``, ``F``, ``M``, ``<40``, ``40-65``,
    ``>65``). ``k`` is the :func:`_consistent_k` count over seeds.
    """
    parts = [degradation_summary(stats, gt) for gt in ("overall", "sex", "age_group")]
    d = pd.concat(parts)
    d = d[(d["model"] == model) & (d["metric"] == metric)]
    cols = [gv for _, gv in HEATMAP_COLS]
    mean = d.pivot(index="setting", columns="group_value", values="point_mean")
    k = d.pivot(index="setting", columns="group_value", values="k_sig")
    return mean.reindex(index=COMPRESSED, columns=cols), k.reindex(index=COMPRESSED,
                                                                   columns=cols)


def size_vs_degradation(results: pd.DataFrame, stats: pd.DataFrame,
                        metric: str = "auroc") -> pd.DataFrame:
    """Join subgroup test positives (results.csv) to subgroup degradation (stats.csv).

    One row per model, compressed setting, seed and subgroup (overall excluded), with
    ``n``, ``n_pos`` from the compressed run's results row and ``point`` (degradation).
    """
    d = stats[(stats["kind"] == "degradation") & (stats["metric"] == metric)
              & (stats["group_type"] != "overall")]
    keys = ["model", "setting", "seed", "group_type", "group_value"]
    r = results[results["group_type"] != "overall"][keys + ["n", "n_pos"]]
    out = d[keys + ["point", "excludes_zero"]].merge(r, on=keys, how="left",
                                                     validate="one_to_one")
    return out.sort_values(keys).reset_index(drop=True)


def delta_vs_baseline(results: pd.DataFrame, stats: pd.DataFrame,
                      metric: str = "ece") -> pd.DataFrame:
    """Per-seed overall degradation joined to that seed's logged baseline value.

    Adds ``base_value`` (the same-seed baseline's overall ``metric`` in results.csv) to
    every :func:`seed_deltas` row, so the change can be read against where it started.
    """
    d = seed_deltas(stats, metric, "overall")
    b = results[(results["group_type"] == "overall") & (results["setting"] == "base")]
    b = b[["model", "seed", metric]].rename(columns={metric: "base_value"})
    return d.merge(b, on=["model", "seed"], how="left", validate="many_to_one")


def tradeoff_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Overall AUROC mean/min/max over seeds with nominal size and sparsity (Fig. F5)."""
    o = results[results["group_type"] == "overall"]
    g = o.groupby(["model", "setting"]).agg(
        auroc_mean=("auroc", "mean"), auroc_min=("auroc", "min"),
        auroc_max=("auroc", "max"), size_mb=("model_size_mb", "first"),
        sparsity=("sparsity", "mean"), n_seeds=("seed", "nunique"))
    return g.reset_index()


def build_main_table(summary: pd.DataFrame, overall_deg: pd.DataFrame) -> pd.DataFrame:
    """T1: one row per setting, AUROC/ECE (mean ± std) per model, plus k/3 for ΔAUROC.

    Rows follow :data:`SETTINGS`; any :data:`CONTROLS` present in ``summary`` are
    appended as labelled control rows at the end.
    """
    k = overall_deg[overall_deg["metric"] == "auroc"][["model", "setting", "k_sig"]]
    m = summary.merge(k, on=["model", "setting"], how="left")
    rows = []
    controls = [c for c in CONTROLS if (summary["setting"] == c).any()]
    for setting in SETTINGS + controls:
        row: dict[str, object] = {"setting": SETTING_LABELS[setting]}
        for model in MODELS:
            x = m[(m["model"] == model) & (m["setting"] == setting)]
            if x.empty:
                continue
            x = x.iloc[0]
            label = MODEL_LABELS[model]
            k_sig = "" if pd.isna(x["k_sig"]) else f"{int(x['k_sig'])}/3"
            row[f"{label} AUROC"] = f"{x['auroc_mean']:.3f} ± {x['auroc_std']:.3f}"
            row[f"{label} ECE"] = f"{x['ece_mean']:.3f} ± {x['ece_std']:.3f}"
            row[f"{label} ΔAUROC sig"] = k_sig
            row[f"{label} size MB"] = f"{x['size_mb']:.1f}"
        row["sparsity"] = f"{summary[summary['setting'] == setting]['sparsity'].mean():.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def build_contrast_table(contrasts: pd.DataFrame) -> pd.DataFrame:
    """T2: contrasts significant in ≥2/3 seeds, with readable labels."""
    t = contrasts.copy()
    t["model"] = t["model"].map(MODEL_LABELS)
    t["setting"] = t["setting"].map(SETTING_LABELS)
    t["metric"] = t["metric"].str.upper()
    t["k/3"] = t["k_sig"].astype(int).astype(str) + "/3"
    t["mean diff"] = t["point_mean"].map(lambda v: f"{v:+.3f}")
    t = t.rename(columns={"group_value": "contrast"})
    return t[["model", "setting", "metric", "contrast", "mean diff", "k/3"]]


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Render a table as booktabs LaTeX (strings are escaped for LaTeX)."""
    def esc(v: object) -> str:
        s = str(v)
        for a, b in (("%", r"\%"), ("_", r"\_"), ("±", r"$\pm$"), ("Δ", r"$\Delta$"),
                     ("<", r"$<$"), (">", r"$>$")):
            s = s.replace(a, b)
        return s

    cols = list(df.columns)
    lines = [r"\begin{table}", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\scriptsize", rf"\begin{{tabular}}{{l{'c' * (len(cols) - 1)}}}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"
