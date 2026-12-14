"""Camera-ready tables from ``results/tables/RV_seed_stats.csv`` and ``results.csv``.

* ``RV_T2_seed_tests.tex`` (Reviewer 1 points 1-3, Reviewer 2 point 3): overall ΔAUROC per
  setting and model as seed mean with the 95% seed t-interval, the minimum detectable change
  (its half-width) and the TOST equivalence verdict at the configured margin.
* ``RV_T3_subgroups.tex`` (Reviewer 3 point 1): per subgroup, test n and positives, baseline
  AUROC/ECE (seed means), and ΔAUROC / ΔECE (seed means) with the seed-pooled 95% bootstrap
  interval for the settings discussed in the text. Bold: the 95% seed t-interval also
  excludes zero.
* ``RV_T4_sensitivity.tex`` (Reviewer 2 point 2): the final-epoch baseline family (D19), overall
  ΔAUROC and ΔECE as seed mean with the 95% seed t-interval, against the final-epoch baseline
  (and P70 +FT against its FT-only control), with the same verdicts as Table 2.

Only formatting happens here; every number is read from the two CSVs (no metric is
recomputed). Output goes to ``results/tables/`` (derived, safe to regenerate).

Usage:
    poetry run python scripts/revision_tables.py
"""

from __future__ import annotations

import os

import pandas as pd

from src.analysis.aggregate import SETTING_LABELS, SUBGROUPS, load_results

STATS_PATH = os.path.join("results", "tables", "RV_seed_stats.csv")
RESULTS_PATH = os.path.join("results", "results.csv")
OUT_DIR = os.path.join("results", "tables")

T2_ROWS = ["q8", "q6", "q4", "p30_oneshot", "p50_oneshot", "p70_oneshot", "ft0"]
T2_VS_FT0 = ["p30", "p50", "p70"]
# (model, setting) blocks of the subgroup table, in display order.
T3_BLOCKS = [("resnet18", "q4"), ("mobilenetv3_small", "q4"),
             ("mobilenetv3_small", "p70_oneshot")]
MODEL_SHORT = {"resnet18": "ResNet18", "mobilenetv3_small": "MobileNetV3-S"}
GROUP_LABELS = {"all": "Overall", "F": "F", "M": "M", "<40": "$<$40", "40-65": "40--65",
                ">65": "$>$65"}
COLS = [("overall", "all")] + SUBGROUPS


def _f(x: float, nd: int = 3, sign: bool = True) -> str:
    """Format a number with a true minus sign for LaTeX."""
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$")


def _row(stats: pd.DataFrame, model: str, ref: str, comp: str, metric: str,
         group: tuple[str, str] = ("overall", "all")) -> pd.Series:
    r = stats[(stats["model"] == model) & (stats["ref"] == ref) & (stats["comp"] == comp)
              & (stats["metric"] == metric) & (stats["kind"] == "degradation")
              & (stats["group_type"] == group[0]) & (stats["group_value"] == group[1])]
    if len(r) != 1:
        raise KeyError(f"expected one row for {model} {ref}->{comp} {metric} {group}")
    return r.iloc[0]


def seed_test_table(stats: pd.DataFrame) -> str:
    """LaTeX body of the seed-level test table (Table 2)."""
    lines = []
    blocks = [("vs.\\ baseline", "base", T2_ROWS), ("vs.\\ FT-only control", "ft0", T2_VS_FT0)]
    for title, ref, settings in blocks:
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for st in settings:
            label = "FT-only control" if st == "ft0" else SETTING_LABELS[st]
            cells = [label.replace("%", "\\%")]
            for model in ("resnet18", "mobilenetv3_small"):
                r = _row(stats, model, ref, st, "auroc")
                ci = f"[{_f(r['t95_low'])}, {_f(r['t95_high'])}]"
                detectable = r["t95_high"] < 0 or r["t95_low"] > 0
                if r["equivalent"]:  # dagger: equivalent within the margin yet detectable
                    verdict = "equiv.$^\\dagger$" if detectable else "equiv."
                else:
                    verdict = ("loss" if r["t95_high"] < 0 else "gain") if detectable else "--"
                cells += [f"{_f(r['seed_mean'])} {ci}", f"{r['mde95']:.3f}", verdict]
            lines.append(" & ".join(cells) + "\\\\")
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


def _verdict(r: pd.Series) -> str:
    """Table-2 verdict for one degradation row (equivalence, loss/gain, or none)."""
    detectable = r["t95_high"] < 0 or r["t95_low"] > 0
    if r["equivalent"] is True or r["equivalent"] == "True":
        return "equiv.$^\\dagger$" if detectable else "equiv."
    return ("loss" if r["t95_high"] < 0 else "gain") if detectable else "--"


def sensitivity_table(stats: pd.DataFrame) -> str:
    """LaTeX body of the final-epoch baseline table (Table 4), one row block per model."""
    lines = []
    rows = [("last", st) for st in T2_ROWS] + [("last_ft0", "p70")]
    for model in ("resnet18", "mobilenetv3_small"):
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{MODEL_SHORT[model]}}}}}\\\\")
        for ref, st in rows:
            label = "FT-only control" if st == "ft0" else SETTING_LABELS[st]
            if ref == "last_ft0":
                label += " vs.\\ control"
            a = _row(stats, model, ref, f"last_{st}", "auroc")
            e = _row(stats, model, ref, f"last_{st}", "ece")
            ea = _f(e["seed_mean"])
            if e["t95_high"] < 0 or e["t95_low"] > 0:
                ea = f"\\textbf{{{ea}}}"
            lines.append(" & ".join([
                label.replace("%", "\\%"),
                f"{_f(a['seed_mean'])} [{_f(a['t95_low'])}, {_f(a['t95_high'])}]",
                _verdict(a), f"{ea} [{_f(e['t95_low'])}, {_f(e['t95_high'])}]"]) + "\\\\")
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


def subgroup_table(stats: pd.DataFrame, results: pd.DataFrame) -> str:
    """LaTeX body of the subgroup table (Table 3)."""
    base = results[results["setting"] == "base"]
    lines = []
    n_cells, pos_cells = ["$n$ (test)"], ["positives"]
    counts = base[base["model"] == "resnet18"].drop_duplicates(["group_type", "group_value"])
    for gt, gv in COLS:
        c = counts[(counts["group_type"] == gt) & (counts["group_value"].astype(str) == gv)].iloc[0]
        n_cells.append(f"{int(c['n']):,}")
        pos_cells.append(f"{int(c['n_pos']):,}")
    lines += [" & ".join(n_cells) + "\\\\", " & ".join(pos_cells) + "\\\\", "\\midrule"]

    done_base = set()
    for model, setting in T3_BLOCKS:
        if model not in done_base:
            b = base[base["model"] == model]
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{MODEL_SHORT[model]}}}}}\\\\")
            for metric in ("auroc", "ece"):
                cells = [f"base {metric.upper()}"]
                for gt, gv in COLS:
                    g = b[(b["group_type"] == gt) & (b["group_value"].astype(str) == gv)]
                    cells.append(f"{g[metric].mean():.3f}")
                lines.append(" & ".join(cells) + "\\\\")
            done_base.add(model)
        short = SETTING_LABELS[setting].replace("P 70% one-shot", "P70 1-shot").replace(
            "Q 4-bit", "Q4").replace("%", "\\%")
        for metric, label in (("auroc", "$\\Delta$AUROC"), ("ece", "$\\Delta$ECE")):
            vals = [f"{short} {label}"]
            cis = [""]
            for g in COLS:
                r = _row(stats, model, "base", setting, metric, g)
                v = _f(r["seed_mean"])
                if r["t95_high"] < 0 or r["t95_low"] > 0:
                    v = f"\\textbf{{{v}}}"
                vals.append(v)
                lo, hi = (_f(r[k], 2).replace("0.", ".", 1) for k in ("ci95_low", "ci95_high"))
                cis.append(f"\\tiny[{lo}, {hi}]")
            lines += [" & ".join(vals) + "\\\\", " & ".join(cis) + "\\\\"]
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


def contrast_screen(stats: pd.DataFrame, settings: list[str]) -> pd.DataFrame:
    """Count subgroup contrasts whose 95% seed t-interval excludes zero (exploratory screen).

    Per metric over both models and ``settings`` (against ``base``): number of contrasts,
    number excluding zero, the count expected by chance at 5% if every contrast were null,
    and how many of the excluding ones are smaller than 0.01 in absolute size.
    """
    c = stats[(stats["kind"] == "contrast") & (stats["ref"] == "base")
              & (stats["comp"].isin(settings))]
    excl = (c["t95_low"] > 0) | (c["t95_high"] < 0)
    small = excl & (c["seed_mean"].abs() < 0.01)
    g = pd.DataFrame({"metric": c["metric"], "excl": excl, "small": small})
    out = g.groupby("metric").agg(n=("excl", "size"), n_excl=("excl", "sum"),
                                  n_excl_below_0p01=("small", "sum"))
    out["expected_by_chance"] = 0.05 * out["n"]
    return out.reset_index()


def main() -> None:
    """Write both LaTeX table bodies to :data:`OUT_DIR` and the contrast screen counts."""
    stats = pd.read_csv(STATS_PATH)
    results = load_results(RESULTS_PATH)
    screen = contrast_screen(stats, [s for s in T2_ROWS if s != "ft0"] + T2_VS_FT0)
    screen.to_csv(os.path.join(OUT_DIR, "RV_contrast_screen.csv"), index=False)
    print(screen.to_string(index=False))
    for name, body in (("RV_T2_seed_tests", seed_test_table(stats)),
                       ("RV_T3_subgroups", subgroup_table(stats, results)),
                       ("RV_T4_sensitivity", sensitivity_table(stats))):
        path = os.path.join(OUT_DIR, f"{name}.tex")
        with open(path, "w") as fh:
            fh.write(body + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
