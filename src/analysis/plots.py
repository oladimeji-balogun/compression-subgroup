"""Figure functions for the paper (PROJECT_PLAN Section 17).

Each function takes logged/aggregated frames and returns a matplotlib Figure; saving is
done by :func:`save`. No metric is recomputed here: plotted AUROC values are seed means /
ranges of the AUROC logged in ``results.csv``, and the AUROC/ECE labels in Figure 3 are
passed in from ``results.csv``. Figure 3 plots raw predicted probabilities, which are not
a metric.

Style rules: Okabe-Ito colour-blind-safe palette; colour is always paired with a marker,
line style, fill or hatch (greyscale-safe); no titles inside the image (captions carry
them), only short panel labels; sized for a 12.2 cm LNCS text width with text >= 7 pt.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.analysis.aggregate import FAMILIES, MODEL_LABELS, MODELS  # noqa: E402

CM = 1 / 2.54  # inches per cm
TEXT_WIDTH_CM = 12.2
FONT_PT = 7.0
CHANCE = 0.5

# Okabe-Ito. Models keep the same colour + marker + line style in every figure.
MODEL_STYLE: dict[str, dict[str, object]] = {
    "resnet18": {"color": "#0072B2", "marker": "o", "linestyle": "-"},
    "mobilenetv3_small": {"color": "#D55E00", "marker": "s", "linestyle": "-."},
}
GREY = "0.55"
SKY = "#56B4E9"  # Okabe-Ito sky blue (non-melanoma in Figure 3)

# Figure 2 x layout: sex block, gap, age block ordered young -> old.
F2_GROUPS: list[tuple[str, str, str, float]] = [
    ("sex", "F", "F", 0.0), ("sex", "M", "M", 1.0),
    ("age_group", "<40", "<40", 2.5), ("age_group", "40-65", "40–65", 3.5),
    ("age_group", ">65", ">65", 4.5),
]
F2_SEP_X = 1.75  # sex | age separator


def set_style() -> None:
    """Print-ready defaults: every text element at 7 pt, thin lines, no top/right spines."""
    plt.rcParams.update({
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "hatch.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
    })


def save(fig: plt.Figure, out_dir: str, name: str) -> list[str]:
    """Write ``name`` as PDF and 300-dpi PNG at the figure's own size; return the paths.

    No tight-bbox cropping, so the printed width is exactly the figure width chosen
    for the 12.2 cm text column.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, f"{name}.{ext}") for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def _panel_label(ax: plt.Axes, text: str) -> None:
    """Short panel label, left-aligned above the axes (not a figure title)."""
    ax.set_title(text, loc="left", fontsize=FONT_PT, pad=3)


def fig_auroc_strength(auroc: pd.DataFrame) -> plt.Figure:
    """Figure 1: overall test AUROC vs compression strength, one panel per family.

    ``auroc`` is :func:`~src.analysis.aggregate.auroc_seed_summary` output. Per model:
    line + markers = seed mean, shaded band = seed min–max, thin dashed line in the
    model's colour = baseline seed mean. Faint dotted line = chance (0.5).
    """
    o = auroc[auroc["group_type"] == "overall"]
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(TEXT_WIDTH_CM * CM, 5.6 * CM),
                             sharey=True)
    for col, (ax, (family, settings)) in enumerate(zip(axes, FAMILIES)):
        x = np.arange(len(settings))
        ax.axhline(CHANCE, color="0.7", linewidth=0.6, linestyle=":", zorder=0)
        for model in MODELS:
            st = MODEL_STYLE[model]
            om = o[o["model"] == model].set_index("setting")
            base = om.loc["base", "auroc_mean"]
            ax.axhline(base, color=st["color"], linewidth=0.7, linestyle=(0, (4, 2)),
                       alpha=0.9, zorder=1)
            f = om.reindex(settings)
            ax.fill_between(x, f["auroc_min"], f["auroc_max"], color=st["color"],
                            alpha=0.18, linewidth=0, zorder=2)
            ax.plot(x, f["auroc_mean"], color=st["color"], marker=st["marker"],
                    linestyle=st["linestyle"], markersize=3.8, linewidth=1.1, zorder=3)
        ax.set_xticks(x)
        if family == "Quantization":
            ax.set_xticklabels([f"{s[1:]}-bit" for s in settings])
            ax.set_xlabel("weight precision")
        else:
            ax.set_xticklabels([f"{s[1:3]}%" for s in settings])
            ax.set_xlabel("sparsity")
        ax.set_xlim(-0.3, len(settings) - 0.7)
        _panel_label(ax, f"({'abc'[col]}) {family}")
    axes[0].set_ylim(0.45, 0.92)
    axes[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    axes[0].set_ylabel("test AUROC")

    handles = [Line2D([], [], color=MODEL_STYLE[m]["color"], marker=MODEL_STYLE[m]["marker"],
                      linestyle=MODEL_STYLE[m]["linestyle"], markersize=3.8, linewidth=1.1,
                      label=MODEL_LABELS[m]) for m in MODELS]
    handles += [Line2D([], [], color="0.3", linewidth=0.7, linestyle=(0, (4, 2)),
                       label="baseline"),
                Patch(facecolor="0.3", alpha=0.18, linewidth=0, label="seed min–max"),
                Line2D([], [], color="0.7", linewidth=0.6, linestyle=":", label="chance")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.1, handletextpad=0.4)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.84, bottom=0.17, wspace=0.10)
    return fig


def fig_subgroup_bars(panels: list[tuple[str, pd.DataFrame]]) -> plt.Figure:
    """Figure 2: per-subgroup AUROC, baseline vs compressed, one panel per run type.

    ``panels`` is a list of (panel label, :func:`~src.analysis.aggregate.subgroup_drops`
    frame). Bar = seed mean, error bar = std over seeds. Baseline bars are light grey,
    compressed bars are hatched vermillion. The number above each pair is the drop
    (compressed − baseline, seed means).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH_CM * CM, 5.6 * CM),
                             sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.38
    err_kw = {"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6, "ecolor": "black"}
    comp_color = MODEL_STYLE["mobilenetv3_small"]["color"]
    for ax, (label, d) in zip(axes, panels):
        d = d.set_index(["group_type", "group_value"])
        xs = np.array([g[3] for g in F2_GROUPS])
        keys = [(g[0], g[1]) for g in F2_GROUPS]
        r = d.loc[keys]
        ax.axhline(CHANCE, color="0.6", linewidth=0.6, linestyle=":", zorder=0)
        ax.axvline(F2_SEP_X, color="0.8", linewidth=0.6, zorder=0)
        ax.bar(xs - w / 2, r["base_mean"], w, yerr=r["base_std"], color="0.82",
               edgecolor="black", linewidth=0.5, error_kw=err_kw, zorder=2)
        ax.bar(xs + w / 2, r["comp_mean"], w, yerr=r["comp_std"], color=comp_color,
               edgecolor="black", linewidth=0.5, hatch="////", error_kw=err_kw, zorder=2)
        for xi, drop in zip(xs, r["drop"]):
            ax.text(xi, 0.965, f"{drop:+.2f}".replace("-", "−"), ha="center", va="bottom",
                    fontsize=FONT_PT, color="0.15")
        ax.set_xticks(xs)
        ax.set_xticklabels([g[2] for g in F2_GROUPS])
        ax.set_xlim(-0.6, 5.1)
        for text, xc in (("sex", 0.5), ("age", 3.5)):
            ax.annotate(text, xy=(xc, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -13), textcoords="offset points", ha="center", va="top",
                        fontsize=FONT_PT, color="0.3")
        _panel_label(ax, label)
    axes[0].set_ylim(0, 1.04)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_ylabel("test AUROC")

    handles = [Patch(facecolor="0.82", edgecolor="black", linewidth=0.5, label="Baseline"),
               Patch(facecolor=comp_color, edgecolor="black", linewidth=0.5, hatch="////",
                     label="Compressed"),
               Line2D([], [], color="0.6", linewidth=0.6, linestyle=":", label="chance"),
               Line2D([], [], color="none", label="numbers = AUROC drop")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.4, handletextpad=0.5, handlelength=1.6)
    fig.subplots_adjust(left=0.105, right=0.99, top=0.84, bottom=0.16, wspace=0.10)
    return fig


def fig_prediction_collapse(panels: list[tuple[str, pd.DataFrame, float, float]],
                            base_rate: float, bins: int = 20) -> plt.Figure:
    """Figure 3: histograms of predicted probability by true label, one panel per run.

    ``panels`` is a list of (panel label, prediction frame with ``y_true``/``p``, logged
    AUROC, logged ECE). Same bins on [0, 1] and a shared density y-axis in every panel.
    Non-melanoma: filled sky blue. Melanoma: vermillion outline with hatching. Dashed
    vertical line: test-set base rate (melanoma prevalence).
    """
    edges = np.linspace(0, 1, bins + 1)
    mel = MODEL_STYLE["mobilenetv3_small"]["color"]
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH_CM * CM, 5.4 * CM),
                             sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (label, pred, auroc, ece) in zip(axes, panels):
        neg = pred.loc[pred["y_true"] == 0, "p"]
        pos = pred.loc[pred["y_true"] == 1, "p"]
        ax.hist(neg, bins=edges, density=True, histtype="stepfilled", color=SKY,
                alpha=0.75, edgecolor="#2a7fb0", linewidth=0.6, zorder=2)
        ax.hist(pos, bins=edges, density=True, histtype="stepfilled", facecolor="none",
                edgecolor=mel, hatch="////", linewidth=1.1, zorder=3)
        ax.axvline(base_rate, color="black", linewidth=0.8, linestyle="--", zorder=4)
        ax.text(base_rate + 0.02, 0.97, "base rate", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=FONT_PT, color="black")
        ax.text(0.97, 0.97, f"AUROC {auroc:.3f}\nECE {ece:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=FONT_PT, linespacing=1.3,
                bbox={"boxstyle": "square,pad=0.25", "facecolor": "white",
                      "edgecolor": "0.7", "linewidth": 0.5})
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel("predicted melanoma probability")
        _panel_label(ax, label)
    axes[0].set_ylabel("density")

    handles = [Patch(facecolor=SKY, alpha=0.75, edgecolor="#2a7fb0", linewidth=0.6,
                     label="non-melanoma (y = 0)"),
               Patch(facecolor="none", edgecolor=mel, hatch="////", linewidth=1.1,
                     label="melanoma (y = 1)"),
               Line2D([], [], color="black", linewidth=0.8, linestyle="--",
                      label=f"base rate ({base_rate:.3f})")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.4, handletextpad=0.5, handlelength=1.6)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.17, wspace=0.12)
    return fig
