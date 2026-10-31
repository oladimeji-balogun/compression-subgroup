"""Supplementary figure functions (S1, S3, S4, S6, S7, S8).

Same rules as :mod:`src.analysis.plots`: logged metrics only (results.csv / stats.csv),
Okabe-Ito model styles, colour always paired with marker / text / hatch, no titles in the
image, 7 pt text, 12.2 cm wide. Reliability curves (S3) come only from
:func:`src.evaluation.metrics.reliability_curve`; Spearman correlations (S4, S7) are a
statistic on logged values, not a recomputed metric.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.analysis.aggregate import (
    COMPRESSED, HEATMAP_COLS, MODEL_LABELS, MODELS, SETTING_LABELS, sample_std,
)
from src.analysis.plots import (
    CM, FONT_PT, MODEL_STYLE, SEED_MARKERS, TEXT_WIDTH_CM, _panel_label,
)

HEATMAP_COL_LABELS: dict[str, str] = {"all": "overall", "F": "F", "M": "M", "<40": "<40",
                                      "40-65": "40–65", ">65": ">65"}


def _minus(v: float, fmt: str = "{:+.2f}") -> str:
    """Signed number with a typographic minus."""
    return fmt.format(v).replace("-", "−")


def fig_subgroup_heatmap(panels: list[tuple[str, pd.DataFrame, pd.DataFrame]],
                         metric: str) -> plt.Figure:
    """S1 / S8: seed-mean subgroup degradation, rows = settings, columns = groups.

    ``panels`` is a list of (label, mean, k) from
    :func:`~src.analysis.aggregate.heatmap_matrix`. One shared, symmetric colour scale
    (PuOr, perceptually uniform diverging, colour-blind safe) across panels, oriented so
    orange = worse for either metric (AUROC down, ECE up). Each cell prints its value;
    ``*`` marks cells whose 95% CI excludes zero in the same direction in 3/3 seeds.
    """
    vmax = max(float(np.nanmax(np.abs(m.to_numpy()))) for _, m, _ in panels)
    cmap = plt.get_cmap("PuOr" if metric == "auroc" else "PuOr_r")
    fig, axes = plt.subplots(len(panels), 1, figsize=(TEXT_WIDTH_CM * CM, 12.4 * CM))
    axes = np.atleast_1d(axes)
    cols = [gv for _, gv in HEATMAP_COLS]
    im = None
    for ax, (label, mean, k) in zip(axes, panels):
        vals = mean.to_numpy(dtype=float)
        im = ax.imshow(vals, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                star = "*" if k.iloc[i, j] == 3 else ""
                color = "white" if abs(v) > 0.55 * vmax else "black"
                txt = "0.000" if abs(v) < 0.0005 else _minus(v, "{:+.3f}")
                ax.text(j, i, txt + star, ha="center", va="center",
                        fontsize=FONT_PT, color=color)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([HEATMAP_COL_LABELS[c] for c in cols])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(COMPRESSED)))
        ax.set_yticklabels([SETTING_LABELS[s] for s in COMPRESSED])
        for sep in (0.5, 2.5):  # overall | sex | age
            ax.axvline(sep, color="white", linewidth=2.0)
        for sep in (2.5, 5.5):  # quantization | +FT | one-shot
            ax.axhline(sep, color="white", linewidth=2.0)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(-0.01, 1.0, label, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FONT_PT)
    cax = fig.add_axes([0.25, 0.085, 0.6, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    name = "ΔAUROC (− = worse)" if metric == "auroc" else "ΔECE (+ = worse)"
    cb.set_label(f"{name}, mean over 3 seeds;  * = CI excludes 0, same sign, 3/3 seeds")
    ticks = MaxNLocator(nbins=6, symmetric=True).tick_values(-vmax, vmax)
    cb.set_ticks([t for t in ticks if abs(t) <= vmax + 1e-9])
    cb.outline.set_linewidth(0.5)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.94, bottom=0.16, hspace=0.22)
    return fig


RELIABILITY_MIN_COUNT = 20  # bins with fewer images are drawn open and unconnected


def _reliability_line(ax: plt.Axes, rc: pd.DataFrame, style: dict[str, object]) -> None:
    """Connect bins with >= RELIABILITY_MIN_COUNT images; draw sparse bins open, unjoined."""
    full = rc[rc["count"] >= RELIABILITY_MIN_COUNT]
    sparse = rc[(rc["count"] > 0) & (rc["count"] < RELIABILITY_MIN_COUNT)]
    ax.plot(full["mean_p"], full["frac_pos"], color=style["color"],
            linestyle=style["linestyle"], marker=style["marker"],
            markerfacecolor=style["face"], markersize=3.2, linewidth=1.0,
            zorder=style["z"])
    ax.plot(sparse["mean_p"], sparse["frac_pos"], color=style["color"], linestyle="none",
            marker=style["marker"], markerfacecolor="white", markersize=2.6,
            markeredgewidth=0.6, zorder=style["z"])


def fig_reliability(panels: list[tuple[str, pd.DataFrame, pd.DataFrame, dict[str, float],
                                       dict[str, float], str]]) -> plt.Figure:
    """S3: reliability diagrams (baseline vs compressed) with a bin-count strip.

    Each panel is (label, baseline curve, compressed curve, baseline logged
    {auroc, ece}, compressed logged {auroc, ece}, model). Curves are
    :func:`~src.evaluation.metrics.reliability_curve` output (15 equal-width bins, the
    ECE binning). Baseline: grey dashed, open circles. Compressed: model colour / marker /
    line style. Bins with fewer than :data:`RELIABILITY_MIN_COUNT` images are drawn as
    small open markers without a connecting line (noisy). Strip below: images per bin
    (log scale), baseline grey, compressed hatched. Text: logged ECE and AUROC,
    baseline → compressed.
    """
    fig = plt.figure(figsize=(TEXT_WIDTH_CM * CM, 7.4 * CM))
    gs = fig.add_gridspec(2, len(panels), height_ratios=[3.2, 1.0], hspace=0.1,
                          wspace=0.1, left=0.115, right=0.985, top=0.8, bottom=0.13)
    base_style = {"color": "0.35", "linestyle": "--", "marker": "o", "face": "white", "z": 2}
    for c, (label, base, comp, bm, cm_, model) in enumerate(panels):
        st = {**MODEL_STYLE[model], "face": MODEL_STYLE[model]["color"], "z": 3}
        ax = fig.add_subplot(gs[0, c])
        ax.plot([0, 1], [0, 1], color="0.6", linewidth=0.6, linestyle=":", zorder=1)
        _reliability_line(ax, base, base_style)
        _reliability_line(ax, comp, st)
        ax.text(0.03, 0.97, f"ECE {bm['ece']:.3f} → {cm_['ece']:.3f}\n"
                            f"AUROC {bm['auroc']:.3f} → {cm_['auroc']:.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=FONT_PT,
                linespacing=1.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.tick_params(labelbottom=False)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
        if c == 0:
            ax.set_ylabel("observed melanoma rate")
        else:
            ax.tick_params(labelleft=False)
        _panel_label(ax, label)

        hx = fig.add_subplot(gs[1, c])
        centers = (base["bin_low"] + base["bin_high"]) / 2
        w = (base["bin_high"] - base["bin_low"]).iloc[0] * 0.45
        hx.bar(centers - w / 2, base["count"].replace(0, np.nan), w, color="0.75",
               edgecolor="0.35", linewidth=0.4)
        hx.bar(centers + w / 2, comp["count"].replace(0, np.nan), w, color="white",
               edgecolor=st["color"], hatch="////", linewidth=0.6)
        hx.set_yscale("log")
        hx.set_ylim(1, 5000)
        hx.set_yticks([1, 10, 100, 1000])
        hx.set_yticklabels(["1", "10", "100", "1k"])
        hx.minorticks_off()
        hx.set_xlim(0, 1)
        hx.set_xticks([0, 0.25, 0.5, 0.75, 1])
        hx.set_xticklabels(["0", ".25", ".5", ".75", "1"])
        hx.set_xlabel("mean predicted probability")
        if c == 0:
            hx.set_ylabel("n / bin")
        else:
            hx.tick_params(labelleft=False)

    handles = [Line2D([], [], color="0.35", linestyle="--", marker="o",
                      markerfacecolor="white", markersize=3.2, label="baseline")]
    handles += [Line2D([], [], color=MODEL_STYLE[m]["color"], marker=MODEL_STYLE[m]["marker"],
                       linestyle=MODEL_STYLE[m]["linestyle"], markersize=3.2,
                       label=f"{MODEL_LABELS[m]} compressed") for m in MODELS]
    handles += [Line2D([], [], color="0.6", linewidth=0.6, linestyle=":",
                       label="perfect calibration"),
                Line2D([], [], color="0.35", marker="o", markerfacecolor="white",
                       markersize=2.6, linestyle="none",
                       label=f"small open: bin < {RELIABILITY_MIN_COUNT} images"),
                Line2D([], [], color="none", label="text: baseline → compressed")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handletextpad=0.4, handlelength=2.0)
    return fig


def fig_size_vs_degradation(joined: pd.DataFrame,
                            rho: dict[str, tuple[float, float, int]]) -> plt.Figure:
    """S4: subgroup ΔAUROC vs subgroup size (test positives), one panel per model.

    ``joined`` is :func:`~src.analysis.aggregate.size_vs_degradation` output; ``rho`` maps
    model -> (Spearman rho, p, n points). x is categorical, ordered by test positives
    (the rank order Spearman uses); the tick shows group and n_pos. Points = one per
    compressed setting and seed (small deterministic horizontal jitter); black tick =
    median.
    """
    groups = (joined[["group_value", "n_pos"]].drop_duplicates()
              .sort_values("n_pos").reset_index(drop=True))
    xpos = {g: i for i, g in enumerate(groups["group_value"])}
    fig, axes = plt.subplots(1, len(MODELS), figsize=(TEXT_WIDTH_CM * CM, 6.4 * CM))
    rng = np.random.default_rng(0)  # jitter only; fixed so the figure is reproducible
    for c, (ax, model) in enumerate(zip(axes, MODELS)):
        st = MODEL_STYLE[model]
        d = joined[joined["model"] == model]
        ax.axhline(0, color="0.4", linewidth=0.6, zorder=1)
        for g, x in xpos.items():
            y = d.loc[d["group_value"] == g, "point"].to_numpy()
            jit = rng.uniform(-0.18, 0.18, len(y))
            ax.plot(x + jit, y, marker=st["marker"], color=st["color"],
                    markerfacecolor="none", markeredgewidth=0.6, markersize=3.0,
                    linestyle="none", alpha=0.85, zorder=2)
            ax.plot([x - 0.3, x + 0.3], [np.median(y)] * 2, color="black", linewidth=1.1,
                    zorder=3, solid_capstyle="butt")
        ax.set_xticks(list(xpos.values()))
        ax.set_xticklabels([f"{g.replace('40-65', '40–65')}\n{n}" for g, n in
                            zip(groups["group_value"], groups["n_pos"])])
        ax.set_xlim(-0.6, len(xpos) - 0.4)
        ax.set_xlabel("subgroup / test positives (by size)")
        # p is omitted on purpose: the points are not independent (5 subgroups repeated
        # over settings and seeds), so a p-value would overstate significance.
        r, p, n = rho[model]
        _panel_label(ax, f"({'ab'[c]}) {MODEL_LABELS[model]}\n"
                         f"Spearman ρ = {_minus(r)}")
    axes[0].set_ylabel("subgroup ΔAUROC (− = worse)")
    handles = [Line2D([], [], marker=MODEL_STYLE[m]["marker"], color=MODEL_STYLE[m]["color"],
                      markerfacecolor="none", linestyle="none", markersize=3.5,
                      label=f"{MODEL_LABELS[m]}: one setting × seed") for m in MODELS]
    handles += [Line2D([], [], color="black", linewidth=1.1, label="median")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handletextpad=0.3)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.8, bottom=0.2, wspace=0.3)
    return fig


def fig_baseline_seeds(base: pd.DataFrame) -> plt.Figure:
    """S6: baseline overall AUROC and ECE per seed (results.csv), one panel per metric.

    ``base`` has one row per model and seed with ``auroc`` and ``ece``. Both panels span
    the same y-range width (0.25) so the seed spread of the two metrics is directly
    comparable. Seed = marker shape; black tick = mean; text = mean ± std.
    """
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_CM * CM, 5.0 * CM))
    spans = {"auroc": (0.70, 0.95), "ece": (0.0, 0.25)}
    for c, (ax, metric) in enumerate(zip(axes, ("auroc", "ece"))):
        for x, model in enumerate(MODELS):
            st = MODEL_STYLE[model]
            d = base[base["model"] == model]
            for row in d.itertuples(index=False):
                ax.plot(x + (int(row.seed) - 1) * 0.12, getattr(row, metric),
                        marker=SEED_MARKERS[int(row.seed)], color=st["color"],
                        markersize=4.0, linestyle="none", zorder=3)
            m, s = d[metric].mean(), sample_std(d[metric])
            ax.plot([x - 0.25, x + 0.25], [m, m], color="black", linewidth=1.0, zorder=2)
            ax.annotate(f"{m:.3f} ± {s:.3f}", (x, d[metric].max()), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=FONT_PT)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        ax.set_ylim(*spans[metric])
        ax.set_ylabel(f"baseline test {metric.upper()}")
        _panel_label(ax, f"({'ab'[c]}) {metric.upper()}")
    handles = [Line2D([], [], marker=SEED_MARKERS[s], color="0.3", linestyle="none",
                      markersize=4.0, label=f"seed {s}") for s in (0, 1, 2)]
    handles += [Line2D([], [], color="black", linewidth=1.0, label="mean (text: ± std)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.8, bottom=0.13, wspace=0.35)
    return fig


def fig_delta_vs_baseline(d: pd.DataFrame,
                          rho: dict[str, tuple[float, float, int]]) -> plt.Figure:
    """S7: per-seed overall ΔECE vs that seed's baseline ECE, one panel per model.

    ``d`` is :func:`~src.analysis.aggregate.delta_vs_baseline` output; ``rho`` maps model ->
    (Spearman rho, p, n). Each vertical stack is one seed (its 9 compressed settings).
    Filled = CI excludes zero; open = it does not.
    """
    fig, axes = plt.subplots(1, len(MODELS), figsize=(TEXT_WIDTH_CM * CM, 6.0 * CM),
                             sharey=True)
    for c, (ax, model) in enumerate(zip(axes, MODELS)):
        st = MODEL_STYLE[model]
        f = d[d["model"] == model]
        ax.axhline(0, color="0.4", linewidth=0.6, zorder=1)
        for row in f.itertuples(index=False):
            sig = bool(row.excludes_zero)
            ax.plot(row.base_value, row.point, marker=SEED_MARKERS[int(row.seed)],
                    color=st["color"], markerfacecolor=st["color"] if sig else "white",
                    markeredgewidth=0.8, markersize=3.6, linestyle="none", zorder=3)
        ax.set_xlim(0.07, 0.24)
        ax.set_ylim(-0.125, 0.15)
        ax.set_xlabel("baseline test ECE of that seed")
        r, p, n = rho[model]
        _panel_label(ax, f"({'ab'[c]}) {MODEL_LABELS[model]}\n"
                         f"Spearman ρ = {_minus(r)}, p = {p:.2f}, n = {n}")
    axes[0].set_ylabel("ΔECE (+ = worse)")
    handles = [Line2D([], [], marker=SEED_MARKERS[s], color="0.3", markerfacecolor="0.3",
                      linestyle="none", markersize=3.6, label=f"seed {s}") for s in (0, 1, 2)]
    handles += [Line2D([], [], marker="o", color="0.3", markerfacecolor="white",
                       linestyle="none", markersize=3.6, label="open: CI includes 0"),
                Line2D([], [], color="none", label="one point per setting")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handletextpad=0.3, handlelength=1.2)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.8, bottom=0.16, wspace=0.08)
    return fig
