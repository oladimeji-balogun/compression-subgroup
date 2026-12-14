"""Tests for seed aggregation and table building (src/analysis/aggregate.py).

Small synthetic frames only; no real results files are read.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import pytest

from src.analysis.aggregate import (
    COMPRESSED, HEATMAP_COLS, SETTING_LABELS, SETTINGS, SUBGROUPS, _consistent_k,
    auroc_seed_summary, build_main_table, compression_only, damaging_settings,
    delta_vs_baseline, heatmap_matrix, load_results,
    load_stats, most_typical_seed, normalised_loss, normalised_loss_summary, sample_std,
    seed_deltas, seed_summary, size_vs_degradation, subgroup_drops,
    tradeoff_summary,
)


def _k(points: list[float], excludes: list[bool]) -> int:
    return _consistent_k(pd.DataFrame({"point": points, "excludes_zero": excludes}))


def test_consistent_k_counts_same_sign_significant_seeds() -> None:
    assert _k([-0.1, -0.2, -0.05], [True, True, True]) == 3
    assert _k([0.1, 0.2, 0.05], [True, True, False]) == 2
    assert _k([0.1, 0.2, 0.05], [False, False, False]) == 0


def test_consistent_k_mixed_sign_is_not_a_replication() -> None:
    # Two significant seeds pointing in opposite directions: only 1 agrees with itself.
    assert _k([0.1, -0.1, 0.02], [True, True, False]) == 1


def test_consistent_k_ignores_non_significant_seeds_for_direction() -> None:
    # The non-significant negative seed must not count toward either side.
    assert _k([0.1, 0.1, -0.3], [True, True, False]) == 2


def _result_row(seed: int, ts: str, auroc: float, model: str = "resnet18",
                split: str = "test") -> dict[str, object]:
    return {"run_id": f"isic2019_{model}_base_s{seed}", "dataset": "isic2019",
            "model": model, "setting": "base", "seed": seed, "git_commit": "abc",
            "timestamp": ts, "split": split, "group_type": "overall", "group_value": "all",
            "n": 10, "n_pos": 5, "n_neg": 5, "auroc": auroc, "ece": 0.1, "brier": 0.1,
            "model_size_mb": 44.7, "sparsity": 0.0}


def test_load_results_keeps_latest_row_per_run_and_group(tmp_path: Path) -> None:
    rows = [
        _result_row(0, "2026-10-20T10:00:00", 0.80),   # superseded re-evaluation
        _result_row(1, "2026-10-20T11:00:00", 0.85),
        _result_row(0, "2026-10-21T10:00:00", 0.90),   # latest for seed 0
        _result_row(0, "2026-10-22T10:00:00", 0.10, split="val"),     # other split
        _result_row(0, "2026-10-22T10:00:00", 0.10, model="deit_tiny"),  # out of scope
    ]
    path = tmp_path / "results.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    df = load_results(str(path))
    assert len(df) == 2
    assert df.set_index("seed").loc[0, "auroc"] == 0.90
    assert df.set_index("seed").loc[1, "auroc"] == 0.85


def test_load_stats_keeps_last_row_per_comparison(tmp_path: Path) -> None:
    base = {"kind": "degradation", "group_type": "overall", "group_value": "all",
            "metric": "auroc", "ci_low": -0.1, "ci_high": 0.0, "excludes_zero": False,
            "reportable": True, "dataset": "isic2019", "model": "resnet18",
            "setting": "q4", "seed": 0, "baseline_run": "b", "compressed_run": "c",
            "split": "test"}
    rows = [{**base, "point": -0.01}, {**base, "metric": "ece", "point": 0.2},
            {**base, "point": -0.05}]  # appended later: replaces the first auroc row
    path = tmp_path / "stats.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    df = load_stats(str(path))
    assert len(df) == 2
    assert df.set_index("metric").loc["auroc", "point"] == -0.05


def test_build_main_table_orders_rows_base_to_p70_oneshot() -> None:
    # Summary rows deliberately shuffled; output must follow SETTINGS order.
    summary = pd.DataFrame([
        {"model": "resnet18", "setting": s, "auroc_mean": 0.8, "auroc_std": 0.01,
         "ece_mean": 0.1, "ece_std": 0.01, "brier_mean": 0.1, "size_mb": 44.7,
         "sparsity": 0.0, "n_seeds": 3}
        for s in reversed(SETTINGS)
    ])
    deg = pd.DataFrame([{"model": "resnet18", "setting": s, "metric": "auroc", "k_sig": 1}
                        for s in SETTINGS if s != "base"])
    t1 = build_main_table(summary, deg)
    assert list(t1["setting"]) == [SETTING_LABELS[s] for s in SETTINGS]
    assert t1["setting"].iloc[0] == "Baseline"
    assert t1["setting"].iloc[-1] == "P 70% one-shot"
    assert t1.loc[0, "ResNet18 ΔAUROC sig"] == ""  # baseline has no degradation row


def test_build_main_table_appends_ft0_as_labelled_control_row() -> None:
    summary = pd.DataFrame([
        {"model": "resnet18", "setting": s, "auroc_mean": 0.8, "auroc_std": 0.01,
         "ece_mean": 0.1, "ece_std": 0.01, "brier_mean": 0.1, "size_mb": 44.7,
         "sparsity": 0.0, "n_seeds": 3}
        for s in SETTINGS + ["ft0"]
    ])
    deg = pd.DataFrame([{"model": "resnet18", "setting": s, "metric": "auroc", "k_sig": 2}
                        for s in SETTINGS + ["ft0"] if s != "base"])
    t1 = build_main_table(summary, deg)
    assert list(t1["setting"]) == [SETTING_LABELS[s] for s in SETTINGS + ["ft0"]]
    assert "control" in t1["setting"].iloc[-1]
    assert t1["ResNet18 ΔAUROC sig"].iloc[-1] == "2/3"
    assert "ft0" not in COMPRESSED  # kept out of the figure families


def test_compression_only_drops_control_rows() -> None:
    df = pd.DataFrame({"setting": ["base", "q4", "ft0", "p70"]})
    assert list(compression_only(df)["setting"]) == ["base", "q4", "p70"]


def _group_rows(setting: str, aurocs: dict[int, float]) -> list[dict[str, object]]:
    """One results row per seed for every subgroup, all with the same AUROC per seed."""
    return [{"model": "mobilenetv3_small", "setting": setting, "seed": seed,
             "group_type": gt, "group_value": gv, "auroc": a}
            for seed, a in aurocs.items() for gt, gv in SUBGROUPS]


def test_auroc_seed_summary_mean_std_min_max_over_seeds() -> None:
    df = pd.DataFrame(_group_rows("base", {0: 0.80, 1: 0.90, 2: 0.85}))
    s = auroc_seed_summary(df)
    assert len(s) == len(SUBGROUPS)
    r = s[(s["group_type"] == "age_group") & (s["group_value"] == ">65")].iloc[0]
    assert r["auroc_mean"] == pytest.approx(0.85)
    assert r["auroc_std"] == pytest.approx(0.05)  # sample std (ddof=1)
    assert (r["auroc_min"], r["auroc_max"], r["n_seeds"]) == (0.80, 0.90, 3)


def test_subgroup_drops_is_compressed_minus_baseline_in_subgroup_order() -> None:
    rows = _group_rows("base", {0: 0.90, 1: 0.86, 2: 0.88})
    rows += _group_rows("p70_oneshot", {0: 0.60, 1: 0.50, 2: 0.55})
    d = subgroup_drops(auroc_seed_summary(pd.DataFrame(rows)), "mobilenetv3_small",
                       "p70_oneshot")
    assert list(zip(d["group_type"], d["group_value"])) == SUBGROUPS
    assert d["base_mean"].iloc[0] == pytest.approx(0.88)
    assert d["comp_mean"].iloc[0] == pytest.approx(0.55)
    assert d["drop"].iloc[0] == pytest.approx(-0.33)  # negative = AUROC lost


def test_most_typical_seed_picks_seed_closest_to_the_mean() -> None:
    spread = pd.DataFrame([
        {"setting": "base", "seed": 0, "x": 0.30}, {"setting": "base", "seed": 1, "x": 0.31},
        {"setting": "base", "seed": 2, "x": 0.50},
        {"setting": "comp", "seed": 0, "x": 0.10}, {"setting": "comp", "seed": 1, "x": 0.13},
        {"setting": "comp", "seed": 2, "x": 0.12},
    ])
    # base mean 0.37 -> seed 1 nearest; comp mean ≈0.117 -> seed 2 nearest, seed 1 close.
    assert most_typical_seed(spread, ["x"]) == 1


def test_most_typical_seed_ties_go_to_lowest_seed() -> None:
    spread = pd.DataFrame([{"setting": "base", "seed": s, "x": 0.2} for s in (0, 1, 2)])
    assert most_typical_seed(spread, ["x"]) == 0


def _deg(model: str, setting: str, seed: int, gt: str, gv: str, point: float,
         sig: bool = True, metric: str = "auroc") -> dict[str, object]:
    """One stats.csv degradation row."""
    return {"kind": "degradation", "metric": metric, "model": model, "setting": setting,
            "seed": seed, "group_type": gt, "group_value": gv, "point": point,
            "ci_low": point - 0.01, "ci_high": point + 0.01, "excludes_zero": sig}


def _full_stats(model: str = "resnet18") -> pd.DataFrame:
    """Degradation rows for every compressed setting × group × seed (point = −0.01·seed)."""
    rows = [_deg(model, s, seed, gt, gv, -0.01 * (seed + 1))
            for s in COMPRESSED for seed in (0, 1, 2) for gt, gv in HEATMAP_COLS]
    return pd.DataFrame(rows)


def test_seed_deltas_keeps_every_seed_for_one_metric_and_group() -> None:
    st = pd.concat([_full_stats(), pd.DataFrame([_deg("resnet18", "q4", 0, "overall", "all",
                                                      0.2, metric="ece")])])
    d = seed_deltas(st, "auroc")
    assert len(d) == len(COMPRESSED) * 3
    assert set(d["group_value"]) == {"all"}
    assert d[(d["setting"] == "q4")]["point"].tolist() == pytest.approx([-0.01, -0.02, -0.03])
    assert seed_deltas(st, "ece")["point"].tolist() == [0.2]


def test_heatmap_matrix_shape_order_mean_and_k() -> None:
    st = _full_stats()
    # Make one cell mixed-sign: q4 / >65 seeds +0.1, −0.1, −0.1 (all significant).
    m = (st["setting"] == "q4") & (st["group_value"] == ">65")
    st.loc[m, "point"] = [0.1, -0.1, -0.1]
    mean, k = heatmap_matrix(st, "resnet18")
    assert list(mean.index) == COMPRESSED
    assert list(mean.columns) == [gv for _, gv in HEATMAP_COLS]
    assert mean.loc["q8", "all"] == pytest.approx(-0.02)
    assert k.loc["q8", "all"] == 3
    assert mean.loc["q4", ">65"] == pytest.approx(-0.1 / 3)
    assert k.loc["q4", ">65"] == 2   # opposite-sign seed does not count


def test_size_vs_degradation_joins_n_pos_per_subgroup_and_drops_overall() -> None:
    st = _full_stats()
    res = pd.DataFrame([{"model": "resnet18", "setting": s, "seed": seed, "group_type": gt,
                         "group_value": gv, "n": 100 + i, "n_pos": 10 + i}
                        for s in COMPRESSED for seed in (0, 1, 2)
                        for i, (gt, gv) in enumerate(HEATMAP_COLS)])
    j = size_vs_degradation(res, st)
    assert len(j) == len(COMPRESSED) * 3 * len(SUBGROUPS)
    assert "overall" not in set(j["group_type"])
    assert j["n_pos"].notna().all()
    r = j[(j["setting"] == "q4") & (j["seed"] == 2) & (j["group_value"] == "<40")].iloc[0]
    assert (r["n_pos"], r["point"]) == (13, pytest.approx(-0.03))


def test_delta_vs_baseline_attaches_same_seed_baseline_value() -> None:
    st = pd.DataFrame([_deg("resnet18", "q4", s, "overall", "all", p, metric="ece")
                       for s, p in ((0, 0.1), (1, -0.05))])
    res = pd.DataFrame([{"model": "resnet18", "setting": "base", "seed": s,
                         "group_type": "overall", "group_value": "all", "ece": e}
                        for s, e in ((0, 0.2), (1, 0.15))])
    d = delta_vs_baseline(res, st, "ece").set_index("seed")
    assert d.loc[0, "base_value"] == 0.2 and d.loc[1, "base_value"] == 0.15
    assert d.loc[1, "point"] == -0.05


def test_sample_std_is_ddof_1_not_numpy_default() -> None:
    x = pd.Series([0.32436, 0.1472, 0.06271])  # ResNet18 q4 ECE per seed (FINDINGS N4)
    assert sample_std(x) == pytest.approx(0.13353, abs=1e-5)
    assert sample_std(x) != pytest.approx(float(x.to_numpy().std()))  # ddof=0 differs


def test_seed_summary_uses_sample_std() -> None:
    res = pd.DataFrame([{"model": "resnet18", "setting": "q4", "seed": s,
                         "group_type": "overall", "group_value": "all", "auroc": a,
                         "ece": a, "brier": 0.1, "model_size_mb": 5.6, "sparsity": 0.0}
                        for s, a in ((0, 0.80), (1, 0.90), (2, 0.85))])
    r = seed_summary(res).iloc[0]
    assert r["auroc_std"] == pytest.approx(0.05) and r["ece_std"] == pytest.approx(0.05)


def _nl_rows(setting: str, aurocs: dict[int, float]) -> list[dict[str, object]]:
    """Overall + subgroup results rows; every group gets the same AUROC per seed."""
    return [{"model": "mobilenetv3_small", "setting": setting, "seed": seed,
             "group_type": gt, "group_value": gv, "auroc": a}
            for seed, a in aurocs.items()
            for gt, gv in [("overall", "all")] + SUBGROUPS]


def test_normalised_loss_uses_same_seed_baseline() -> None:
    rows = _nl_rows("base", {0: 0.90, 1: 0.80, 2: 0.70})
    rows += _nl_rows("p70_oneshot", {0: 0.60, 1: 0.65, 2: 0.70})
    nl = normalised_loss(pd.DataFrame(rows), [("mobilenetv3_small", "p70_oneshot")])
    o = nl[nl["group_value"] == "all"].set_index("seed")["frac_lost"]
    assert o.tolist() == pytest.approx([0.75, 0.5, 0.0])  # 0.3/0.4, 0.15/0.3, 0/0.2
    s = normalised_loss_summary(nl)
    r = s[s["group_value"] == "all"].iloc[0]
    assert (r["s0"], r["s2"]) == (pytest.approx(0.75), pytest.approx(0.0))
    assert r["mean"] == pytest.approx(1.25 / 3)
    assert r["n_guarded"] == 0


def test_normalised_loss_guards_near_chance_baseline() -> None:
    rows = _nl_rows("base", {0: 0.52, 1: 0.80, 2: 0.80})
    rows += _nl_rows("q4", {0: 0.50, 1: 0.60, 2: 0.60})
    nl = normalised_loss(pd.DataFrame(rows), [("mobilenetv3_small", "q4")])
    o = nl[nl["group_value"] == "all"].set_index("seed")
    assert bool(o.loc[0, "guarded"]) and pd.isna(o.loc[0, "frac_lost"])
    s = normalised_loss_summary(nl)
    r = s[s["group_value"] == "all"].iloc[0]
    assert r["n_guarded"] == 1 and pd.isna(r["mean"])


def test_damaging_settings_needs_negative_mean_and_3_of_3() -> None:
    rows = [_deg("resnet18", "q4", s, "overall", "all", -0.05) for s in (0, 1, 2)]
    rows += [_deg("resnet18", "p30", s, "overall", "all", 0.02) for s in (0, 1, 2)]
    rows += [_deg("resnet18", "q6", s, "overall", "all", -0.01, sig=s > 0)
             for s in (0, 1, 2)]
    assert damaging_settings(pd.DataFrame(rows)) == [("resnet18", "q4")]


def test_tradeoff_summary_mean_min_max_size_and_sparsity() -> None:
    res = pd.DataFrame([{"model": "resnet18", "setting": "q4", "seed": s,
                         "group_type": "overall", "group_value": "all", "auroc": a,
                         "model_size_mb": 5.6, "sparsity": 0.0}
                        for s, a in ((0, 0.80), (1, 0.79), (2, 0.82))])
    t = tradeoff_summary(res).iloc[0]
    assert t["auroc_mean"] == pytest.approx(0.80333, abs=1e-4)
    assert (t["auroc_min"], t["auroc_max"], t["size_mb"], t["n_seeds"]) == (0.79, 0.82,
                                                                             5.6, 3)


def test_split_setting_baseline_families() -> None:
    """Setting codes map to their same-seed baseline and compression core (D19)."""
    from src.utils.run_id import split_setting

    assert split_setting("base") == ("base", "base")
    assert split_setting("q4") == ("base", "q4")
    assert split_setting("p70_oneshot") == ("base", "p70_oneshot")
    assert split_setting("ft0") == ("base", "ft0")
    assert split_setting("last") == ("last", "base")
    assert split_setting("last_q4") == ("last", "q4")
    assert split_setting("last_p70_oneshot") == ("last", "p70_oneshot")
