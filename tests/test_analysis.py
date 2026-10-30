"""Tests for seed aggregation and table building (src/analysis/aggregate.py).

Small synthetic frames only; no real results files are read.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import pytest

from src.analysis.aggregate import (
    SETTING_LABELS, SETTINGS, SUBGROUPS, _consistent_k, auroc_seed_summary, build_main_table,
    load_results, load_stats, most_typical_seed, subgroup_drops,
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
