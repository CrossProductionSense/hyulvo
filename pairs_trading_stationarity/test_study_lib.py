# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Tests for the study's helpers (``pytest`` from the repository root)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_lib as sl  # noqa: E402


def _synthetic_pair(n: int = 500, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """A cointegrated pair: b is a random walk, a = 2 + 1.5 b + AR(1) noise."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=n)
    b = 50.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0.0, 0.5)
    return pd.Series(2.0 + 1.5 * b + noise, index=index, name="A"), pd.Series(b, index=index, name="B")


def _flat_overnight(*series: pd.Series) -> pd.DataFrame:
    """A zero overnight-return table covering ``series``' names and (union of) dates.

    Good enough for a unit test that only exercises the plumbing: the exact
    overnight/intraday decomposition arithmetic is QuantLab's own to test.
    """
    index = series[0].index
    for s in series[1:]:
        index = index.union(s.index)
    return pd.DataFrame(0.0, index=index, columns=[s.name for s in series])


def test_folds_do_not_overlap_and_formation_comes_first() -> None:
    settings = sl.Settings()
    index = pd.bdate_range("2015-01-01", periods=1000)
    folds = sl.formation_test_windows(index, settings.formation_days, settings.trading_days)
    assert len(folds) == (1000 - 252) // 126
    for f in folds:
        assert f.formation.stop == f.test.start and f.test.stop - f.test.start == 126
    for previous, current in zip(folds, folds[1:], strict=False):
        assert previous.test.stop == current.test.start


def test_pairs_are_unique_and_alphabetical() -> None:
    pairs = sl.build_pairs({"x": ["B", "A", "C"], "y": ["E", "D"]})
    assert [p.pair_id for p in pairs] == ["A/B", "A/C", "B/C", "D/E"]


def test_formation_uses_formation_rows_only() -> None:
    a, b = _synthetic_pair()
    f = sl.estimate_formation(a, b, 252)
    assert f is not None and f.beta == pytest.approx(1.5, abs=0.1) and f.adf_pvalue < 0.05
    shocked = a.copy()
    shocked.iloc[252:] += 1000.0
    assert sl.estimate_formation(shocked, b, 252) == f


def test_trade_rule_state_machine() -> None:
    z = np.array([0.0, -2.5, -1.0, -0.4, 0.0, 2.5, 1.0, 0.4, 3.0, 5.0, 0.0, 0.0])
    assert sl.trade_rule(z, sl.Settings()).tolist() == [0, 1, 1, 0, 0, -1, -1, 0, -1, 0, 0, 0]


def test_trade_rule_thresholds_are_strict_at_the_exact_boundary() -> None:
    """Entry, exit and stop all compare with a strict >/< : sitting exactly on
    entry_z/exit_z/stop_z must not itself trigger a transition, only crossing
    it does. This is exactly where a >/>= slip would go unnoticed."""
    z = np.array([
        0.0,        # flat, no signal
        -2.0,       # AT entry_z: must not enter yet
        -2.0001,    # past it: enters long
        -0.5,       # AT exit_z: must not exit yet
        -0.4999,    # past it: exits
        2.0,        # AT entry_z (short side): must not enter yet
        2.0001,     # past it: enters short
        0.5,        # AT exit_z (short side): must not exit yet
        0.4999,     # past it: exits
        -2.0001,    # re-enter long, to probe the stop from a held position
        -4.0,       # AT stop_z: must not stop yet
        -4.0001,    # past it: stops
        0.0, 0.0,   # padding (never evaluated: the last two decisions are forced flat)
    ])
    positions = sl.trade_rule(z, sl.Settings())
    assert positions.tolist() == [0, 0, 1, 1, 0, 0, -1, -1, 0, 1, 1, 0, 0, 0]


def test_weights_have_unit_gross_exposure_and_are_frozen_within_a_trade() -> None:
    w = sl.target_weights(np.array([0.0, 1.0, 1.0, 0.0]), np.array([10.0, 10.0, 12.0, 12.0]), np.array([5.0, 5.0, 4.0, 4.0]), beta=2.0)
    assert np.allclose(np.abs(w).sum(axis=1), [0, 1, 1, 0]) and w[1, 0] > 0 > w[1, 1] and np.allclose(w[1], w[2])


def test_simulation_has_no_lookahead_and_closes_inside_the_window() -> None:
    a, b = _synthetic_pair()
    s = sl.Settings()
    f = sl.estimate_formation(a, b, 252)
    assert f is not None
    overnight = _flat_overnight(a, b)
    sim = sl.simulate(a, b, 252, f, s, s.execution_model(), overnight)
    assert sim.gross.iloc[0] == 0.0 and sim.executed_gross.iloc[-1] == 0.0
    assert np.allclose(sim.net, sim.gross - sim.cost) and (sim.cost >= 0).all()
    free = sl.simulate(a, b, 252, f, s, s.execution_model(cost_multiplier=0.0), overnight)
    assert np.allclose(free.net, sim.gross)


def test_fold_statistics_recover_a_null() -> None:
    rng = np.random.default_rng(1)
    results = pd.DataFrame({"fold": np.repeat(np.arange(30), 20), "eligible": rng.random(600) < 0.3, "net_return": rng.normal(size=600)})
    test = sl.fold_level_test(results)
    assert test["n_folds"] == 30 and test["p_value"] > 0.05 and test["ci_low"] < 0 < test["ci_high"]


def test_sharpe_difference_test_runs_and_returns_a_well_formed_ci() -> None:
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2020-01-01", periods=200)
    fold_of_date = pd.Series(np.repeat(np.arange(20), 10), index=dates)
    a = pd.Series(rng.normal(0.0, 0.01, 200), index=dates)
    b = pd.Series(rng.normal(0.0, 0.01, 200), index=dates)
    result = sl.sharpe_difference_test(a, b, fold_of_date, n_boot=200, seed=0)
    assert result["n_folds"] == 20 and result["ci_low"] <= result["estimate"] <= result["ci_high"]
    assert 0.0 <= result["p_value"] <= 1.0


def test_newey_west_and_block_bootstrap_recover_a_null() -> None:
    rng = np.random.default_rng(3)
    diffs = pd.Series(rng.normal(size=34))
    hac = sl.newey_west_test(diffs, maxlags=2)
    boot = sl.block_bootstrap_ci(diffs, block_length=3, n_boot=1000, seed=0)
    assert hac["p_value"] > 0.05 and hac["ci_low"] < 0 < hac["ci_high"]
    assert boot["ci_low"] < 0 < boot["ci_high"] and boot["mean"] == pytest.approx(hac["mean"])
    assert boot["p_value"] > 0.05


def test_policy_returns_compounds_sleeves_independently_without_rebalancing() -> None:
    """Two sleeves, hand-computable: A/B earns +10 % both days, C/D earns 0 %.

    Day 1: capital is split 50/50, so the portfolio return is the plain
    average, 5 %. Day 2 must NOT repeat 5 %: if the code rebalanced back to
    50/50 every day it would, but it instead lets each sleeve's equity
    compound on its own, so A/B is already worth more of the pool by day 2
    and the portfolio return is pulled above 5 %.
    """
    dates = pd.to_datetime(["2020-01-01", "2020-01-02"])
    results = pd.DataFrame({"fold": [0, 0], "pair_id": ["A/B", "C/D"], "eligible": [True, True]})
    daily = pd.DataFrame({
        "fold": [0, 0, 0, 0], "pair_id": ["A/B", "C/D", "A/B", "C/D"],
        "date": [dates[0], dates[0], dates[1], dates[1]],
        "gross": [0.10, 0.0, 0.10, 0.0], "cost": [0.0, 0.0, 0.0, 0.0],
    })
    portfolio = sl.policy_returns(results, daily, results["eligible"])
    assert portfolio.loc[dates[0]] == pytest.approx(0.05)  # mean(1.10, 1.00) - 1
    assert portfolio.loc[dates[1]] == pytest.approx(1.105 / 1.05 - 1.0)  # mean(1.21, 1.00) / 1.05 - 1


def test_policy_returns_rejects_a_misaligned_eligible_series() -> None:
    results = pd.DataFrame({"fold": [0, 0], "pair_id": ["A/B", "C/D"], "eligible": [True, False]})
    daily = pd.DataFrame({"fold": [0, 0], "pair_id": ["A/B", "C/D"], "date": pd.to_datetime(["2020-01-01"] * 2), "gross": [0.0, 0.0], "cost": [0.0, 0.0]})
    shuffled = results["eligible"].iloc[::-1]  # same values, reversed row order -> different index order
    with pytest.raises(ValueError):
        sl.policy_returns(results, daily, shuffled)
    sl.policy_returns(results, daily, results["eligible"])  # the aligned case still works


def test_reversing_orientation_changes_the_formation_estimate() -> None:
    """OLS, the residual and the ADF/Engle-Granger tests are not symmetric in the two legs."""
    rng = np.random.default_rng(4)
    n = 400
    index = pd.bdate_range("2015-01-01", periods=n)
    b = 50.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    # Heteroskedastic noise (variance grows with t): a on b and b on a give
    # genuinely different residual scales, not just algebraically inverted ones.
    noise = rng.normal(0.0, 0.05, n) * np.arange(1, n + 1)
    a = pd.Series(2.0 + 1.5 * b + noise, index=index, name="A")
    b = pd.Series(b, index=index, name="B")
    forward = sl.estimate_formation(a, b, 252)
    backward = sl.estimate_formation(b, a, 252)
    assert forward is not None and backward is not None
    assert forward.beta != pytest.approx(1.0 / backward.beta, rel=0.05)
    assert forward.adf_pvalue != pytest.approx(backward.adf_pvalue, abs=1e-6)
