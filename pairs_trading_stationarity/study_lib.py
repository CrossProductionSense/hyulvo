"""Helpers for the ADF-filter pairs-trading study.

Everything that QuantLab already provides is imported from QuantLab and used
as is: the data pipeline and cache, the OLS hedge ratio, the spread, the ADF
and Engle-Granger tests, the execution-cost model, the accounting engine
(which shifts positions by one day so a decision can never earn the return of
the day it was made on, and fills the following day at its open rather than
at the prior close, via ``next_bar_open`` execution timing), the panel-level
inference statistics (fold-clustered bootstrap and Fama-MacBeth), and the
performance metrics.

What is written here is only the experiment itself, kept deliberately short:
fold construction, the formation-period estimates that get frozen, the fixed
trading rule and the per-pair-fold simulation. Every function is
deterministic; random draws take an explicit seed.
"""

from __future__ import annotations

import itertools
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from quantlab.backtesting.accounting import compute_asset_returns, run_accounting
from quantlab.backtesting.execution_prices import overnight_returns_for_config
from quantlab.config import (
    DataConfig,
    DataFrequency,
    DataSourceName,
    ExecutionConfig,
    ExecutionTiming,
    ExperimentConfig,
    InstrumentConfig,
    MissingValuePolicy,
    StrategyConfig,
)
from quantlab.constants import TRADING_DAYS_PER_YEAR
from quantlab.data.base import price_matrix
from quantlab.data.loader import DataLoader
from quantlab.data.storage import ParquetStorage
from quantlab.execution.execution_model import ExecutionModel
from quantlab.features.pairs_diagnostics import spread as quantlab_spread
from quantlab.features.stationarity import adf_test, cointegration_test
from quantlab.risk import metrics as M
from quantlab.risk.drawdown import max_drawdown
from quantlab.strategies.pairs_trading import rolling_hedge_parameters
from quantlab.validation.panel_inference import (
    fama_macbeth_difference,
    paired_cluster_bootstrap_sharpe_difference,
)
from quantlab.validation.splits import FormationTestWindow, formation_test_windows

# --------------------------------------------------------------------------- #
# 1. Experiment settings
# --------------------------------------------------------------------------- #

ADF_THRESHOLD = 0.05  # the filter under test: keep a pair if its formation ADF p-value is below this


@dataclass(frozen=True)
class Settings:
    """All the knobs of one run, with the values used in the study as defaults."""

    formation_days: int = 252  # ~12 months of daily data to estimate the pair
    trading_days: int = 126  # ~6 months of unseen data to trade it
    entry_z: float = 2.0  # open a position when |z| > entry_z
    exit_z: float = 0.5  # close it when |z| falls back below exit_z
    stop_z: float = 4.0  # close it if |z| exceeds stop_z (the spread has "broken")
    commission_bps: float = 2.0  # QuantLab's pairs-trading defaults for costs
    spread_bps: float = 3.0
    slippage_bps: float = 2.0

    def execution_model(self, cost_multiplier: float = 1.0) -> ExecutionModel:
        """QuantLab's cost model: commission + half the quoted spread + slippage, per leg."""
        return ExecutionModel.from_config(
            ExecutionConfig(
                commission_bps=self.commission_bps * cost_multiplier,
                spread_bps=self.spread_bps * cost_multiplier,
                slippage_bps=self.slippage_bps * cost_multiplier,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary (for the metadata file)."""
        return asdict(self)


# --------------------------------------------------------------------------- #
# 2. Universe, pairs and data
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Pair:
    """A candidate pair: ``a`` is regressed on ``b``; ``a < b`` alphabetically."""

    a: str
    b: str
    cluster: str

    @property
    def pair_id(self) -> str:
        """Stable identifier used in every result table."""
        return f"{self.a}/{self.b}"


def build_pairs(universe: Mapping[str, Sequence[str]]) -> list[Pair]:
    """Every unordered pair inside each cluster, oriented alphabetically.

    The orientation is fixed by the ticker names, never by the data, so a pair
    can never be flipped to whichever direction "looks better".
    """
    pairs: list[Pair] = []
    for cluster, symbols in universe.items():
        for a, b in itertools.combinations(sorted(symbols), 2):
            pairs.append(Pair(a, b, cluster))
    ids = [p.pair_id for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("A pair appears twice; check the universe.")
    return pairs


def load_prices(symbols: Sequence[str], start: date, end: date, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Adjusted closes through QuantLab's loader and Parquet cache.

    Returns the ``dates x symbols`` price table, the matching overnight
    (previous close -> today's open) return table QuantLab's
    ``next_bar_open`` execution timing needs (see ``simulate``), and
    QuantLab's hash of the underlying data (so a rerun can prove it used the
    same snapshot). The ``strategy`` block is required by QuantLab's config
    model; it is a placeholder and nothing from it is executed.
    """
    config = ExperimentConfig(
        experiment_name="adf_filter_pairs_trading",
        data=DataConfig(
            instruments=[InstrumentConfig(symbol=s, source=DataSourceName.YAHOO, calendar="XNYS") for s in symbols],
            start_date=start,
            end_date=end,
            frequency=DataFrequency.D1,
            missing_value_policy=MissingValuePolicy.DROP,
        ),
        strategy=StrategyConfig(name="buy_and_hold"),
        execution=ExecutionConfig(execution_timing=ExecutionTiming.NEXT_BAR_OPEN),
    )
    storage = ParquetStorage(cache_dir=Path(data_dir) / "cache", metadata_dir=Path(data_dir) / "metadata")
    frame, _report = DataLoader(storage=storage).load(config)
    prices = price_matrix(frame, adjusted=True).sort_index()
    prices.index = pd.DatetimeIndex(prices.index)
    overnight = overnight_returns_for_config(config, frame, prices)
    assert overnight is not None  # always populated: config forces next_bar_open
    return prices, overnight, ParquetStorage.hash_frame(frame)


# --------------------------------------------------------------------------- #
# 3. Walk-forward folds: QuantLab's own Gatev-Goetzmann-Rouwenhorst-style
# formation/test window generator, used as is (formation and trading windows
# never overlap and are labelled ``fold``/``formation``/``test`` by QuantLab;
# the notebook reads ``formation_start`` etc. directly off each window).
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# 4. Formation step: what gets estimated and then frozen
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Formation:
    """Numbers estimated on the formation window only."""

    alpha: float
    beta: float
    spread_mean: float
    spread_std: float
    adf_stat: float
    adf_pvalue: float
    eg_pvalue: float  # Engle-Granger p-value (the "proper" cointegration test), kept for comparison


def estimate_formation(a: pd.Series, b: pd.Series, formation_days: int) -> Formation | None:
    """OLS hedge ratio, spread moments and ADF test on the first ``formation_days`` rows.

    Uses QuantLab's ``rolling_hedge_parameters(dynamic=False)``, which fits one
    OLS regression ``a = alpha + beta * b`` on the first ``formation_days``
    rows, and QuantLab's ``spread`` and ``adf_test``. Returns ``None`` when the
    fit or the test is not usable (this never happened in the study, but the
    code must not fail silently).
    """
    intercept, slope = rolling_hedge_parameters(a, b, formation_days, dynamic=False)
    alpha, beta = float(intercept.iloc[formation_days]), float(slope.iloc[formation_days])
    if not (np.isfinite(alpha) and np.isfinite(beta)):
        return None
    a_f, b_f = a.iloc[:formation_days], b.iloc[:formation_days]
    residual = quantlab_spread(a_f, b_f, pd.Series(alpha, index=a_f.index), pd.Series(beta, index=a_f.index))
    adf = adf_test(residual)
    eg = cointegration_test(a_f, b_f)
    std = float(residual.std(ddof=1))
    if adf is None or not np.isfinite(std) or std <= 0:
        return None
    return Formation(
        alpha=alpha,
        beta=beta,
        spread_mean=float(residual.mean()),
        spread_std=std,
        adf_stat=adf.statistic,
        adf_pvalue=adf.pvalue,
        eg_pvalue=eg.pvalue if eg is not None else float("nan"),
    )


# --------------------------------------------------------------------------- #
# 5. Trading step: the fixed rule, applied out of sample
# --------------------------------------------------------------------------- #


def trade_rule(z: np.ndarray, settings: Settings) -> np.ndarray:
    """Turn the z-score path into positions: +1 long the spread, -1 short, 0 flat.

    Long the spread means long A and short B (the spread is unusually low and
    expected to rise); short the spread is the opposite. The last two decision
    days are forced flat so the closing trade, and its cost, happen inside the
    trading window (QuantLab executes a decision one day later).
    """
    positions = np.zeros(len(z))
    state = 0.0
    for t, value in enumerate(z[:-2]):
        if not np.isfinite(value) or abs(value) > settings.stop_z:
            state = 0.0
        elif state == 0.0:
            if value < -settings.entry_z:
                state = 1.0
            elif value > settings.entry_z:
                state = -1.0
        elif (state == 1.0 and value > -settings.exit_z) or (state == -1.0 and value < settings.exit_z):
            state = 0.0
        positions[t] = state
    return positions


def target_weights(positions: np.ndarray, price_a: np.ndarray, price_b: np.ndarray, beta: float) -> np.ndarray:
    """Portfolio weights of the two legs, fixed at the entry day, with |w_a| + |w_b| = 1.

    A +1 position is 1 share of A against ``beta`` shares of B; the two dollar
    amounts are scaled so the pair uses exactly one unit of capital. Between
    trades QuantLab lets the weights drift with prices (no phantom rebalancing).
    """
    weights = np.zeros((len(positions), 2))
    current = np.zeros(2)
    previous = 0.0
    for t, s in enumerate(positions):
        if s == 0.0:
            current = np.zeros(2)
        elif s != previous:
            legs = np.array([s * price_a[t], -s * beta * price_b[t]])
            current = legs / np.abs(legs).sum()
        weights[t] = current
        previous = s
    return weights


@dataclass
class Simulation:
    """Daily results of one pair in one trading window."""

    dates: pd.DatetimeIndex
    gross: pd.Series  # daily return before costs
    cost: pd.Series  # daily transaction cost (fraction of capital)
    net: pd.Series  # gross - cost
    executed_gross: pd.Series  # exposure actually held each day
    n_entries: int


def simulate(
    a: pd.Series, b: pd.Series, formation_days: int, f: Formation, settings: Settings, model: ExecutionModel,
    overnight_returns: pd.DataFrame,
) -> Simulation:
    """Trade the window after the formation rows with everything frozen from formation.

    ``a``/``b`` contain the formation rows followed by the trading rows. The
    z-score uses the frozen mean and standard deviation; positions decided at
    the close of day ``t`` are applied by QuantLab to the return of day
    ``t + 1`` (its look-ahead barrier). Under QuantLab's ``next_bar_open``
    execution timing, that fill happens at the *open* of day ``t + 1``, not
    at its close: ``overnight_returns`` (close ``t`` -> open ``t + 1``, one
    column per instrument, any date range -- QuantLab reindexes it) lets
    QuantLab split day ``t + 1``'s return into the overnight leg (still at
    the old position) and the intraday leg (at the new one), rather than
    assuming the whole day accrues at a fill that could not really have
    happened before the market reopened. Costs are charged on traded
    notional.
    """
    F = formation_days
    all_spread = quantlab_spread(a, b, pd.Series(f.alpha, index=a.index), pd.Series(f.beta, index=a.index))
    z = ((all_spread.iloc[F:] - f.spread_mean) / f.spread_std).to_numpy()
    positions = trade_rule(z, settings)
    weights = target_weights(positions, a.iloc[F:].to_numpy(), b.iloc[F:].to_numpy(), f.beta)
    held = pd.DataFrame(weights, index=a.index[F:], columns=[a.name, b.name])
    returns = compute_asset_returns(pd.concat({a.name: a, b.name: b}, axis=1).iloc[F - 1 :]).iloc[1:]
    acc = run_accounting(held, returns, model, 1.0, model_weight_drift=True, overnight_returns=overnight_returns[[a.name, b.name]])
    executed = acc.executed_weights.abs().sum(axis=1)
    if float(executed.iloc[-1]) > 1e-12:
        raise RuntimeError("A position is still open on the last trading day.")
    active = executed.to_numpy() > 1e-12
    entries = int(np.sum(active & ~np.concatenate([[False], active[:-1]])))
    return Simulation(
        dates=pd.DatetimeIndex(a.index[F:]),
        gross=acc.gross_returns,
        cost=acc.costs.total,
        net=acc.net_returns,
        executed_gross=executed,
        n_entries=entries,
    )


def oos_stationarity(a: pd.Series, b: pd.Series, formation_days: int, f: Formation) -> tuple[float, float]:
    """Did the stationarity last? ADF p-value of the *trading-window* spread (frozen beta)
    and the ratio of its standard deviation to the formation one."""
    F = formation_days
    a_t, b_t = a.iloc[F:], b.iloc[F:]
    spread_t = quantlab_spread(a_t, b_t, pd.Series(f.alpha, index=a_t.index), pd.Series(f.beta, index=a_t.index))
    adf = adf_test(spread_t)
    return (adf.pvalue if adf is not None else float("nan"), float(spread_t.std(ddof=1) / f.spread_std))


# --------------------------------------------------------------------------- #
# 6. Running the whole experiment
# --------------------------------------------------------------------------- #

RESULT_COLUMNS = (
    "pair_id", "cluster", "fold", "formation_start", "formation_end", "trading_start", "trading_end",
    "beta", "adf_stat", "adf_pvalue", "eg_pvalue", "eligible",
    "oos_adf_pvalue", "sigma_ratio", "n_entries", "gross_return", "net_return", "net_sharpe", "max_drawdown",
)


def _one_fold(
    task: tuple[FormationTestWindow, pd.DataFrame, pd.DataFrame, Sequence[Pair], Settings, bool],
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    import warnings

    warnings.filterwarnings("ignore", message="adfuller currently returns a plain tuple", category=FutureWarning)
    fold, window, overnight_window, pairs, settings, reverse_orientation = task
    model = settings.execution_model()
    F = settings.formation_days
    rows: list[dict[str, Any]] = []
    daily: list[pd.DataFrame] = []
    for pair in pairs:
        # The pair is always LABELLED "pair.a/pair.b" (alphabetical, fixed by
        # build_pairs); which ticker is regressed on which is a separate,
        # arbitrary choice. reverse_orientation swaps it for a robustness
        # check (Section 10): OLS, the residual and the ADF/Engle-Granger
        # tests are not symmetric in the two legs.
        a, b = (window[pair.b], window[pair.a]) if reverse_orientation else (window[pair.a], window[pair.b])
        if a.isna().any() or b.isna().any():
            continue  # never happened here (the panel has no gaps); recorded via the row count check
        f = estimate_formation(a, b, F)
        if f is None:
            continue
        sim = simulate(a, b, F, f, settings, model, overnight_window)
        oos_p, ratio = oos_stationarity(a, b, F, f)
        net_equity = M.equity_from_returns(sim.net)
        traded = sim.n_entries > 0 and sim.net.std(ddof=1) > 0
        rows.append({
            "pair_id": pair.pair_id, "cluster": pair.cluster, "fold": fold.fold,
            "formation_start": window.index[0], "formation_end": window.index[F - 1],
            "trading_start": window.index[F], "trading_end": window.index[-1],
            "beta": f.beta, "adf_stat": f.adf_stat, "adf_pvalue": f.adf_pvalue, "eg_pvalue": f.eg_pvalue,
            "eligible": bool(f.adf_pvalue < ADF_THRESHOLD),
            "oos_adf_pvalue": oos_p, "sigma_ratio": ratio, "n_entries": sim.n_entries,
            "gross_return": M.total_return(M.equity_from_returns(sim.gross)),
            "net_return": M.total_return(net_equity),
            "net_sharpe": M.sharpe_ratio(sim.net, 0.0, TRADING_DAYS_PER_YEAR) if traded else float("nan"),
            "max_drawdown": max_drawdown(net_equity),
        })
        daily.append(pd.DataFrame({
            "fold": fold.fold, "pair_id": pair.pair_id, "date": sim.dates,
            "executed_gross": sim.executed_gross.to_numpy(), "gross": sim.gross.to_numpy(), "cost": sim.cost.to_numpy(),
        }))
    return rows, daily


def run_study(
    prices: pd.DataFrame, overnight_returns: pd.DataFrame, pairs: Sequence[Pair], settings: Settings, *,
    n_workers: int = 1, reverse_orientation: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[FormationTestWindow]]:
    """Evaluate every pair in every fold. Returns (results, daily, folds).

    ``results`` has one row per pair and fold; ``daily`` has one row per pair,
    fold and trading day (gross return, cost, exposure held). Folds come from
    QuantLab's ``formation_test_windows`` (formation immediately followed by a
    non-overlapping test window, Gatev-Goetzmann-Rouwenhorst style) and can be
    evaluated independently, so they are spread over ``n_workers`` processes;
    the output does not depend on the worker count. (Evaluated independently
    is not the same as statistically independent: formation windows overlap
    by half, so consecutive folds partly share the same pairs and data --
    Section 9.1 checks what that means for the statistics.)

    ``reverse_orientation`` regresses ``pair.b`` on ``pair.a`` instead of the other way round for every pair
    (rows are still labelled ``pair.pair_id``, so the two runs line up) --
    a robustness check for the arbitrary alphabetical orientation, since OLS,
    the residual and the ADF/Engle-Granger tests are not symmetric in the two
    legs.
    """
    folds = formation_test_windows(pd.DatetimeIndex(prices.index), settings.formation_days, settings.trading_days)
    tasks = [
        (fold, prices.iloc[fold.formation.start : fold.test.stop], overnight_returns.iloc[fold.formation.start : fold.test.stop], pairs, settings, reverse_orientation)
        for fold in folds
    ]
    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            outputs = list(pool.map(_one_fold, tasks))
    else:
        outputs = [_one_fold(task) for task in tasks]
    results = pd.DataFrame([row for rows, _ in outputs for row in rows], columns=list(RESULT_COLUMNS))
    daily = pd.concat([part for _, parts in outputs for part in parts], ignore_index=True)
    return results, daily, folds


# --------------------------------------------------------------------------- #
# 7. Portfolio and statistics
# --------------------------------------------------------------------------- #


def policy_returns(results: pd.DataFrame, daily: pd.DataFrame, eligible: pd.Series, cost_multiplier: float = 1.0) -> pd.Series:
    """Daily returns of a portfolio that, in each fold, splits capital equally
    across the pairs flagged in ``eligible`` (a boolean Series indexed exactly
    like ``results``, i.e. ``eligible.index.equals(results.index)``).

    Each pair's sleeve then compounds on its own until the end of the window
    (no rebalancing between pairs inside a window); the portfolio return is the
    change of the sum of sleeve equities.
    """
    if not eligible.index.equals(results.index):
        raise ValueError("eligible must have exactly results' index (same labels, same order).")
    chosen = results.loc[eligible.to_numpy(), ["fold", "pair_id"]].assign(keep=True)
    d = daily.merge(chosen, on=["fold", "pair_id"], how="inner")
    d["net"] = d["gross"] - cost_multiplier * d["cost"]
    all_dates = pd.DatetimeIndex(daily["date"].drop_duplicates().sort_values())
    parts = []
    for _, part in d.groupby("fold"):
        equity_per_sleeve = (1.0 + part.pivot(index="date", columns="pair_id", values="net").sort_index()).cumprod()
        equity = equity_per_sleeve.mean(axis=1)
        previous = np.concatenate([[1.0], equity.to_numpy()[:-1]])
        parts.append(pd.Series(equity.to_numpy() / previous - 1.0, index=equity.index))
    return pd.concat(parts).sort_index().reindex(all_dates).fillna(0.0)


def portfolio_metrics(returns: pd.Series) -> dict[str, float]:
    """Annualised Sharpe, volatility, CAGR and maximum drawdown of a daily series."""
    equity = M.equity_from_returns(returns)
    return {
        "sharpe": M.sharpe_ratio(returns, 0.0, TRADING_DAYS_PER_YEAR),
        "annual_volatility": M.annualized_volatility(returns, TRADING_DAYS_PER_YEAR),
        "cagr": M.cagr(equity, TRADING_DAYS_PER_YEAR),
        "max_drawdown": max_drawdown(equity),
    }


def fold_level_test(results: pd.DataFrame, column: str = "net_return") -> dict[str, float]:
    """Fama-MacBeth-style fold-clustered test on (pass - fail) mean ``column``.

    One difference per fold (mean outcome of eligible pairs minus mean
    outcome of the others), then a t-test across folds -- so the folds, not
    the pair-folds, are the independent observations, as all pairs traded in
    the same six months share the same market conditions. This is exactly
    QuantLab's ``panel_inference.fama_macbeth_difference``; the 95 %
    interval is the usual ``mean +/- t_crit * se`` around it.
    """
    r = fama_macbeth_difference(results, outcome=column, treated="eligible", cluster="fold")
    crit = float(stats.t.ppf(0.975, df=r.n_clusters - 1))
    return {
        "mean": r.mean_diff, "se": r.se, "t": r.t_stat, "p_value": r.p_value, "n_folds": r.n_clusters,
        "share_positive": r.share_positive, "ci_low": r.mean_diff - crit * r.se, "ci_high": r.mean_diff + crit * r.se,
    }


def newey_west_test(differences: pd.Series, maxlags: int) -> dict[str, float]:
    """Mean of ``differences`` with a Newey-West (HAC) standard error.

    ``fold_level_test``'s cluster-bootstrap/t-test treats folds as
    exchangeable; it does not correct for dependence BETWEEN folds, and
    consecutive folds' formation windows overlap by half (Section 4), so
    the same pairs partly recur. This is a check on that assumption:
    ``maxlags`` allows the standard error to inflate for serial correlation
    up to that many folds apart, using ``statsmodels``' HAC (Newey-West)
    covariance estimator on a constant-only regression.
    """
    x = differences.dropna().to_numpy()
    # use_t=True: HAC's cov_type otherwise defaults to a normal-distribution
    # p-value/t-statistic, which would not match the Student-t critical value
    # the confidence interval below is built from.
    fit = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags}, use_t=True)
    mean, se = float(fit.params[0]), float(fit.bse[0])
    crit = float(stats.t.ppf(0.975, df=len(x) - 1))
    return {
        "mean": mean, "se": se, "t": float(fit.tvalues[0]), "p_value": float(fit.pvalues[0]),
        "ci_low": mean - crit * se, "ci_high": mean + crit * se, "maxlags": float(maxlags),
    }


def block_bootstrap_ci(differences: pd.Series, block_length: int, n_boot: int = 5000, seed: int = 0) -> dict[str, float]:
    """95 % circular moving-block bootstrap interval for the mean of ``differences``.

    Resamples whole blocks of ``block_length`` *consecutive* folds (with
    wraparound at the ends), not individual folds, so -- unlike an
    i.i.d.-cluster bootstrap -- it does not assume folds are independent of
    their neighbours. The block-bootstrap counterpart of
    :func:`newey_west_test`, checking the same assumption a different way.
    """
    x = differences.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block_length)  # ceil(n / block_length)
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(start, start + block_length) % n for start in starts])[:n]
        means[i] = x[idx].mean()
    # Same finite-sample percentile p-value as QuantLab's
    # paired_cluster_bootstrap_sharpe_difference: twice the smaller tail
    # share of the bootstrap draws crossing zero.
    below, above = int((means <= 0.0).sum()), int((means >= 0.0).sum())
    p_value = min(1.0, 2.0 * (min(below, above) + 1) / (n_boot + 1))
    return {
        "mean": float(x.mean()), "ci_low": float(np.percentile(means, 2.5)), "ci_high": float(np.percentile(means, 97.5)),
        "p_value": p_value, "block_length": float(block_length),
    }


def sharpe_difference_test(returns_a: pd.Series, returns_b: pd.Series, fold_of_date: pd.Series, n_boot: int = 5000, seed: int = 0) -> dict[str, float]:
    """Sharpe(a) - Sharpe(b) with a fold-block bootstrap 95 % interval and p-value.

    QuantLab's ``panel_inference.paired_cluster_bootstrap_sharpe_difference``:
    whole folds are resampled with replacement for both series together, so
    the pairing and the within-fold dependence are both preserved.
    """
    r = paired_cluster_bootstrap_sharpe_difference(returns_a, returns_b, fold_of_date, n_boot=n_boot, seed=seed, periods_per_year=TRADING_DAYS_PER_YEAR)
    return {"estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value_two_sided, "n_folds": r.n_clusters}


# --------------------------------------------------------------------------- #
# 8. Reproducibility metadata
# --------------------------------------------------------------------------- #


def environment_metadata() -> dict[str, Any]:
    """Python version, key package versions and the installed QuantLab commit."""
    versions = {}
    for name in ("quantlab", "numpy", "pandas", "scipy", "statsmodels", "matplotlib"):
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    commit = None
    try:
        text = importlib_metadata.distribution("quantlab").read_text("direct_url.json")
        if text:
            commit = (json.loads(text).get("vcs_info") or {}).get("commit_id")
    except importlib_metadata.PackageNotFoundError:
        pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions, "quantlab_commit": commit}


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON, converting NaN/inf to null and NumPy/pandas objects to plain Python."""

    def clean(v: Any) -> Any:
        if isinstance(v, Mapping):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray, pd.Index)):
            return [clean(x) for x in list(v)]
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, (pd.Timestamp, date)):
            return v.isoformat()
        return v if v is None or isinstance(v, str) else str(v)

    Path(path).write_text(json.dumps(clean(payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
