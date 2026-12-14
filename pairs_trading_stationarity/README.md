# Does ADF filtering actually improve pairs-trading performance out-of-sample?

*A walk-forward experiment on 92 economically related ETF pairs, 2008–2026.* The research note is
[`study.ipynb`](study.ipynb).

## Question

Pairs traders often keep only the pairs whose formation-window spread rejects a unit root in an Augmented
Dickey–Fuller (ADF) test. That test describes the *past* window. Do the pairs that pass it perform better in
the *next* window than the pairs that fail it, once both are traded with the same rule, costs and capital?

## Design in one paragraph

25 liquid US ETFs in three economic groups (sectors, developed-market countries, bonds) give 92 within-group
candidate pairs, labelled alphabetically (Section 10 checks that this arbitrary choice does not
drive the result). The 2008–2026 daily history is cut into 34 folds: 252 days of formation followed by 126 days of
trading, trading windows never overlapping (formation windows do overlap, by half; Section 9.1 checks what that
means for the statistics). In each fold the OLS hedge ratio, the spread mean and standard deviation and the ADF
p-value are estimated on the formation rows and frozen; a pair is *eligible* if its p-value is below 5 %. The same
z-score rule (enter |z| > 2, exit |z| < 0.5, stop |z| > 4, forced close at the end of the window) is then applied to
every pair on the trading rows through QuantLab's accounting engine, which fills a decision at the *open* of the
following session (`next_bar_open`) rather than assuming an instant fill, and charges 2 bps commission + half of a
3 bps spread + 2 bps slippage on the capital turned over each time a position opens or closes (11 bps of
capital for one full round trip: 5.5 bps to open, 5.5 bps to close). The outcome is the net return
of each pair-fold; the primary test is one difference per fold (eligible minus ineligible mean return), reported
with QuantLab's fold-clustered Fama–MacBeth test and a fold-block bootstrap for the difference in portfolio Sharpe
ratio, and rechecked with a Newey–West test, a block bootstrap and a two-way clustered regression that relax the
"folds are independent" assumption.

## What is reused from QuantLab

Data pipeline and cache, walk-forward formation/test windows (`validation.splits.formation_test_windows`), OLS
hedge ratio, spread, ADF and Engle–Granger tests, the cost model and `next_bar_open` accounting engine,
fold-clustered inference (`validation.panel_inference`: Fama–MacBeth, paired cluster-bootstrap Sharpe difference,
two-way clustered regression) and risk metrics. `study_lib.py` (592 lines, including docstrings) adds only the
experiment: frozen formation estimates, the trading rule, the portfolio rule, a Newey–West/block-bootstrap check on
the fold-level test (`statsmodels`), and wiring the results into QuantLab's inference functions. It is unit-tested
in `test_study_lib.py`.

## Findings

**No benefit of the ADF filter could be detected in this experiment.** All numbers come from `results/` and the
notebook.

* **Selection.** 631 of 3,128 pair-folds (20.2 %) pass the 5 % filter; the share varies from fold to fold. Passing
  pairs trade more often (2.84 vs 1.89 entries per window) and therefore pay more in costs, and have a hedge ratio
  of the wrong sign slightly less often (6.7 % vs 8.8 %).
* **Out-of-sample performance.** Mean net return per window: −0.61 % for passing pairs vs −0.31 % for failing pairs
  (medians −0.29 % vs 0.00 %); share of positive windows 37.2 % vs 36.6 %; the drawdown and Sharpe distributions
  overlap heavily. Every group loses money on average: the fixed rule has no edge on these pairs over 2009–2026.
* **Statistical test (Fama–MacBeth across the 34 folds).** Mean difference −0.25 pp, standard error 0.20 pp,
  t = −1.22, p = 0.23, 95 % interval −0.66 to +0.17 pp; passing pairs better in 16 of 34 folds. Under this test's
  own assumptions, a benefit larger than about +0.17 pp per window is outside the conventional interval.
* **Is that test itself trustworthy?** Formation windows overlap, so the 34 folds are not fully independent. A
  Newey–West test and a block bootstrap (blocks of 3 folds) agree closely with the primary result (p = 0.24 and 0.23);
  a two-way clustered regression on the 3,128 pair-fold observations (clustered by fold and by pair) agrees in
  sign but gives a somewhat larger, still non-significant estimate (−0.37 pp, p = 0.10).
* **Does stationarity last?** A fold-clustered test finds no significant difference in trading-window ADF rejection
  rates (8.1 % of passing pair-folds vs 7.2 % of failing ones; mean difference +1.3 pp, 95 % CI −2.1 to +4.7,
  p = 0.44): the formation ranking does not predict which pairs reject a unit root out of sample. The *scale* of
  the spread does differ significantly: passing pairs' spreads widen afterwards (median σ_OOS/σ_F = 1.20 vs 0.86 for
  failing pairs; fold-clustered mean difference +0.46, 95 % CI +0.35 to +0.57, p < 0.0001), a pattern consistent with
  a selection effect on unusually calm formation windows.
* **Portfolios.** Trading only passing pairs (≈ 19 per window) gives a Sharpe ratio of −0.61 against −0.47 for
  trading all 92 pairs; difference −0.14, 95 % fold-bootstrap interval −0.52 to +0.26, filtered portfolio better in
  16 of 34 folds.
* **Robustness (seven variants).** Formation 126 / 504 days, costs 0× / 2×, reversed pair orientation ($B$ regressed
  on $A$ instead), positive hedge ratio only, Engle–Granger p-value as the filter: every interval contains zero.
  Reversing the orientation moves the point estimate (−0.13 pp vs −0.25 pp at baseline; the portfolio ΔSharpe even
  changes sign) without producing a detectable benefit either way. The only positive point estimate (formation 126
  days, +0.24 pp) comes with the weakest unfiltered portfolio of all (Sharpe −0.82) and an interval from −0.38 to
  +0.85.

Figures: [selection](figures/fig1_selection.png) · [performance by group](figures/fig2_performance_by_group.png) ·
[persistence](figures/fig3_persistence.png) · [portfolios](figures/fig4_portfolios.png) ·
[per-fold differences](figures/fig5_per_fold_differences.png).

## Files

| File | Content |
| --- | --- |
| `study.ipynb` | the research note (executed, outputs included) |
| `study_lib.py` | the experiment code (imports QuantLab) |
| `test_study_lib.py` | unit tests (`pytest -q pairs_trading_stationarity`) |
| `data/cache/` | the committed Parquet price snapshot |
| `results/` | one row per pair-fold, daily returns, tables, `metadata.json` |
| `figures/` | the five figures shown in the notebook |

Runtime is about six minutes on an eight-core machine (most of it the four walk-forward runs behind Sections 7
and 10; a rerun from the committed cache does not need to re-download any prices).

## References

Engle & Granger (1987); Chan (2013); Gatev, Goetzmann & Rouwenhorst (2006) for the formation/trading design;
the statsmodels documentation of `adfuller` and `coint`.
