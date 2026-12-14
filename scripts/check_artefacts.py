# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Consistency checks for the committed study artefacts (used by CI).

Checks that the executed notebook is valid and error-free, that every figure
it saves exists and is embedded with alt text, and that the machine-readable
results agree with each other: pair-fold net returns recompose from the daily
Parquet file, every pair-fold ends its trading window flat, no return is
earned before a decision could have been made, and the recorded QuantLab
commit matches the lock file.

It does not re-execute the notebook (that takes a few minutes and is done
locally).
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "pairs_trading_stationarity"


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    sys.exit(1)


def check_notebook() -> list[str]:
    """Validate structure and return the list of figure names the notebook saves."""
    nb = nbformat.read(STUDY / "study.ipynb", as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    counts = [c.get("execution_count") for c in code_cells]
    if any(n is None for n in counts) or counts != sorted(counts):
        fail("notebook is not fully executed in order")
    for cell in code_cells:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                fail(f"notebook contains an error output: {output.get('ename')}")
    if any("{{" in c.source for c in nb.cells):
        fail("notebook contains unfilled placeholders")
    source = "\n".join(c.source for c in code_cells)
    markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    names = re.findall(r'save_fig\(fig, "([^"]+)"\)', source)
    for name in names:
        if not (STUDY / "figures" / f"{name}.png").exists():
            fail(f"missing figure {name}.png")
        if f"](figures/{name}.png)" not in markdown:
            fail(f"figure {name} is not embedded with alt text in a Markdown cell")
    return names


def check_results() -> None:
    results_dir = STUDY / "results"
    meta = json.loads((results_dir / "metadata.json").read_text(encoding="utf-8"))
    results = pd.read_csv(results_dir / "pair_fold_results.csv", parse_dates=["formation_start", "formation_end", "trading_start", "trading_end"])
    daily = pd.read_parquet(results_dir / "pair_fold_daily_returns.parquet")

    if len(results) != meta["pair_fold_observations"]:
        fail("pair_fold_results.csv and metadata.json disagree on the observation count")
    if results.duplicated(["pair_id", "fold"]).any():
        fail("duplicated pair/fold rows")
    if results["fold"].nunique() != meta["folds"]:
        fail("fold count mismatch")
    if (results["formation_end"] >= results["trading_start"]).any():
        fail("a pair-fold's formation window overlaps its trading window")
    if not (results["net_return"] <= results["gross_return"] + 1e-9).all():
        fail("a pair-fold's net return exceeds its gross return (costs cannot be negative)")

    # Every pair-fold ends its trading window flat, and nothing is held or earned
    # before the first day a decision could have been executed.
    daily_sorted = daily.sort_values("date")
    last = daily_sorted.groupby(["fold", "pair_id"]).tail(1)
    first = daily_sorted.groupby(["fold", "pair_id"]).head(1)
    if (last["executed_gross"] > 1e-12).any():
        fail("a pair-fold still holds a position on the last trading day")
    if (first["executed_gross"] > 1e-12).any() or (first["gross"] != 0).any():
        fail("exposure or return on the first trading day (no decision could have been executed yet)")

    # Pair-fold net returns recompose from the daily file.
    recomposed = (1.0 + daily["gross"] - daily["cost"]).groupby([daily["fold"], daily["pair_id"]]).prod() - 1.0
    stored = results.set_index(["fold", "pair_id"])["net_return"]
    error = float((recomposed.reindex(stored.index) - stored).abs().max())
    if not error < 1e-9:
        fail(f"pair-fold net returns do not recompose from the daily file (max error {error:.2e})")

    # The policy portfolios recompose with the library's own rule.
    sys.path.insert(0, str(STUDY))
    import study_lib as sl  # type: ignore[import-not-found]  # noqa: E402

    stored_port = pd.read_csv(results_dir / "portfolio_daily_returns.csv", index_col=0, parse_dates=True)
    for column, eligible in (
        ("no filter (all candidates)", results["eligible"] | True),
        ("ADF filter (p < 0.05)", results["eligible"]),
    ):
        recomputed = sl.policy_returns(results, daily, eligible)
        error = float((recomputed.to_numpy() - stored_port[column].to_numpy()).__abs__().max())
        if not error < 1e-9:
            fail(f"policy portfolio {column!r} does not recompose (max error {error:.2e})")

    # p-values and intervals are well-formed.
    inference = json.loads((results_dir / "inference.json").read_text(encoding="utf-8"))
    pair_level, portfolio_level = inference["pair_level"], inference["portfolio_level"]
    if not (0.0 <= pair_level["p_value"] <= 1.0):
        fail("inference.json: pair-level p-value outside [0, 1]")
    if not (pair_level["ci_low"] <= pair_level["mean"] <= pair_level["ci_high"]):
        fail("inference.json: pair-level estimate outside its 95 % interval")
    if not (0.0 <= portfolio_level["p_value"] <= 1.0):
        fail("inference.json: portfolio-level p-value outside [0, 1]")
    # A percentile bootstrap CI (paired_cluster_bootstrap_sharpe_difference)
    # does not mathematically guarantee that the observed estimate falls
    # inside it, unlike the t/z-based CIs checked elsewhere here -- so this
    # only checks well-formedness (finite, non-inverted), not containment.
    if not all(math.isfinite(portfolio_level[k]) for k in ("estimate", "ci_low", "ci_high")):
        fail("inference.json: portfolio-level estimate/CI is not finite")
    if not portfolio_level["ci_low"] <= portfolio_level["ci_high"]:
        fail("inference.json: portfolio-level CI is inverted (ci_low > ci_high)")
    robust = pd.read_csv(results_dir / "robustness.csv")
    if not ((robust["CI low"] <= robust["mean diff (pp)"]) & (robust["mean diff (pp)"] <= robust["CI high"])).all():
        fail("robustness.csv: estimate outside its interval")
    if not robust["p-value"].between(0.0, 1.0).all():
        fail("robustness.csv: p-value outside [0, 1]")
    if len(robust) != 8:  # 1 baseline + 7 variants
        fail(f"robustness.csv: expected 8 rows (baseline + 7 variants), found {len(robust)}")

    # The three dependence-robustness checks (Section 9.1) and the two
    # persistence tests (Section 8.3) are each well-formed the same way,
    # except the block bootstrap row: like the portfolio-level Sharpe CI
    # above, it is a percentile bootstrap interval, so only its
    # well-formedness (not containment of the estimate) is checked.
    dependence = pd.read_csv(results_dir / "dependence_robustness.csv", index_col=0)
    is_percentile_bootstrap = dependence.index == "Block bootstrap (blocks of 3 folds)"
    analytic = dependence.loc[~is_percentile_bootstrap]
    if not ((analytic["CI low (pp)"] <= analytic["estimate (pp)"]) & (analytic["estimate (pp)"] <= analytic["CI high (pp)"])).all():
        fail("dependence_robustness.csv: estimate outside its interval")
    percentile = dependence.loc[is_percentile_bootstrap]
    if not (percentile["CI low (pp)"] <= percentile["CI high (pp)"]).all():
        fail("dependence_robustness.csv: block-bootstrap CI is inverted (ci_low > ci_high)")
    if not dependence["p-value"].between(0.0, 1.0).all():
        fail("dependence_robustness.csv: p-value outside [0, 1]")
    persistence_tests = pd.read_csv(results_dir / "persistence_tests.csv")
    if not ((persistence_tests["CI low"] <= persistence_tests["mean (pass − fail)"]) & (persistence_tests["mean (pass − fail)"] <= persistence_tests["CI high"])).all():
        fail("persistence_tests.csv: estimate outside its interval")
    if not persistence_tests["p-value"].between(0.0, 1.0).all():
        fail("persistence_tests.csv: p-value outside [0, 1]")

    # Recorded QuantLab commit matches the lock file.
    lock = (ROOT / "requirements.lock.txt").read_text(encoding="utf-8")
    commit = meta["environment"]["quantlab_commit"]
    if not commit or f"QuantLab.git@{commit}" not in lock:
        fail("QuantLab commit in metadata.json does not match requirements.lock.txt")
    print(
        f"OK: {len(results)} pair-folds, {meta['folds']} folds, {len(daily)} daily rows; returns and portfolios "
        f"recompose; pair-folds flat at window end; QuantLab {commit[:10]} matches the lock file"
    )


def main() -> None:
    check_notebook()
    check_results()


if __name__ == "__main__":
    main()
