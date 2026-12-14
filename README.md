> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# quant-research-notebooks

[![CI](https://github.com/sefaav/quant-research-notebooks/actions/workflows/ci.yml/badge.svg)](https://github.com/sefaav/quant-research-notebooks/actions/workflows/ci.yml)

Reproducible quantitative-finance research studies, written up as short empirical research notes.
Each study lives in its own self-contained folder containing an executed Jupyter notebook (which you can read directly on GitHub — no installation required), a brief README, the figures the notebook generated, and machine-readable results.

The studies build on [QuantLab](https://github.com/sefaav/QuantLab), a research and backtesting platform that provides a data pipeline, execution costs, look-ahead-safe accounting, risk metrics, and validation and inference tools. Wherever QuantLab already supplies a component, the notebooks reuse it, keeping only the experiment-specific logic local.

> This material is for research and education only. It is not investment advice, and historical results do not predict future performance.

## Studies

| Study | Question | Method | Main finding | Links |
| --- | --- | --- | --- | --- |
| Pairs trading & stationarity | Does ADF filtering actually improve pairs-trading performance out-of-sample? | 92 within-group ETF pairs, 34 walk-forward folds with non-overlapping trading windows (2008–2026), one ADF filter (p < 0.05) vs. no filter applied to one fixed trading rule through QuantLab's `next_bar_open` accounting, a rule-free, fold-clustered test of OOS stationarity persistence, fold-clustered Fama–MacBeth and paired-Sharpe inference cross-checked with a Newey–West test, a block bootstrap and a two-way clustered regression (`quantlab.validation.panel_inference`), portfolio-level comparison and seven robustness checks (including the Engle–Granger cointegration test as the filter instead of the residual ADF one) | No detectable OOS benefit from ADF filtering; mean return difference −0.25 pp per window (p = 0.23), with robustness checks reaching the same qualitative conclusion. | [`study.ipynb`](pairs_trading_stationarity/study.ipynb) · [README](pairs_trading_stationarity/README.md) |

## Repository layout

```text
quant-research-notebooks/
├── README.md
├── LICENSE                             # MIT
├── requirements.txt                    # loose dependency spec (QuantLab pinned to a commit)
├── requirements.lock.txt               # exact versions used for the committed results (Python 3.13.7)
├── pytest.ini                          # test discovery and warning filters
├── .github/workflows/ci.yml            # unit tests + notebook/artefact consistency checks
├── scripts/check_artefacts.py          # the artefact consistency check run by CI
├── .gitignore
└── pairs_trading_stationarity/
    ├── study.ipynb                     # the research note (executed, outputs included)
    ├── README.md                       # standalone summary of the study
    ├── study_lib.py                    # experiment-specific helpers (imports QuantLab)
    ├── test_study_lib.py               # unit tests for the helpers
    ├── data/cache/                     # QuantLab Parquet snapshot of the price data used
    ├── figures/                        # figures produced by the notebook
    └── results/                        # CSV/Parquet/JSON results and experiment metadata
```

## Reproducing a study

```bash
git clone https://github.com/sefaav/quant-research-notebooks.git
cd quant-research-notebooks
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt                # exact versions used for the committed results
python -m pytest -q pairs_trading_stationarity
jupyter nbconvert --to notebook --execute --inplace pairs_trading_stationarity/study.ipynb
```

`requirements.lock.txt` pins every package to the version used for the committed results (Python
3.13.7; platform-specific packages carry environment markers; no hashes) and pins QuantLab to a commit;
`requirements.txt` is the loose specification. The price data snapshot is committed, so a rerun is
offline and deterministic; `results/metadata.json` records the data hash, parameters, seed, the
installed QuantLab commit (read from the package's PEP 610 metadata), Python and dependency versions.

## Author

[sefaav](https://github.com/sefaav) — see also [QuantLab](https://github.com/sefaav/QuantLab).

## License

MIT.


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
