# Is a smarter hedge ratio worth it in pairs trading? Kalman filter against rolling OLS on 91 bank pairs

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

An independent project for my portfolio. The idea came from a set of quant project posts, one trading pairs with a
Kalman-filter hedge ratio and one screening 91 pairs for cointegration; no code was taken from either.

I took 14 large US banks (91 pairs) and ran rolling windows in the style of
Gatev, Goetzmann and Rouwenhorst (2006): 12 months to choose pairs with an Engle-Granger test, the next 6 months to trade
them, 38 windows trading from 2007-01 to 2025-12. Every pair
was traded two ways, with a 60-day rolling OLS hedge ratio and with a Kalman filter, and selection was run raw and with
Bonferroni, Holm and Benjamini-Hochberg control. Costs are 10 bp per leg at each entry and exit.

Start with the notebook: [`notebooks/Kalman_Pairs.ipynb`](notebooks/Kalman_Pairs.ipynb). Every number here and there is
read from `reports/results.json`; the tests fail if either document falls out of date.

## Results in one table

6 of 7 pre-registered claims hold.

| Claim | Value | Result |
|---|---|---|
| More pair-windows pass at 5% than chance allows (binomial p below 0.01) | 0.101 (p = 3.6e-34) | pass |
| Benjamini-Hochberg keeps fewer than half of the raw selections | 0.166 | pass |
| Selected pairs are cointegrated again in the next 12 months more often (p below 0.05) | 0.0647 (p = 9.3e-05) | pass |
| Kalman Sharpe above rolling OLS on the selected pair-windows (Wilcoxon p below 0.05) | 0.101 (p = 0.28) | fail |
| Kalman portfolio of selected pairs has a Sharpe above 0 after costs | 0.745 | pass |
| Selected pairs earn more than unselected pairs (permutation p below 0.05) | 0.0131 (p = 0.0065) | pass |
| At least one of four variants has a positive mean after Holm (p below 0.05) | 0.0047 | pass |

## Selection under multiple-testing control

| Correction | Pair-windows selected | Mean per window | Windows with none | Most in one window |
|---|---|---|---|---|
| None (raw 5%) | 349 | 9.18 | 0 | 58 |
| Bonferroni | 18 | 0.47 | 29 | 7 |
| Holm | 19 | 0.50 | 29 | 8 |
| Benjamini-Hochberg | 58 | 1.53 | 29 | 44 |

## Portfolios, net of costs

| Portfolio | Return | Vol | Sharpe | HAC t | Max drawdown | Sharpe 2007-09 | Sharpe 2010-25 |
|---|---|---|---|---|---|---|---|
| Rolling OLS, all 91 pairs | 0.4% | 7.0% | 0.05 | 0.25 | -28.0% | 0.49 | -0.24 |
| Rolling OLS, raw 5% screen | 2.8% | 8.7% | 0.32 | 1.49 | -22.2% | 0.48 | 0.34 |
| Rolling OLS, BH screen | -0.1% | 5.2% | -0.02 | -0.15 | -20.7% | 0.35 | -0.26 |
| Kalman (registered), all 91 pairs | 1.7% | 3.1% | 0.54 | 2.30 | -3.8% | 1.29 | 0.47 |
| Kalman (registered), raw 5% screen | 2.7% | 3.6% | 0.74 | 3.04 | -5.3% | 1.75 | 0.54 |
| Kalman (registered), BH screen | 0.1% | 0.7% | 0.21 | 0.89 | -1.5% | -0.26 | 0.34 |
| Kalman (fitted, post hoc), all 91 pairs | -1.9% | 4.9% | -0.39 | -2.10 | -32.5% | -0.45 | -0.70 |
| Kalman (fitted, post hoc), raw 5% screen | 0.0% | 5.8% | 0.01 | 0.04 | -20.3% | 0.16 | -0.16 |
| Kalman (fitted, post hoc), BH screen | -0.3% | 3.0% | -0.09 | -0.48 | -20.1% | 0.27 | -0.30 |

## How each rule trades

| Method | Trades per pair-window | Days per trade | Share of days in a trade | Median z-score sd | Gross Sharpe, screened |
|---|---|---|---|---|---|
| Rolling OLS | 3.23 | 19.7 | 50.7% | 1.32 | 0.48 |
| Kalman, registered noise | 0.11 | 5.9 | 0.5% | 0.18 | 0.77 |
| Kalman, fitted noise (post hoc) | 5.78 | 2.5 | 11.3% | 0.91 | 0.42 |

## Post hoc: the registered trading claims with a fitted Kalman filter

| Claim, rerun with the fitted Kalman | Value | Result |
|---|---|---|
| Kalman Sharpe above rolling OLS on the selected pair-windows (Wilcoxon p below 0.05) | 0.00678 (p = 0.93) | fail |
| Kalman portfolio of selected pairs has a Sharpe above 0 after costs | 0.00847 | pass |
| Selected pairs earn more than unselected pairs (permutation p below 0.05) | 0.00955 (p = 0.0015) | pass |
| At least one of four variants has a positive mean after Holm (p below 0.05) | 0.274 | fail |

## What held and what did not

- The screen finds more cointegrated pairs than chance: 10.1% of
  3458 pair-windows pass at 5%. Benjamini-Hochberg keeps 58 of
  349, 44 of them in one window, and selects nothing in
  29 of 38 windows.
- Selected pairs pass again in the next 12 months 15.8% of the time against
  9.4% for the rest, and earn more than unselected pairs traded the same way.
- The Kalman hedge ratio is the better hedge: lower hedged-return volatility in 91%
  of pair-windows. It is not the better trading rule (Wilcoxon p = 0.28, the one
  failed claim).
- My registered Kalman noise settings were badly calibrated: the median z-score standard deviation is
  0.18, so the rule traded in only 34 of
  349 selected pair-windows and earned 93% of its
  return by 2009. Its Sharpe ratio of 0.74 passes claims 5 and 7 for that reason.
- Post hoc, with the noise fitted by maximum likelihood, the filter trades often and costs take almost everything:
  Sharpe 0.42 before costs, 0.01 after.

## Changes after pre-registration

Yahoo no longer serves BK, so Bank of New York Mellon is BNY. The fitted-noise Kalman filter is post hoc and scores no
registered claim. Claim 3's "next window" is read as the next 12 months that do not overlap; see `HISTORY.md`.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/Kalman_Pairs.ipynb` | the write-up, executed, every step explained |
| `src/pairs/` | prices (`data.py`), windows and screening (`screen.py`), hedge ratios (`hedge.py`), trading (`backtest.py`), figures, runner |
| `config.yaml` | every setting, committed before any price was downloaded, plus the labelled post hoc block |
| `paper/targets.json` | the null benchmarks the claims are tested against |
| `reports/results.json` | every result |
| `figures/` | the six figures |
| `docs/proposal.md`, `docs/index.html` | the plan written first; the project page |
| `HISTORY.md`, `MODEL_CARD.md` | research log; what the strategy is for and not for |
| `tests/` | look-ahead checks on both hedge methods, the trading rule, the windows, stored results, sync tests |

## How to run it

```
pip install -r requirements.txt
PYTHONPATH=src python -m pairs.run_all     # about 137 seconds once prices are cached
python tools/render.py                     # README.md, MODEL_CARD.md and docs/index.html
python tools/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest -q
```

## Data

Daily adjusted closes from yfinance, 2005-01-03 to 2025-12-30, downloaded on first run into `data/`
and not committed.

## Limitations

- Survivorship bias: every bank in the sample still trades. Lehman Brothers, Wachovia, Washington Mutual and National
  City are missing.
- One industry, so the 91 tests share a common factor; the binomial test in claim 1 treats them as independent.
- A flat cost per trade and no short-borrow fees.

Project page: https://shubhamozza.github.io/pairs-trading-kalman-vs-ols-multiple-testing/. Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/.
