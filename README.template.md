# Is a smarter hedge ratio worth it in pairs trading? Kalman filter against rolling OLS on 91 bank pairs

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

An independent project for my portfolio. The idea came from a set of quant project posts, one trading pairs with a
Kalman-filter hedge ratio and one screening 91 pairs for cointegration; no code was taken from either.

I took {{results.data.n_tickers}} large US banks ({{results.data.n_pairs}} pairs) and ran rolling windows in the style of
Gatev, Goetzmann and Rouwenhorst (2006): 12 months to choose pairs with an Engle-Granger test, the next 6 months to trade
them, {{results.data.n_windows}} windows trading from {{results.data.first_trade}} to {{results.data.last_trade}}. Every pair
was traded two ways, with a 60-day rolling OLS hedge ratio and with a Kalman filter, and selection was run raw and with
Bonferroni, Holm and Benjamini-Hochberg control. Costs are 10 bp per leg at each entry and exit.

Start with the notebook: [`notebooks/Kalman_Pairs.ipynb`](notebooks/Kalman_Pairs.ipynb). Every number here and there is
read from `reports/results.json`; the tests fail if either document falls out of date.

## Results in one table

{{results.n_pass}} of {{results.n_claims}} pre-registered claims hold.

{{table:claims}}

## Selection under multiple-testing control

{{table:screen}}

## Portfolios, net of costs

{{table:portfolio}}

## How each rule trades

{{table:trading}}

## Post hoc: the registered trading claims with a fitted Kalman filter

{{table:post_hoc}}

## What held and what did not

- The screen finds more cointegrated pairs than chance: {{results.screen.share_raw:.1%}} of
  {{results.prose.n_pair_windows}} pair-windows pass at 5%. Benjamini-Hochberg keeps {{results.screen.total.bh}} of
  {{results.screen.total.none}}, {{results.prose.bh_peak}} of them in one window, and selects nothing in
  {{results.screen.windows_zero.bh}} of {{results.data.n_windows}} windows.
- Selected pairs pass again in the next 12 months {{results.persistence.next_disjoint.selected_rate:.1%}} of the time against
  {{results.persistence.next_disjoint.unselected_rate:.1%}} for the rest, and earn more than unselected pairs traded the same way.
- The Kalman hedge ratio is the better hedge: lower hedged-return volatility in {{results.hedge_sd.share_kalman_lower:.0%}}
  of pair-windows. It is not the better trading rule (Wilcoxon p = {{results.claims.c4_kalman_beats_ols.p:.2f}}, the one
  failed claim).
- My registered Kalman noise settings were badly calibrated: the median z-score standard deviation is
  {{results.post_hoc.z_sd_median.kalman:.2f}}, so the rule traded in only {{results.trading.kalman.pw_traded_selected}} of
  {{results.prose.n_selected}} selected pair-windows and earned {{results.portfolio_split.kalman_raw.pnl_share_to_2009:.0%}} of its
  return by 2009. Its Sharpe ratio of {{results.portfolio.kalman_raw.sharpe:.2f}} passes claims 5 and 7 for that reason.
- Post hoc, with the noise fitted by maximum likelihood, the filter trades often and costs take almost everything:
  Sharpe {{results.gross_sharpe_raw.kalman_mle:.2f}} before costs, {{results.portfolio.kalman_mle_raw.sharpe:.2f}} after.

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
PYTHONPATH=src python -m pairs.run_all     # about {{results.runtime_s:.0f}} seconds once prices are cached
python tools/render.py                     # README.md, MODEL_CARD.md and docs/index.html
python tools/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest -q
```

## Data

Daily adjusted closes from yfinance, {{results.data.first}} to {{results.data.last}}, downloaded on first run into `data/`
and not committed.

## Limitations

- Survivorship bias: every bank in the sample still trades. Lehman Brothers, Wachovia, Washington Mutual and National
  City are missing.
- One industry, so the 91 tests share a common factor; the binomial test in claim 1 treats them as independent.
- A flat cost per trade and no short-borrow fees.

Project page: https://shubhamozza.github.io/pairs-trading-kalman-vs-ols-multiple-testing/. Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/.
