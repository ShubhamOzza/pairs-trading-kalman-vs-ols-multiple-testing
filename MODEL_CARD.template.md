# Strategy card: cointegration-screened pairs, rolling OLS against Kalman hedge ratios

<!-- MODEL_CARD.md is generated from MODEL_CARD.template.md by tools/render.py. -->

Every six months, the {{results.data.n_pairs}} pairs of {{results.data.n_tickers}} US banks are tested for cointegration on the
past 12 months (Engle-Granger, both orderings). Selected pairs are traded for the next 6 months: open when the spread's
z-score passes {{config.trading.entry_z}}, close when it crosses {{config.trading.exit_z}}, with the hedge ratio from a
{{config.trading.ols_window}}-day rolling regression or from a Kalman filter.

## Intended use

Studying how much cointegration screening and the choice of hedge ratio matter in pairs trading, and how
multiple-testing control changes what a screen selects.

## Out of scope

Live trading. The sample has survivorship bias, costs are a flat {{config.trading.cost_bps}} bp per leg with no borrow
fees, and the only portfolio with a significant mean earned it almost entirely in 2007-2009. It is not an investment
recommendation.

## Data

Daily adjusted closes from yfinance, {{results.data.first}} to {{results.data.last}}.

## Evaluation

All pass bars were fixed in config.yaml before any price was downloaded. {{results.n_pass}} of {{results.n_claims}} claims
hold. Sharpe ratios after costs: rolling OLS on screened pairs {{results.portfolio.ols_raw.sharpe:.2f}}, registered Kalman
{{results.portfolio.kalman_raw.sharpe:.2f}}, fitted Kalman (post hoc) {{results.portfolio.kalman_mle_raw.sharpe:.2f}}.

## Limitations

The Kalman results depend on the noise settings: the registered ones make the rule trade rarely, the fitted ones make it
trade too often for its costs. Bank pairs share one large common factor, so many pairs pass together in market-wide
moves.
