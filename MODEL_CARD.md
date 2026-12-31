# Strategy card: cointegration-screened pairs, rolling OLS against Kalman hedge ratios

<!-- MODEL_CARD.md is generated from MODEL_CARD.template.md by tools/render.py. -->

Every six months, the 91 pairs of 14 US banks are tested for cointegration on the
past 12 months (Engle-Granger, both orderings). Selected pairs are traded for the next 6 months: open when the spread's
z-score passes 2, close when it crosses 0, with the hedge ratio from a
60-day rolling regression or from a Kalman filter.

## Intended use

Studying how much cointegration screening and the choice of hedge ratio matter in pairs trading, and how
multiple-testing control changes what a screen selects.

## Out of scope

Live trading. The sample has survivorship bias, costs are a flat 10 bp per leg with no borrow
fees, and the only portfolio with a significant mean earned it almost entirely in 2007-2009. It is not an investment
recommendation.

## Data

Daily adjusted closes from yfinance, 2005-01-03 to 2025-12-30.

## Evaluation

All pass bars were fixed in config.yaml before any price was downloaded. 6 of 7 claims
hold. Sharpe ratios after costs: rolling OLS on screened pairs 0.32, registered Kalman
0.74, fitted Kalman (post hoc) 0.01.

## Limitations

The Kalman results depend on the noise settings: the registered ones make the rule trade rarely, the fitted ones make it
trade too often for its costs. Bank pairs share one large common factor, so many pairs pass together in market-wide
moves.
