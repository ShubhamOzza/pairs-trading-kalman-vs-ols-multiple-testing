# Proposal: is a smarter hedge ratio worth it in pairs trading?

Written before downloading any price.

## Question

Pairs trading bets that two related stocks drift back together. Two choices decide whether it works: which pairs to
trade, and how to set the hedge ratio between them. The usual screen is a cointegration test on each pair, but testing
91 pairs at 5% will flag four or five by chance alone. The usual hedge ratio is a rolling OLS regression; a Kalman
filter updates it every day instead, and is often presented as the better tool. I want to measure both questions on
real data, out of sample, net of costs.

## Design

- 14 large US banks, 91 pairs, daily adjusted closes 2005-2025.
- Rolling windows as in Gatev, Goetzmann and Rouwenhorst (2006): 12 months to select pairs, the next 6 months to trade,
  stepping 6 months.
- Selection: Engle-Granger test on log prices, raw 5%, and with Bonferroni, Holm and Benjamini-Hochberg control within
  each window.
- Trading: enter at |z| above 2, exit when z crosses zero, 10 basis points per leg. Hedge ratio and z from a 60-day
  rolling OLS, or from a Kalman filter on a random-walk intercept and slope.
- Tests: whether selection beats chance, whether selected pairs stay cointegrated, Kalman against OLS on the same
  pair-windows, selected against unselected pairs, and a Holm correction across the four strategy variants.

## Known weaknesses

- Survivorship: all 14 banks exist in 2025. Banks that failed or were taken over in 2008 (Lehman, Wachovia, Washington
  Mutual) are not in the sample, which flatters any strategy that holds through the crisis.
- Same-industry stocks share one big factor, so the 91 tests are not independent; BH stays valid under positive
  dependence, Bonferroni and Holm under any.
- yfinance adjusted closes, no borrowing costs for the short leg.

## Pass bars

All fixed in config.yaml before any price was downloaded.
