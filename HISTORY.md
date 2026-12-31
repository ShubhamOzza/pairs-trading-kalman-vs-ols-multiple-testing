# Research log

One entry per commit, mistakes included.

## 1. Pre-registration (config.yaml and the proposal)

Wrote docs/proposal.md and config.yaml before downloading any price. This is an independent project, so there is no
paper table to match; paper/targets.json records the null benchmarks the claims are tested against. The bank list was
chosen as the largest US banks with listed shares over the whole period, which builds in survivorship bias; the
proposal says so.

## 2. Data, code and the first results

Downloaded daily adjusted closes from yfinance for 2005 to 2025. Yahoo no longer serves the registered symbol BK for
Bank of New York Mellon, so I used BNY, the same company under its current symbol. That is the only change to the
data list.

Ran the registered design: 38 formation windows, 91 Engle-Granger tests in each, both hedge methods in every trading
window. Six of the seven registered claims pass. Kalman against rolling OLS (claim 4) fails.

One rule needed a reading. Claim 3 says "cointegrated in the next window". Formation windows overlap by six months, so
the next formation window shares half its data with the one that picked the pair. I scored the claim on the next 12
months that do not overlap (window i+2) and also report the overlapping version; both pass.

The registered Kalman filter is badly calibrated, and I only saw it after the first run. With delta at 1e-4 and the
observation noise set to the variance of the formation regression residual, the forecast-error variance the filter
expects is many times the variance it sees, so the median z-score has a standard deviation near 0.2 instead of 1. The
rule then trades in about 6% of pair-windows, and its positive portfolio Sharpe comes almost entirely from trades in
2008 and 2009. I keep that result as the registered one and score the claims on it.

Post hoc, I added a second Kalman version that fits delta and the observation noise by maximum likelihood on each
formation window over a fixed grid (config.yaml, post_hoc). Its z-score has a standard deviation close to 1 and it
trades often. It is labelled post hoc everywhere and the registered claims are not rescored on it. In many windows the
likelihood pushes the observation noise to the bottom of the grid, which means the filter prefers to put all the noise
in the state; I report how often that happens.

Fixed in the figures before committing: the p-value histogram first carried a flat "no cointegration" reference line,
which is wrong here because doubling the smaller p-value and capping at one piles mass at one. I replaced it with the
5% cut-off.

## 3. Notebook, documents, tests and the portfolio card

Wrote tools/make_notebook.py and executed the notebook, rendered README.md, MODEL_CARD.md and docs/index.html from
templates, and added tests for look-ahead in both hedge methods, the trading rule and its costs, the windows, the
selection corrections and the stored results. Every number in the prose is a token filled from reports/results.json.

Checks while writing turned up three things I had wrong in my head. The registered Kalman portfolio's profit is 93% from
2007 to 2009, more lopsided than I had assumed. The rolling OLS portfolio on screened pairs is not significant on its
own (Newey-West t below 2), so "screening helps" means it helps compared with no screen, not that the result is
significant. And the Kalman rule's win rate against rolling OLS in claim 4 is mostly zero against negative Sharpe ratios,
because the Kalman rule did not trade in nine of ten selected pair-windows; the notebook says so next to the claim.
The entry 2 sentence on where that profit came from was corrected to match the stored numbers.
