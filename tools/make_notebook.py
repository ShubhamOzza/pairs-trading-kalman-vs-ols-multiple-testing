"""Write notebooks/Kalman_Pairs.ipynb (executed afterwards with nbconvert).

The data profile, one window's screen and the example pair's hedge ratios run live in the notebook. The full
screen and backtest are read from reports/, written by `python -m pairs.run_all`. Numbers in the prose are
{{tokens}} filled from reports/results.json, paper/targets.json and config.yaml by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Kalman_Pairs.ipynb"

CELLS = [
("md", """# Is a smarter hedge ratio worth it in pairs trading? Kalman filter against rolling OLS on 91 bank pairs

An independent project for my portfolio. The idea came from a set of quant project posts: one traded pairs with a
Kalman-filter hedge ratio, another screened 91 pairs for cointegration and kept the ones that passed. Both left out the
same two checks. Testing {{results.data.n_pairs}} pairs at 5% will flag about {{targets.null.expected_false_positives}} by chance alone, and a
filter that looks better in sample has to beat the plain method out of sample, after costs.

Short version. I took {{results.data.n_tickers}} large US banks ({{results.data.n_pairs}} pairs) and ran rolling windows
in the style of Gatev, Goetzmann and Rouwenhorst (2006). Each window uses 12 months to choose pairs with an
Engle-Granger test and the next 6 months to trade them. There are {{results.data.n_windows}} windows, trading from
{{results.data.first_trade}} to {{results.data.last_trade}}. I traded every pair two ways, with a 60-day rolling OLS hedge ratio and with a Kalman filter,
and compared raw selection with Bonferroni, Holm and Benjamini-Hochberg control.

Main results. The screen finds more cointegrated pairs than chance ({{results.screen.share_raw:.1%}} of pair-windows
against 5%), and the pairs it picks stay cointegrated more often and earn more than the rest. Benjamini-Hochberg keeps
only {{results.claims.c2_bh_cuts_half.value:.0%}} of them. The Kalman filter gives a better hedge, with lower hedged
volatility in {{results.hedge_sd.share_kalman_lower:.0%}} of pair-windows. It does not give a better strategy: its Sharpe
ratio does not beat rolling OLS pair by pair (Wilcoxon p = {{results.claims.c4_kalman_beats_ols.p:.2f}}). My registered Kalman setting turned
out to be badly calibrated and hardly ever traded. Once I fitted its noise by maximum likelihood (post hoc), it traded
often and costs took nearly all its profit. {{results.n_pass}} of my {{results.n_claims}} pre-registered claims hold."""),

("md", """## 0. Setup

The package `pairs` in `src/` holds the code. `config.yaml` holds every setting and was committed before any price was
downloaded. `paper/targets.json` holds the null benchmarks the claims are tested against, and `reports/results.json`
what the run produced. Prices are downloaded on first use and kept out of the repository."""),

("code", """import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from IPython.display import Image, display
from pairs import screen as Sc, hedge as H
from pairs.config import load_config, load_targets
from pairs.data import prices
cfg, tg = load_config(), load_targets()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
tab = lambda name: pd.DataFrame(res["tables"][name]["rows"])
fig = lambda name: display(Image(str(ROOT / "figures" / name)))
pd.set_option("display.width", 220, "display.max_columns", 20)"""),

("md", """## 1. The method in one page

For a pair (A, B), with y and x their log prices:

```
every 6 months: formation = the last 12 months, trading = the next 6
  for each of the 91 pairs, on formation log prices:
      p = min(1, 2 x min(EG p-value of y on x, EG p-value of x on y))     # Engle and Granger (1987), both orderings
  select: p < 0.05 (raw), or Bonferroni, Holm, Benjamini-Hochberg at 5% over the 91 p-values
  in the trading window, each day t, two ways to get a hedge ratio beta and a z-score:
      rolling OLS: regress y on x over days t-60..t-1; z = today's residual / sd of the window's residuals
      Kalman:      state [alpha, beta] follows a random walk, Q = delta / (1 - delta) I
                   e = y_t - alpha - beta x_t,  S = h P h' + Ve,  h = [1, x_t];  z = e / sqrt(S)   # Chan (2013), ch. 3
  rule: flat and z > 2 -> short y, long beta of x; flat and z < -2 -> the reverse
        exit when z crosses 0; anything open closes on the last day of the window; beta fixed at entry
  return = (r_A - beta r_B) / (1 + |beta|), less 10 bp of capital at each entry and each exit
  portfolio = equal weight over the selected pairs; capital not in a trade earns 0 (committed capital)
```

The z-score on day t uses data up to the close of t, and the position it sets earns the return of day t + 1, so no
trade uses a price it could not have seen.

Where each piece comes from:

| Piece | Source | This project |
|---|---|---|
| Windows | Gatev, Goetzmann and Rouwenhorst (2006): 12-month formation, 6-month trading, committed capital | Same, stepping 6 months; {{results.data.n_windows}} windows |
| Screen | Engle and Granger (1987) two-step test | statsmodels `coint`, both orderings, smaller p-value doubled |
| Multiple testing | Bonferroni; Holm (1979); Benjamini and Hochberg (1995) | All three within each window |
| Kalman hedge | Chan (2013), ch. 3: random-walk intercept and slope, delta = 1e-4 | Same delta; Ve = variance of the formation regression residual |
| Rolling hedge | The usual practitioner baseline | 60 trading days, fitted on the days before t |
| Universe | Gatev et al. use all CRSP stocks | {{results.data.n_tickers}} large US banks, because I have no CRSP access |

Design choices that are mine, with the reason:

| Choice | What I did | Why |
|---|---|---|
| One industry | {{results.data.n_tickers}} banks, {{results.data.n_pairs}} pairs | Pairs in one industry have an economic reason to move together, and 91 matches the post the idea came from |
| Log prices | Test and hedge on log prices | Hedge ratios then read as return sensitivities and do not drift with the price level |
| Both orderings | Test y on x and x on y, double the smaller p-value | Engle-Granger depends on which series is on the left; doubling keeps the 5% level honest |
| Entry 2, exit 0 | Open at two standard deviations, close at the mean | The common textbook rule; fixed before any data |
| Beta fixed at entry | Hold the hedge ratio from the entry day | Both methods then differ only in what they knew at entry |
| Costs | 10 bp of gross notional per leg at each entry and exit | A rough figure for large, liquid stocks; a round trip costs {{results.prose.round_trip_bps}} bp of capital |
| Baselines | Rolling OLS, and every pair traded with no screen | They show what the filter and the screen each add |"""),

("md", """## 2. The data

Daily adjusted closes from yfinance for the banks. The cell loads them and profiles the sample."""),

("code", """px = prices(cfg)
print(px.shape[0], "days from", px.index[0].date(), "to", px.index[-1].date(), "| missing values:", int(px.isna().sum().sum()))
r = px.pct_change().dropna()
c = r.corr().to_numpy()[np.triu_indices(len(px.columns), 1)]
print(f"pairwise daily return correlation: median {np.median(c):.2f}, range {c.min():.2f} to {c.max():.2f}")
print("growth of 1 over the sample:")
print((px.iloc[-1] / px.iloc[0]).round(2).sort_values().to_string())"""),

("md", """There are {{results.data.n_days}} trading days from {{results.data.first}} to {{results.data.last}} with no gaps.
Daily returns are strongly correlated, which is why banks are a natural place to look for pairs and also why the {{results.data.n_pairs}}
tests are far from independent. The growth figures show how far apart the banks' paths ended: Citigroup lost most of
its value in 2008 and never recovered it, while Goldman Sachs and JPMorgan grew many times over.

One gap matters for every number below. All of these banks still trade today. Lehman Brothers, Wachovia, Washington
Mutual and National City were large listed banks in 2007 and are not in the sample, so the study never holds a pair
whose leg failed. That is survivorship bias, and it flatters any strategy held through the crisis."""),

("code", """fig("fig1_prices.png")"""),

("md", """The grey lines are the other banks and the crisis years are shaded. The example pair I use in section 6,
{{results.example.pair}}, is drawn in colour; the two moved closely together for most of the sample."""),

("md", """## 3. Windows and one screen, live

The windows step every 6 months, starting with the formation year that begins in {{config.design.first_formation}}. The
cell builds them and re-runs the screen for the last window, so the stored results can be checked against a fresh
run."""),

("code", """wins = Sc.windows(px.index, cfg)
print(len(wins), "windows; first:", wins[0]["f0"], "to", wins[0]["f1"], "-> trade", wins[0]["t0"], "to", wins[0]["t1"],
      "| last: trade", wins[-1]["t0"], "to", wins[-1]["t1"])
pairs = Sc.pair_list(cfg["data"]["tickers"])
p_last = Sc.screen(np.log(px), wins[-1]["form"], pairs)
for c in cfg["design"]["corrections"]:
    print(f"{c:10s} selected in the last window: {Sc.select(p_last, cfg['design']['alpha'], c).sum():2d}",
          "| stored:", res["screen"]["counts"][c][-1])"""),

("md", """The live screen agrees with the stored one for every correction. With {{results.data.n_pairs}} tests per window, chance alone would give
{{results.screen.expected_per_window}} raw selections per window."""),

("md", """## 4. How many pairs pass, and how many survive multiple-testing control

I counted the selections in every window under each correction."""),

("code", """tab("screen")"""),

("code", """fig("fig2_selections.png")"""),

("md", """The raw 5% screen picks {{results.screen.mean_per_window.none:.1f}} pairs per window on average, about twice the
{{results.screen.expected_per_window}} that chance would give. The counts are uneven. The peak is the window that traded
from {{results.prose.raw_peak_trade}}, chosen on {{results.prose.bh_peak_form}} prices, when {{results.screen.max_window.none}}
of the {{results.data.n_pairs}} pairs passed. The banks fell and then recovered together that year, so almost any two of
them looked tied.

Control for multiple testing cuts the list hard. Benjamini-Hochberg keeps {{results.screen.total.bh}} of the
{{results.screen.total.none}} raw selections, and {{results.prose.bh_peak}} of those ({{results.prose.bh_peak_share:.0%}}) come
from that one window. It selects nothing in {{results.screen.windows_zero.bh}} of the {{results.data.n_windows}} windows.
Bonferroni and Holm, which control the chance of even one false pair, keep {{results.screen.total.bonferroni}} and
{{results.screen.total.holm}}."""),

("code", """fig("fig3_pvalues.png")"""),

("md", """The p-values pile up below 5%, more than a test with no real effect would produce, so some pairs are cointegrated
in some years. The tall bar at one comes from my rule: doubling the smaller p-value and capping it at one sends every
pair whose better ordering had a p-value above 0.5 to exactly one.

The first two claims test this. Claim 1 asks whether the raw pass rate beats 5%, with a one-sided binomial test.
Doubling the smaller p-value makes each test conservative, so the 5% benchmark is generous to the null. The binomial
test also treats the tests as independent, which bank pairs are not, so its p-value is too small. The excess is large
enough that I do not think this changes the answer."""),

("code", """pd.DataFrame({k: res["claims"][k] for k in ("c1_selection_beats_chance", "c2_bh_cuts_half")}).T"""),

("md", """Both pass. {{results.screen.share_raw:.1%}} of {{results.prose.n_pair_windows}} pair-windows pass at 5%, and
Benjamini-Hochberg keeps {{results.claims.c2_bh_cuts_half.value:.0%}} of them, well under the half I set as the bar."""),

("md", """## 5. Do the selected pairs stay cointegrated?

A screen is only useful if what it finds lasts into the period being traded. For each pair selected in a window, I
checked whether it passed again in the next 12 months that do not overlap its formation year. Then I compared that rate
with the rate for pairs that were not selected, using a one-sided two-proportion test."""),

("code", """pd.DataFrame(res["persistence"]).T.round(4)"""),

("md", """Selected pairs pass again {{results.persistence.next_disjoint.selected_rate:.1%}} of the time, against
{{results.persistence.next_disjoint.unselected_rate:.1%}} for the rest (p = {{results.persistence.next_disjoint.p:.1g}}), so claim 3
passes. The effect is real but small: most selected pairs are not cointegrated a year later. The overlapping version,
which shares six months of data with the formation year, gives similar rates.

The median half-life of the selected spreads in their formation year is {{results.screen.half_life_median:.1f}} days
(middle half {{results.screen.half_life_iqr.0:.1f}} to {{results.screen.half_life_iqr.1:.1f}}), short enough to trade inside a
six-month window."""),

("md", """## 6. Two hedge ratios on one pair

The example pair is the selected pair with the smallest p-value in the last window: {{results.example.pair}}, trading
from {{results.example.window}}. The cell computes both hedge ratios live for it, with my registered Kalman settings."""),

("code", """w = wins[-1]
a, b = res["example"]["pair"].split("-")
span = w["form"].append(w["trade"])
y, x = np.log(px.loc[span, a]), np.log(px.loc[span, b])
_, _, ve = H.ols_fit(y.loc[w["form"]].to_numpy(), x.loc[w["form"]].to_numpy())
ols = H.rolling_ols(y, x, cfg["trading"]["ols_window"]).loc[w["trade"]]
kal = H.kalman(y, x, cfg["trading"]["kalman_delta"], ve).loc[w["trade"]]
for name, s in (("rolling OLS", ols), ("Kalman", kal)):
    print(f"{name:12s} beta {s.beta.min():.2f} to {s.beta.max():.2f} | z-score sd {s.z.std():.2f} | days with |z| > 2: {(s.z.abs() > 2).sum()}")
e = kal.z * np.sqrt(kal.S)
print(f"Kalman: forecast-error variance {e.var():.2e}, average predicted variance S {kal.S.mean():.2e}")"""),

("code", """fig("fig4_example.png")"""),

("md", """The two methods disagree about the hedge. The rolling OLS hedge ratio swings from
{{results.example.ols.beta_min:.2f}} to {{results.example.ols.beta_max:.2f}} in six months, because a 60-day regression
chases every short move in the spread. The Kalman hedge ratio stays between {{results.example.kalman.beta_min:.2f}} and
{{results.example.kalman.beta_max:.2f}}.

The z-scores show a problem with my registered Kalman setting. A z-score should have a standard deviation near one;
the rolling OLS one has {{results.example.ols.z_sd:.2f}} and the Kalman one {{results.example.kalman.z_sd:.2f}}. The filter
predicts a forecast-error variance far larger than the errors it actually makes. The state noise of delta =
{{config.trading.kalman_delta}} is large next to daily moves in log prices. The observation noise I gave it, the residual
variance of a static regression, mostly measures slow drift that the moving state already absorbs. So the
Kalman z-score rarely reaches 2 and the rule rarely trades. I did not see this until the first full run; section 9 fits
the noise properly."""),

("md", """## 7. The backtest

Every pair was traded both ways in every window, and the portfolios take the selected pairs with equal weights. First,
how often each rule trades."""),

("code", """tab("trading")"""),

("md", """Rolling OLS trades {{results.trading.ols.trades_per_pair_window:.2f}} times per pair-window and is in a trade
{{results.trading.ols.share_days_in:.0%}} of the time. The registered Kalman rule trades
{{results.trading.kalman.trades_per_pair_window:.2f}} times per pair-window: across all {{results.prose.n_selected}} selected
pair-windows it made {{results.trading.kalman.trades_selected}} trades, in {{results.trading.kalman.pw_traded_selected}} of them.
The median z-score standard deviations show that the calibration problem holds across all pairs, not only the
example."""),

("code", """tab("portfolio")"""),

("code", """fig("fig5_cumulative.png")"""),

("md", """Screening helps the plain method. Rolling OLS on every pair earns a Sharpe ratio of
{{results.portfolio.ols_all.sharpe:.2f}}; on the screened pairs it earns {{results.portfolio.ols_raw.sharpe:.2f}}
(t = {{results.portfolio.ols_raw.hac_t:.2f}} with Newey-West errors, not significant). It also kept working after the
crisis, with a Sharpe ratio of {{results.portfolio_split.ols_raw.from_2010.sharpe:.2f}} from 2010. The stricter Benjamini-Hochberg
screen does worse, {{results.portfolio.ols_bh.sharpe:.2f}}, because it holds no pairs in most windows and a few in the rest.

The registered Kalman portfolio has the best Sharpe ratio, {{results.portfolio.kalman_raw.sharpe:.2f}}, and almost all of
it comes from the crisis. It had earned {{results.portfolio_split.kalman_raw.pnl_share_to_2009:.0%}} of its total return by the
end of 2009, and since then it has returned {{results.portfolio_split.kalman_raw.from_2010.mean:.1%}} a year. Its low
volatility comes from idle capital: it sits out almost every window and trades in crashes."""),

("md", """Now the four trading claims. Claim 4 compares the two methods pair by pair on the selected pair-windows with a
one-sided Wilcoxon signed-rank test. Claim 6 compares the selected pairs with the unselected ones traded the same way,
shuffling the selection labels within each window {{config.claims.permutations}} times. Claim 7 asks whether any of the four
portfolios (two methods by two screens) has a positive mean after a Holm correction over the four."""),

("code", """keys = ("c4_kalman_beats_ols", "c5_portfolio_positive", "c6_selected_beat_rest", "c7_any_variant_positive")
display(pd.DataFrame({k: res["claims"][k] for k in keys}).T)
pd.DataFrame(res["holm_four"]).T.round(4)"""),

("md", """Claim 4 fails. The Kalman Sharpe ratio is higher in {{results.claims.c4_kalman_beats_ols.share_kalman_higher:.0%}} of the
{{results.claims.c4_kalman_beats_ols.n}} selected pair-windows, a coin flip (p = {{results.claims.c4_kalman_beats_ols.p:.2f}}).
Even that flatters it: the Kalman rule did not trade at all in {{results.prose.kalman_idle_share:.0%}} of them, so most
comparisons are a Sharpe ratio of zero against rolling OLS, which lost money in {{results.prose.ols_sharpe_neg_share:.0%}}.

Claims 5, 6 and 7 pass. The Kalman portfolio's Sharpe ratio is above zero, with the crisis caveat above. Selected pairs
earn {{results.selected_vs_rest.kalman.diff:.1%}} more per six-month window than unselected ones under the Kalman rule
(p = {{results.selected_vs_rest.kalman.p:.3f}}); under rolling OLS the gap is {{results.selected_vs_rest.ols.diff:.1%}}
(p = {{results.selected_vs_rest.ols.p:.2f}}), short of significance. The only portfolio that survives the Holm correction is
the registered Kalman one (adjusted p = {{results.holm_four.kalman_raw.p_holm:.3f}})."""),

("md", """## 8. A better hedge is not a better trade

The backtest mixes two things: how good the hedge ratio is, and how good the signal is. To separate them, I measured
the volatility of the hedged return for every pair-window under each method, whether or not the rule traded. The hedged
return is the return of A minus yesterday's beta times the return of B."""),

("code", """fig("fig6_hedge_signal.png")
res["hedge_sd"]"""),

("md", """The Kalman hedge is better. Its hedged return is less volatile than the rolling OLS one in
{{results.hedge_sd.share_kalman_lower:.0%}} of pair-windows, with a median ratio of {{results.hedge_sd.median_ratio:.2f}}
(annualised medians {{results.hedge_sd.kalman_median:.1%}} against {{results.hedge_sd.ols_median:.1%}}). The filter tracks the
relationship between the two stocks more steadily than a 60-day regression does. The weak part is the signal built on
top of it, as the right panel shows."""),

("md", """## 9. Post hoc: the Kalman filter with fitted noise

I added this section after the first run, and it is not part of the registered claims. Instead of fixing delta and
the observation noise, I chose them by maximum likelihood on each formation window. The grid for delta is
{{config.post_hoc.kalman_mle.deltas}}. The grid for the observation noise is the formation residual variance times
{{config.post_hoc.kalman_mle.ve_multiples}}. Only formation data are used, so the trading window stays out of
sample."""),

("code", """pd.DataFrame({"value": {**res["post_hoc"]["fit"], **{f"median z sd, {k}": v for k, v in res["post_hoc"]["z_sd_median"].items()}}})"""),

("code", """tab("post_hoc")"""),

("md", """With fitted noise, the Kalman z-score has a median standard deviation of {{results.post_hoc.z_sd_median.kalman_mle:.2f}},
close to one, and the rule trades {{results.trading.kalman_mle.trades_per_pair_window:.2f}} times per pair-window, with an
average trade of {{results.trading.kalman_mle.days_per_trade:.1f}} days. The most common delta is
{{results.post_hoc.fit.delta_mode:.0e}}, ten times smaller than the registered one. In {{results.post_hoc.fit.share_ve_edge:.0%}}
of fits the observation noise went to the bottom of the grid, so the likelihood put all the noise in the state. The
z-score is then close to a standardised one-day move in the spread, which makes it a short-term reversal signal.

The trading result is worse. Against rolling OLS it wins in {{results.post_hoc.c4.share_higher:.0%}} of selected
pair-windows (p = {{results.post_hoc.c4.p:.2f}}), and its portfolio Sharpe ratio is {{results.post_hoc.c5.value:.2f}} after
costs. Before costs it was {{results.gross_sharpe_raw.kalman_mle:.2f}}: at {{results.prose.round_trip_bps}} bp a round trip,
its short trades lose {{results.prose.mle_cost_drag:.2f}} of Sharpe ratio to costs, against {{results.prose.ols_cost_drag:.2f}}
for rolling OLS. Selected pairs still beat unselected ones (p = {{results.post_hoc.c6.p:.3f}}), but no portfolio survives
the Holm correction."""),

("md", """## 10. Re-evaluation

### Claims

Each claim is scored as registered."""),

("code", """tab("claims")"""),

("md", """### What holds

The screening results. More pairs pass than chance allows, and Benjamini-Hochberg cuts the list to a small fraction.
Selected pairs are more likely to be cointegrated a year later, and they earn more than unselected pairs traded the same
way. The Kalman hedge ratio is also a steadier hedge than the rolling OLS one in most pair-windows.

### What does not, and why, most likely cause first

1. The Kalman filter does not beat rolling OLS as a trading rule (claim 4). With my registered settings the cause is
   calibration: its z-score is scaled far too small, so it hardly trades. With fitted noise the cause is cost and
   horizon: it trades short reversals that do not cover {{results.prose.round_trip_bps}} bp a round trip.
2. The one portfolio that passes claims 5 and 7, the registered Kalman one, passes for a weak reason. Its profit is a
   handful of crisis trades, which says little about the filter as a routine tool.

### What I got wrong

I took Chan's delta of 1e-4 from an example on the price levels of two ETFs and paired it with an observation noise I
chose by analogy, without checking what z-score scale it implied for log prices. One simulated check before
pre-registration would have shown it. I also wrote "the next window" in claim 3 without noticing that consecutive
formation windows overlap; HISTORY.md records how I read it.

### Against my proposal

The proposal treated Kalman against OLS as the main question. The data say selection matters more. The screen changes
the results more than the hedge method does, and multiple-testing control changes them most, mainly by leaving the
portfolio empty.

### Changes after pre-registration

The ticker BK became BNY, the same bank under its current Yahoo symbol. The fitted-noise Kalman filter in section 9 is
post hoc and does not score any registered claim.

### If I took this further

First, a universe with delisted stocks (CRSP, through a university licence) to remove survivorship bias. Second, a
cost model with spreads and borrow fees. Third, the Kalman hedge ratio combined with the slower OLS-style signal, which
section 8 suggests is where the filter's advantage could show up. Last, the deflated Sharpe ratio of Bailey and Lopez de
Prado (2014) for the choice among strategy variants.

### Limitations

Survivorship bias, as above. One industry, so the {{results.data.n_pairs}} tests share a common factor while the binomial test in claim 1
treats them as independent. No short-borrow costs, and a flat cost per trade. yfinance adjusted closes, which can be
revised."""),

("md", """## 11. Wrap up

Is a smarter hedge ratio worth it in pairs trading? On these {{results.data.n_pairs}} bank pairs, no. The Kalman filter tracks the hedge
ratio better than a 60-day regression, but the trading rule built on it did not beat the plain one. As registered it
barely traded and made its money in the crisis; with fitted noise it traded so often that costs took the profit. The
part of pairs trading that held up is selection: cointegration screening finds real, if short-lived, relationships, and
selected pairs earn more than the rest. Controlling for multiple testing keeps that honest, and at Benjamini-Hochberg
strength it leaves very little to trade.

## References

- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction: representation, estimation, and
  testing. Econometrica 55(2), 251-276.
- Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage
  rule. Review of Financial Studies 19(3), 797-827.
- Chan, E. P. (2013). Algorithmic Trading: Winning Strategies and Their Rationale. Wiley, ch. 3.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to
  multiple testing. Journal of the Royal Statistical Society B 57(1), 289-300.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2),
  65-70.
- Harvey, A. C. (1989). Forecasting, Structural Time Series Models and the Kalman Filter. Cambridge University Press.
- Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio. Journal of Portfolio Management 40(5),
  94-107."""),
]

CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\d\\^_{}]))")


def escape_dollars(md: str) -> str:
    """Write "$5" as "\\$5" so Jupyter and GitHub do not read two amounts as one formula.

    Code and any paragraph with real math (a backslash, ^, _ or braces between dollar signs) are left as they are.
    """
    chunks = re.split(r"(```.*?```)", md, flags=re.S)
    for i, chunk in enumerate(chunks):
        if chunk.startswith("```"):
            continue
        paras = re.split(r"(\n\s*\n)", chunk)
        for j, para in enumerate(paras):
            if re.search(r"\$[^$\n]*[\\^_{}][^$\n]*\$", re.sub(r"`[^`\n]*`", "", para)):
                continue
            bits = re.split(r"(`[^`\n]*`)", para)
            paras[j] = "".join(b if b.startswith("`") else CURRENCY.sub(r"\\$", b) for b in bits)
        chunks[i] = "".join(paras)
    return "".join(chunks)


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(escape_dollars(render_text(text, ctx))))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
