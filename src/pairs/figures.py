"""Figures, all drawn from the run's own data (static PNGs, white surface, palette from vizstyle).

    PYTHONPATH=src python -m pairs.figures      # redraw from reports/cache/run.pkl
"""
from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import hedge as H
from . import vizstyle as V
from .config import ROOT, load_config
from .data import prices

FIG = ROOT / "figures"
CRISIS = (pd.Timestamp("2007-07-01"), pd.Timestamp("2009-06-30"))


def _save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)


def _shade(ax):
    ax.axvspan(*CRISIS, color=V.GRID, alpha=0.7, lw=0)


def example_pair(run, res):
    """The selected pair with the smallest p-value in the last formation window."""
    P, sel, wins = run["P"], run["sel"]["none"], run["wins"]
    i = len(wins) - 1
    j = int(np.where(sel[i], P[i], np.inf).argmin())
    return i, j


def prices_fig(px, ex):
    g = px / px.iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _shade(ax)
    for c in g.columns:
        if c not in ex:
            ax.plot(g.index, g[c], color=V.NEUTRAL, lw=0.8, alpha=0.6)
    for k, c in enumerate(ex):
        ax.plot(g.index, g[c], color=V.SERIES[k], lw=2, label=c)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_title("Fourteen US banks, 2005 to 2025: the example pair in colour, the crisis shaded")
    ax.legend(loc="upper left")
    _save(fig, "fig1_prices.png")


def selections_fig(res, wins):
    s = res["screen"]["counts"]
    x = pd.to_datetime([w["t0"] for w in wins])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    wdt = 60
    ax.bar(x - pd.Timedelta(days=wdt / 2), s["none"], width=wdt, color=V.SERIES[0], label="raw p below 5%")
    ax.bar(x + pd.Timedelta(days=wdt / 2), s["bh"], width=wdt, color=V.SERIES[1], label="after Benjamini-Hochberg")
    ax.axhline(res["screen"]["expected_per_window"], color=V.INK_2, ls="--", lw=1.2)
    ax.text(x[-1] + pd.Timedelta(days=90), res["screen"]["expected_per_window"], "chance alone", va="center", color=V.INK_2,
            fontsize=8.5)
    ax.set_ylabel("Pairs selected out of 91")
    ax.set_xlabel("Start of the six-month trading window")
    ax.set_title("Pairs passing the cointegration screen in each window")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _save(fig, "fig2_selections.png")


def pvalue_fig(res):
    h = np.array(res["screen"]["pvalue_hist"])
    edges = np.linspace(0, 1, len(h) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(edges[:-1], h, width=edges[1] - edges[0], align="edge", color=V.SERIES[0], edgecolor=V.SURFACE, lw=2)
    ax.axvline(0.05, color=V.INK_2, ls="--", lw=1.2)
    ax.text(0.07, h.max() * 0.9, "5% cut-off", color=V.INK_2, fontsize=8.5)
    ax.set_xlabel("Engle-Granger p-value (both orderings, Bonferroni over the two)")
    ax.set_ylabel("Pair-windows")
    ax.set_title(f"All {h.sum():,} pair-window p-values; the bar at one is the cap from doubling")
    _save(fig, "fig3_pvalues.png")


def example_fig(px, run, cfg, i, j, pair):
    w = run["wins"][i]
    a, b = pair
    lp = np.log(px)
    span = w["form"].append(w["trade"])
    y, x = lp.loc[span, a], lp.loc[span, b]
    yf, xf = y.loc[w["form"]].to_numpy(), x.loc[w["form"]].to_numpy()
    _, _, ve = H.ols_fit(yf, xf)
    import itertools
    ph = cfg["post_hoc"]["kalman_mle"]
    g = list(itertools.product(ph["deltas"], ph["ve_multiples"]))
    D, M = np.array([d for d, _ in g]), np.array([m for _, m in g])
    k = int(H.kalman_loglik_grid(yf, xf, D, M * ve, ph["burn_days"]).argmax())
    sig = {"rolling OLS": H.rolling_ols(y, x, cfg["trading"]["ols_window"]),
           "Kalman, registered noise": H.kalman(y, x, cfg["trading"]["kalman_delta"], ve),
           "Kalman, fitted noise (post hoc)": H.kalman(y, x, D[k], M[k] * ve)}
    t = w["trade"]
    keys = dict(zip(sig, ("ols", "kalman", "kalman_mle")))
    stats_ = {keys[k]: {"beta_min": float(v.loc[t, "beta"].min()), "beta_max": float(v.loc[t, "beta"].max()),
                        "z_sd": float(v.loc[t, "z"].std())} for k, v in sig.items()}
    stats_["mle_delta"], stats_["mle_ve_mult"] = float(D[k]), float(M[k])
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for n, (lab, s) in enumerate(sig.items()):
        axs[0].plot(t, s.loc[t, "beta"], color=V.SERIES[n], label=lab)
        axs[1].plot(t, s.loc[t, "z"], color=V.SERIES[n], lw=1.4, label=lab)
    for v in (-cfg["trading"]["entry_z"], cfg["trading"]["entry_z"]):
        axs[1].axhline(v, color=V.INK_2, ls="--", lw=1)
    axs[0].set_ylabel(f"Hedge ratio ({b} per {a})")
    axs[1].set_ylabel("z-score")
    axs[0].set_title(f"{a} and {b}, trading window {w['t0']} to {w['t1']}: hedge ratios and signals")
    axs[0].legend(loc="best")
    axs[1].text(t[2], cfg["trading"]["entry_z"] + 0.15, "entry", color=V.INK_2, fontsize=8.5)
    _save(fig, "fig4_example.png")
    return stats_


def cumulative_fig(port):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    _shade(ax)
    lines = [("ols_all", "rolling OLS, all 91 pairs (no screen)", V.NEUTRAL),
             ("ols_raw", "rolling OLS, screened pairs", V.SERIES[0]),
             ("kalman_raw", "Kalman, registered noise, screened pairs", V.SERIES[1]),
             ("kalman_mle_raw", "Kalman, fitted noise, screened pairs (post hoc)", V.SERIES[2])]
    for k, lab, c in lines:
        g = (1 + port[k]).cumprod()
        ax.plot(g.index, g, color=c, label=lab)
    ax.axhline(1, color=V.INK_2, lw=0.8)
    ax.set_ylabel("Growth of 1, net of costs")
    ax.set_title("Equal-weight pairs portfolios, 2007 to 2025 (crisis shaded)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    _save(fig, "fig5_cumulative.png")


def hedge_signal_fig(pw, res):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    r = (pw.kalman_hedge_sd / pw.ols_hedge_sd).clip(0.5, 1.5)
    axs[0].hist(r, bins=40, color=V.SERIES[0], edgecolor=V.SURFACE, lw=1)
    axs[0].axvline(1, color=V.INK_2, ls="--", lw=1.2)
    axs[0].set_xlabel("Hedged-return volatility, Kalman over rolling OLS")
    axs[0].set_ylabel("Pair-windows")
    axs[0].set_title("Hedge quality: below 1 means Kalman hedges better")
    m = ["ols", "kalman", "kalman_mle"]
    lab = ["rolling OLS", "Kalman,\nregistered", "Kalman,\nfitted (post hoc)"]
    v = [res["trading"][k]["trades_per_pair_window"] for k in m]
    bars = axs[1].bar(lab, v, color=V.SERIES[:3], width=0.6)
    for bb, val in zip(bars, v):
        axs[1].text(bb.get_x() + bb.get_width() / 2, val + 0.1, f"{val:.2f}", ha="center", color=V.INK, fontsize=9)
    axs[1].set_ylabel("Trades per pair-window")
    axs[1].set_title("Signal: how often each rule trades")
    axs[1].set_ylim(0, max(v) * 1.2)
    axs[1].grid(axis="x", visible=False)
    _save(fig, "fig6_hedge_signal.png")


def make_all(px, run, res, cfg):
    V.apply()
    names = [f"{a}-{b}" for a, b in __import__("itertools").combinations(cfg["data"]["tickers"], 2)]
    i, j = example_pair(run, res)
    pair = tuple(names[j].split("-"))
    res["example"] = {"pair": names[j], "window": run["wins"][i]["t0"], "p": float(run["P"][i, j])}
    prices_fig(px, pair)
    selections_fig(res, run["wins"])
    pvalue_fig(res)
    res["example"].update(example_fig(px, run, cfg, i, j, pair))
    cumulative_fig(run["port"])
    hedge_signal_fig(run["pw"], res)


if __name__ == "__main__":
    cfg = load_config()
    run = pickle.loads((ROOT / "reports" / "cache" / "run.pkl").read_bytes())
    res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    make_all(prices(cfg), run, res, cfg)
    print(res["example"])
