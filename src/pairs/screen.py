"""Rolling formation and trading windows, Engle-Granger screening and multiple-testing control."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint


def windows(index: pd.DatetimeIndex, cfg: dict) -> list[dict]:
    """Formation and trading date ranges, stepping by step_months, stopping when trading runs past the data."""
    d = cfg["design"]
    months = index.to_period("M")
    first = pd.Period(d["first_formation"], "M")
    out = []
    k = 0
    while True:
        f0 = first + k * d["step_months"]
        f1 = f0 + d["formation_months"] - 1
        t0, t1 = f1 + 1, f1 + d["trading_months"]
        if t1 > months.max():
            break
        form = index[(months >= f0) & (months <= f1)]
        trade = index[(months >= t0) & (months <= t1)]
        out.append({"id": k, "f0": str(f0), "f1": str(f1), "t0": str(t0), "t1": str(t1),
                    "form": form, "trade": trade})
        k += 1
    return out


def pair_list(tickers: list[str]) -> list[tuple[str, str]]:
    return list(combinations(tickers, 2))


def eg_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Engle-Granger p-value, both orderings, min of the two times 2 (Bonferroni over the two orderings)."""
    p1 = coint(a, b, trend="c")[1]
    p2 = coint(b, a, trend="c")[1]
    return float(min(1.0, 2 * min(p1, p2)))


def screen(logpx: pd.DataFrame, dates: pd.DatetimeIndex, pairs: list[tuple[str, str]]) -> np.ndarray:
    sub = logpx.loc[dates]
    return np.array([eg_pvalue(sub[a].to_numpy(), sub[b].to_numpy()) for a, b in pairs])


def select(p: np.ndarray, alpha: float, method: str) -> np.ndarray:
    """Boolean selection after the named correction within one window."""
    if method == "none":
        return p < alpha
    name = {"bonferroni": "bonferroni", "holm": "holm", "bh": "fdr_bh"}[method]
    return multipletests(p, alpha=alpha, method=name)[0]


def half_life(spread: np.ndarray) -> float:
    """Half-life in days from an AR(1) on the spread change: d s_t = c + phi s_{t-1}."""
    ds = np.diff(spread)
    lag = spread[:-1] - spread[:-1].mean()
    phi = np.dot(lag, ds - ds.mean()) / np.dot(lag, lag)
    return float(-np.log(2) / np.log(1 + phi)) if -1 < phi < 0 else float("inf")
