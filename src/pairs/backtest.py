"""Threshold trading of one pair in one trading window, and the portfolio built from many."""
from __future__ import annotations

import numpy as np
import pandas as pd


def trade(z: np.ndarray, beta: np.ndarray, ry: np.ndarray, rx: np.ndarray, entry: float, exit_: float,
          cost: float) -> dict:
    """Daily returns on gross capital for one pair over one trading window.

    z[t], beta[t] are known at the close of day t; ry[t], rx[t] are the simple returns from close t-1 to t.
    A position set at the close of t earns the return of day t+1. The hedge ratio is fixed at entry, the
    position closes when z crosses exit_, and anything open closes at the last close of the window.
    """
    n = len(z)
    ret = np.zeros(n)
    pos, b = 0, 0.0
    trades, days_in = 0, 0
    for t in range(n):
        if pos != 0:
            ret[t] += pos * (ry[t] - b * rx[t]) / (1 + abs(b))
            days_in += 1
        last = t == n - 1
        if pos == 0 and not last and np.isfinite(z[t]) and np.isfinite(beta[t]):
            if z[t] > entry:
                pos, b = -1, beta[t]
            elif z[t] < -entry:
                pos, b = 1, beta[t]
            if pos != 0:
                ret[t] -= cost
                trades += 1
        elif pos != 0 and (last or (pos == 1 and z[t] >= exit_) or (pos == -1 and z[t] <= exit_)):
            pos = 0
            ret[t] -= cost
    return {"ret": ret, "trades": trades, "days_in": days_in}


def sharpe(r: np.ndarray, periods: int = 252) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def portfolio(rets: dict[int, pd.DataFrame], chosen: dict[int, np.ndarray]) -> pd.Series:
    """Equal weight across the pairs chosen in each window (committed capital); 0 when none is chosen."""
    parts = []
    for w, frame in rets.items():
        cols = frame.columns[chosen[w]]
        parts.append(frame[cols].mean(axis=1) if len(cols) else pd.Series(0.0, index=frame.index))
    return pd.concat(parts).sort_index()
