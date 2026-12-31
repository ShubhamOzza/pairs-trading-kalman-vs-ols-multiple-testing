"""Hedge ratios and z-scores: rolling OLS and a Kalman filter on a random-walk intercept and slope."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ols_fit(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """Intercept, slope and residual variance of y on x."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    return float(coef[0]), float(coef[1]), float(resid.var(ddof=2))


def rolling_ols(y: pd.Series, x: pd.Series, window: int) -> pd.DataFrame:
    """Hedge on the window ending the day before t, z of today's spread against that window's residual sd."""
    my, mx = y.rolling(window).mean(), x.rolling(window).mean()
    cxy = y.rolling(window).cov(x)
    vx, vy = x.rolling(window).var(), y.rolling(window).var()
    beta = (cxy / vx).shift(1)
    alpha = (my - (cxy / vx) * mx).shift(1)
    sd = np.sqrt(((vy - cxy ** 2 / vx) * (window - 1) / (window - 2)).clip(lower=0)).shift(1)
    z = (y - alpha - beta * x) / sd
    return pd.DataFrame({"alpha": alpha, "beta": beta, "z": z})


def kalman(y: pd.Series, x: pd.Series, delta: float, ve: float) -> pd.DataFrame:
    """Random-walk state [alpha, beta]; z is the one-step forecast error over its standard deviation.

    The signal on day t uses the forecast made before seeing y_t; the hedge ratio reported for day t is the
    updated state after y_t, so a trade entered at the close of t uses information up to t only.
    """
    yv, xv = y.to_numpy(), x.to_numpy()
    n = len(yv)
    theta = np.zeros(2)
    P = np.eye(2) * 1e3
    Q = np.eye(2) * delta / (1 - delta)
    out = np.full((n, 4), np.nan)
    for t in range(n):
        P = P + Q
        h = np.array([1.0, xv[t]])
        e = yv[t] - h @ theta
        S = h @ P @ h + ve
        K = P @ h / S
        theta = theta + K * e
        P = P - np.outer(K, h) @ P
        out[t] = [theta[0], theta[1], e / np.sqrt(S), S]
    return pd.DataFrame(out, index=y.index, columns=["alpha", "beta", "z", "S"])


def kalman_loglik_grid(y: np.ndarray, x: np.ndarray, deltas: np.ndarray, ves: np.ndarray, burn: int) -> np.ndarray:
    """Gaussian log likelihood of the one-step forecast errors for every (delta, ve) pair, run side by side.

    Used post hoc to fit the two noise variances on the formation window only (Harvey 1989, ch. 3).
    """
    G = len(deltas)
    theta = np.zeros((G, 2))
    P = np.tile(np.eye(2) * 1e3, (G, 1, 1))
    q = (deltas / (1 - deltas))[:, None, None] * np.eye(2)
    ll = np.zeros(G)
    for t in range(len(y)):
        P = P + q
        h = np.array([1.0, x[t]])
        e = y[t] - theta @ h
        Ph = P @ h
        S = Ph @ h + ves
        K = Ph / S[:, None]
        theta = theta + K * e[:, None]
        P = P - K[:, :, None] * Ph[:, None, :]
        if t >= burn:
            ll += -0.5 * (np.log(2 * np.pi * S) + e ** 2 / S)
    return ll
