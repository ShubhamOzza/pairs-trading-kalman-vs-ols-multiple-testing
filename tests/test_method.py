import numpy as np
import pandas as pd

from pairs import backtest as B
from pairs import hedge as H
from pairs import screen as Sc


def _pair(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.01, n)) + 3.0
    y = 0.5 + 0.8 * x + rng.normal(0, 0.005, n)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(y, idx), pd.Series(x, idx)


def test_rolling_ols_uses_only_past_days():
    y, x = _pair()
    base = H.rolling_ols(y, x, 60)
    y2 = y.copy()
    y2.iloc[200:] += 5.0                      # change the future
    alt = H.rolling_ols(y2, x, 60)
    assert np.allclose(base.iloc[:200].dropna(), alt.iloc[:200].dropna())
    assert np.allclose(base[["alpha", "beta"]].iloc[:201].dropna(), alt[["alpha", "beta"]].iloc[:201].dropna())


def test_kalman_uses_only_past_days_and_recovers_beta():
    y, x = _pair()
    base = H.kalman(y, x, 1e-5, 0.005 ** 2)
    y2 = y.copy()
    y2.iloc[200:] += 5.0
    alt = H.kalman(y2, x, 1e-5, 0.005 ** 2)
    assert np.allclose(base.iloc[:200], alt.iloc[:200])
    assert abs(base["beta"].iloc[150:200].mean() - 0.8) < 0.15


def test_loglik_grid_matches_single_filter():
    y, x = _pair()
    ll = H.kalman_loglik_grid(y.to_numpy(), x.to_numpy(), np.array([1e-5, 1e-4]), np.array([1e-5, 1e-5]), 20)
    k = H.kalman(y, x, 1e-5, 1e-5)
    e, S = k["z"] * np.sqrt(k["S"]), k["S"]
    direct = float((-0.5 * (np.log(2 * np.pi * S) + e ** 2 / S)).iloc[20:].sum())
    assert np.isclose(ll[0], direct)


def test_trade_rule_and_costs():
    z = np.array([0.0, 2.5, 1.0, -0.1, 0.0, -3.0, -1.0, -0.5])
    beta = np.ones(8)
    ry = np.array([0, 0, -0.02, -0.01, 0, 0, 0.03, 0.0])
    rx = np.zeros(8)
    out = B.trade(z, beta, ry, rx, 2.0, 0.0, 0.001)
    assert out["trades"] == 2
    # short from day 1 close: earns -ry/2 on days 2 and 3, closed at day 3 (z <= 0); long from day 5, closed at the end
    expect = np.array([0, -0.001, 0.01, 0.005 - 0.001, 0, -0.001, 0.015, 0.0 - 0.001])
    assert np.allclose(out["ret"], expect)


def test_windows_do_not_overlap_trading_with_formation():
    idx = pd.bdate_range("2005-01-01", "2010-12-31")
    cfg = {"design": {"first_formation": "2006-01", "formation_months": 12, "trading_months": 6, "step_months": 6}}
    w = Sc.windows(idx, cfg)
    assert w[0]["f0"] == "2006-01" and w[0]["t0"] == "2007-01" and w[0]["t1"] == "2007-06"
    assert all(x["form"].max() < x["trade"].min() for x in w)
    assert w[-1]["t1"] <= "2010-12"


def test_selection_corrections_nest():
    p = np.array([0.0001, 0.004, 0.01, 0.03, 0.2, 0.9])
    raw, bh, holm, bon = (Sc.select(p, 0.05, m) for m in ("none", "bh", "holm", "bonferroni"))
    assert raw.sum() >= bh.sum() >= holm.sum() >= bon.sum()
