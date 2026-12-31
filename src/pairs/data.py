"""Daily adjusted closes from yfinance, cached in data/prices.csv."""
from __future__ import annotations

import pandas as pd

from .config import ROOT


def prices(cfg: dict, refresh: bool = False) -> pd.DataFrame:
    """Adjusted closes, one column per ticker, rows where every ticker traded."""
    path = ROOT / "data" / "prices.csv"
    tickers = cfg["data"]["tickers"]
    if path.exists() and not refresh:
        px = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        raw = yf.download(tickers, start=cfg["data"]["start"], end=cfg["data"]["end"], auto_adjust=True,
                          progress=False, threads=False)["Close"]
        path.parent.mkdir(exist_ok=True)
        raw.to_csv(path)
        px = raw
    px = px[tickers].dropna(how="any")
    return px
