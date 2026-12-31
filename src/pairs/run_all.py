"""One run: screening in every formation window, both hedge methods in every trading window, the portfolios,
the pre-registered claims, reports/results.json and the figures.

    PYTHONPATH=src python -m pairs.run_all
"""
from __future__ import annotations

import itertools
import json
import pickle
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import backtest as B
from . import figures
from . import hedge as H
from . import screen as Sc
from .config import ROOT, load_config, load_targets
from .data import prices

REPORTS = ROOT / "reports"
METHODS = ("ols", "kalman", "kalman_mle")      # kalman_mle is post hoc (config post_hoc)


def _r(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    raise TypeError(type(x))


def perf(r: pd.Series) -> dict:
    """Annualised statistics of a daily return series, with a max drawdown on the compounded path."""
    g = (1 + r).cumprod()
    return {"mean": float(r.mean() * 252), "vol": float(r.std(ddof=1) * np.sqrt(252)), "sharpe": B.sharpe(r.to_numpy()),
            "max_dd": float((g / g.cummax() - 1).min()), "n": int(len(r)), "first": str(r.index[0].date()),
            "last": str(r.index[-1].date())}


def hac_t(r: pd.Series, lags: int = 5) -> tuple[float, float]:
    """t-statistic of the mean with Newey-West errors and its one-sided p-value (mean above 0)."""
    fit = sm.OLS(r.to_numpy(), np.ones(len(r))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = float(fit.tvalues[0])
    return t, float(1 - stats.norm.cdf(t))


def screen_all(logpx, wins, pairs):
    path = REPORTS / "cache" / "pvalues.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    P = np.vstack([Sc.screen(logpx, w["form"], pairs) for w in wins])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(P))
    return P


def run_window(w, logpx, rets, pairs, cfg):
    """Both hedge methods for every pair in one trading window."""
    tr = cfg["trading"]
    cost = tr["cost_bps"] / 1e4
    span = w["form"].append(w["trade"])
    out = {m: {} for m in METHODS}
    stat = {m: {} for m in METHODS}
    hedge_sd = {m: {} for m in METHODS}
    fits, zsd = {}, {}
    for a, b in pairs:
        y, x = logpx.loc[span, a], logpx.loc[span, b]
        yf, xf = y.loc[w["form"]].to_numpy(), x.loc[w["form"]].to_numpy()
        _, _, ve = H.ols_fit(yf, xf)
        ll = H.kalman_loglik_grid(yf, xf, GRID[0], GRID[1] * ve, cfg["post_hoc"]["kalman_mle"]["burn_days"])
        g = int(ll.argmax())
        fits[f"{a}-{b}"] = (float(GRID[0][g]), float(GRID[1][g]))
        sig = {"ols": H.rolling_ols(y, x, tr["ols_window"]), "kalman": H.kalman(y, x, tr["kalman_delta"], ve),
               "kalman_mle": H.kalman(y, x, GRID[0][g], GRID[1][g] * ve)}
        zsd[f"{a}-{b}"] = {m: float(sig[m]["z"].loc[w["trade"]].std()) for m in METHODS}
        ry, rx = rets.loc[w["trade"], a].to_numpy(), rets.loc[w["trade"], b].to_numpy()
        for m in METHODS:
            s = sig[m].loc[w["trade"]]
            res = B.trade(s["z"].to_numpy(), s["beta"].to_numpy(), ry, rx, tr["entry_z"], tr["exit_z"], cost)
            out[m][f"{a}-{b}"] = res["ret"]
            stat[m][f"{a}-{b}"] = (res["trades"], res["days_in"])
            bprev = sig[m]["beta"].shift(1).loc[w["trade"]].to_numpy()
            hedge_sd[m][f"{a}-{b}"] = float(np.nanstd(ry - bprev * rx, ddof=1))
    frames = {m: pd.DataFrame(out[m], index=w["trade"]) for m in METHODS}
    return frames, stat, hedge_sd, fits, zsd


GRID: tuple = ()


def main() -> None:
    t0 = time.time()
    cfg, tg = load_config(), load_targets()
    REPORTS.mkdir(exist_ok=True)
    global GRID
    ph = cfg["post_hoc"]["kalman_mle"]
    g = list(itertools.product(ph["deltas"], ph["ve_multiples"]))
    GRID = (np.array([a for a, _ in g]), np.array([b for _, b in g]))
    rng = np.random.default_rng(cfg["claims"]["seed"])
    px = prices(cfg)
    logpx = np.log(px)
    rets = px.pct_change().fillna(0.0)
    pairs = Sc.pair_list(cfg["data"]["tickers"])
    names = [f"{a}-{b}" for a, b in pairs]
    wins = Sc.windows(px.index, cfg)
    alpha = cfg["design"]["alpha"]
    P = screen_all(logpx, wins, pairs)                         # windows x pairs
    nW, nP = P.shape
    sel = {c: np.vstack([Sc.select(P[i], alpha, c) for i in range(nW)]) for c in cfg["design"]["corrections"]}

    frames, stats_, hsd = {m: {} for m in METHODS}, {m: {} for m in METHODS}, {m: {} for m in METHODS}
    fits, zsd = {}, {}
    for w in wins:
        f, s, h, fits[w["id"]], zsd[w["id"]] = run_window(w, logpx, rets, pairs, cfg)
        for m in METHODS:
            frames[m][w["id"]], stats_[m][w["id"]], hsd[m][w["id"]] = f[m], s[m], h[m]

    res: dict = {"data": {"n_days": int(len(px)), "first": str(px.index[0].date()), "last": str(px.index[-1].date()),
                          "n_tickers": len(cfg["data"]["tickers"]), "n_pairs": nP, "n_windows": nW,
                          "first_trade": wins[0]["t0"], "last_trade": wins[-1]["t1"],
                          "days_per_trade_window": float(np.mean([len(w["trade"]) for w in wins]))}}

    # screening
    counts = {c: sel[c].sum(axis=1).astype(int).tolist() for c in sel}
    res["screen"] = {"counts": counts, "total": {c: int(sel[c].sum()) for c in sel},
                     "share_raw": float(sel["none"].mean()), "expected_per_window": nP * alpha,
                     "mean_per_window": {c: float(sel[c].sum(axis=1).mean()) for c in sel},
                     "windows_zero": {c: int((sel[c].sum(axis=1) == 0).sum()) for c in sel},
                     "max_window": {c: int(sel[c].sum(axis=1).max()) for c in sel},
                     "max_window_id": wins[int(sel["none"].sum(axis=1).argmax())]["f0"],
                     "pvalue_hist": np.histogram(P.ravel(), bins=20, range=(0, 1))[0].tolist()}
    # half-life of the formation spread for the raw-selected pairs
    hl = []
    for i, w in enumerate(wins):
        for j in np.flatnonzero(sel["none"][i]):
            a, b = pairs[j]
            y, x = logpx.loc[w["form"], a].to_numpy(), logpx.loc[w["form"], b].to_numpy()
            c0, c1, _ = H.ols_fit(y, x)
            hl.append(Sc.half_life(y - c0 - c1 * x))
    hl = np.array(hl)
    res["screen"]["half_life_median"] = float(np.median(hl[np.isfinite(hl)]))
    res["screen"]["half_life_iqr"] = [float(np.percentile(hl[np.isfinite(hl)], q)) for q in (25, 75)]

    # persistence: selected in window i, cointegrated in window i+2 (the next 12 months that do not overlap)
    pers = {}
    for lag, lab in ((2, "next_disjoint"), (1, "next_overlapping")):
        s0 = sel["none"][:-lag].ravel()
        s1 = (P[lag:] < alpha).ravel()
        a1, n1 = int(s1[s0].sum()), int(s0.sum())
        a0, n0 = int(s1[~s0].sum()), int((~s0).sum())
        p1, p0 = a1 / n1, a0 / n0
        pp = (a1 + a0) / (n1 + n0)
        z = (p1 - p0) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
        pers[lab] = {"selected_rate": p1, "unselected_rate": p0, "n_selected": n1, "n_unselected": n0,
                     "z": float(z), "p": float(1 - stats.norm.cdf(z))}
    res["persistence"] = pers

    # pair-window statistics
    pw = []
    for i, w in enumerate(wins):
        for j, nm in enumerate(names):
            row = {"w": i, "pair": nm, "selected": bool(sel["none"][i, j]), "bh": bool(sel["bh"][i, j]), "p": float(P[i, j])}
            for m in METHODS:
                r = frames[m][w["id"]][nm].to_numpy()
                row[f"{m}_ret"] = float(r.sum())
                row[f"{m}_sharpe"] = B.sharpe(r)
                row[f"{m}_trades"], row[f"{m}_days"] = stats_[m][w["id"]][nm]
                row[f"{m}_hedge_sd"] = hsd[m][w["id"]][nm]
            pw.append(row)
    pw = pd.DataFrame(pw)
    act = pw[(pw.ols_trades > 0) | (pw.kalman_trades > 0)]
    res["trading"] = {m: {"trades_per_pair_window": float(pw[f"{m}_trades"].mean()),
                          "share_days_in": float(pw[f"{m}_days"].sum() / (len(pw) * res["data"]["days_per_trade_window"])),
                          "days_per_trade": float(pw[f"{m}_days"].sum() / max(1, pw[f"{m}_trades"].sum())),
                          "share_pw_traded": float((pw[f"{m}_trades"] > 0).mean()),
                          "trades_selected": int(pw[pw.selected][f"{m}_trades"].sum()),
                          "pw_traded_selected": int((pw[pw.selected][f"{m}_trades"] > 0).sum())} for m in METHODS}
    hs = pw.kalman_hedge_sd / pw.ols_hedge_sd
    res["hedge_sd"] = {"median_ratio": float(hs.median()), "share_kalman_lower": float((hs < 1).mean()),
                       "ols_median": float(pw.ols_hedge_sd.median() * np.sqrt(252)),
                       "kalman_median": float(pw.kalman_hedge_sd.median() * np.sqrt(252))}

    # portfolios
    chosen = {"raw": {w["id"]: sel["none"][i] for i, w in enumerate(wins)},
              "bh": {w["id"]: sel["bh"][i] for i, w in enumerate(wins)},
              "all": {w["id"]: np.ones(nP, bool) for w in wins}}
    port = {f"{m}_{c}": B.portfolio(frames[m], chosen[c]) for m in METHODS for c in chosen}
    res["portfolio"] = {k: perf(v) for k, v in port.items()}
    for k, v in port.items():
        res["portfolio"][k]["hac_t"], res["portfolio"][k]["p_one_sided"] = hac_t(v)
    crisis_end = pd.Timestamp("2009-12-31")
    res["portfolio_split"] = {k: {"to_2009": perf(v[v.index <= crisis_end]), "from_2010": perf(v[v.index > crisis_end])}
                              for k, v in port.items()}
    for k, v in port.items():
        res["portfolio_split"][k]["pnl_share_to_2009"] = float(v[v.index <= crisis_end].sum() / v.sum())
    gross = {}
    for m in METHODS:
        n_tr = {w["id"]: np.array([stats_[m][w["id"]][nm][0] for nm in names]) for w in wins}
        add = []
        for w in wins:
            ch = chosen["raw"][w["id"]]
            add.append(pd.Series(2 * cfg["trading"]["cost_bps"] / 1e4 * n_tr[w["id"]][ch].sum() / max(1, ch.sum())
                                 / len(w["trade"]), index=w["trade"]))
        g = port[f"{m}_raw"] + pd.concat(add).sort_index()
        gross[m] = B.sharpe(g.to_numpy())
    res["gross_sharpe_raw"] = gross

    # claims
    C = cfg["claims"]
    cl = {}
    n_hit, n_all = int(sel["none"].sum()), int(sel["none"].size)
    bt = stats.binomtest(n_hit, n_all, alpha, alternative="greater")
    cl["c1_selection_beats_chance"] = {"value": n_hit / n_all, "p": float(bt.pvalue), "pass": bool(bt.pvalue < C["c1_raw_rate_binom_p"])}
    ratio = res["screen"]["total"]["bh"] / max(1, n_hit)
    cl["c2_bh_cuts_half"] = {"value": ratio, "pass": bool(ratio < C["c2_bh_share_max"])}
    cl["c3_selection_persists"] = {"value": pers["next_disjoint"]["selected_rate"] - pers["next_disjoint"]["unselected_rate"],
                                   "p": pers["next_disjoint"]["p"], "pass": bool(pers["next_disjoint"]["p"] < C["c3_persist_p"])}
    sa = act[act.selected]
    wx = stats.wilcoxon(sa.kalman_sharpe, sa.ols_sharpe, alternative="greater", zero_method="wilcox")
    cl["c4_kalman_beats_ols"] = {"value": float((sa.kalman_sharpe - sa.ols_sharpe).median()), "p": float(wx.pvalue),
                                 "n": int(len(sa)), "share_kalman_higher": float((sa.kalman_sharpe > sa.ols_sharpe).mean()),
                                 "pass": bool(wx.pvalue < C["c4_kalman_p"])}
    cl["c5_portfolio_positive"] = {"value": res["portfolio"]["kalman_raw"]["sharpe"],
                                   "pass": bool(res["portfolio"]["kalman_raw"]["sharpe"] > C["c5_portfolio_sharpe_min"])}
    perm = {}
    for m in METHODS:
        diff = pw[pw.selected][f"{m}_ret"].mean() - pw[~pw.selected][f"{m}_ret"].mean()
        lab = pw.selected.to_numpy().reshape(nW, nP)
        r = pw[f"{m}_ret"].to_numpy().reshape(nW, nP)
        null = np.empty(C["permutations"])
        for k in range(C["permutations"]):
            sh = np.array([rng.permutation(row) for row in lab])
            null[k] = r[sh].mean() - r[~sh].mean()
        perm[m] = {"diff": float(diff), "p": float((1 + (null >= diff).sum()) / (1 + len(null)))}
    res["selected_vs_rest"] = perm
    cl["c6_selected_beat_rest"] = {"value": perm["kalman"]["diff"], "p": perm["kalman"]["p"],
                                   "pass": bool(perm["kalman"]["p"] < C["c6_selected_vs_rest_p"])}
    four = ["ols_raw", "kalman_raw", "ols_bh", "kalman_bh"]
    praw = [res["portfolio"][k]["p_one_sided"] for k in four]
    padj = multipletests(praw, method="holm")[1]
    res["holm_four"] = {k: {"p": float(a), "p_holm": float(b)} for k, a, b in zip(four, praw, padj)}
    cl["c7_any_variant_positive"] = {"value": float(padj.min()), "pass": bool(padj.min() < C["c7_holm_p"])}
    res["claims"], res["n_claims"], res["n_pass"] = cl, len(cl), sum(v["pass"] for v in cl.values())

    # post hoc: the same four trading claims with the noise variances fitted by maximum likelihood
    sb = pw[pw.selected & ((pw.ols_trades > 0) | (pw.kalman_mle_trades > 0))]
    wx2 = stats.wilcoxon(sb.kalman_mle_sharpe, sb.ols_sharpe, alternative="greater", zero_method="wilcox")
    four2 = ["ols_raw", "kalman_mle_raw", "ols_bh", "kalman_mle_bh"]
    padj2 = multipletests([res["portfolio"][k]["p_one_sided"] for k in four2], method="holm")[1]
    fl = [v for d in fits.values() for v in d.values()]
    dl, ml = np.array([a for a, _ in fl]), np.array([b for _, b in fl])
    ph = cfg["post_hoc"]["kalman_mle"]
    zs = pd.DataFrame([v for d in zsd.values() for v in d.values()])
    hs2 = pw.kalman_mle_hedge_sd / pw.ols_hedge_sd
    res["post_hoc"] = {
        "c4": {"value": float((sb.kalman_mle_sharpe - sb.ols_sharpe).median()), "p": float(wx2.pvalue), "n": int(len(sb)),
               "share_higher": float((sb.kalman_mle_sharpe > sb.ols_sharpe).mean()), "pass": bool(wx2.pvalue < C["c4_kalman_p"])},
        "c5": {"value": res["portfolio"]["kalman_mle_raw"]["sharpe"],
               "pass": bool(res["portfolio"]["kalman_mle_raw"]["sharpe"] > C["c5_portfolio_sharpe_min"])},
        "c6": {"value": perm["kalman_mle"]["diff"], "p": perm["kalman_mle"]["p"],
               "pass": bool(perm["kalman_mle"]["p"] < C["c6_selected_vs_rest_p"])},
        "c7": {"p_holm": {k: float(v) for k, v in zip(four2, padj2)}, "value": float(padj2.min()),
               "pass": bool(padj2.min() < C["c7_holm_p"])},
        "fit": {"share_delta_edge": float(np.isin(dl, [min(ph["deltas"]), max(ph["deltas"])]).mean()),
                "share_ve_edge": float(np.isin(ml, [min(ph["ve_multiples"]), max(ph["ve_multiples"])]).mean()),
                "delta_mode": float(pd.Series(dl).mode()[0]), "ve_mult_median": float(np.median(ml))},
        "z_sd_median": {m: float(zs[m].median()) for m in METHODS},
        "hedge_sd_share_lower": float((hs2 < 1).mean()), "hedge_sd_median_ratio": float(hs2.median()),
    }
    res["post_hoc"]["n_pass"] = sum(res["post_hoc"][k]["pass"] for k in ("c4", "c5", "c6", "c7"))
    res["null"] = tg["null"]

    bh_c, raw_c = np.array(counts["bh"]), np.array(counts["none"])
    sp = pw[pw.selected]
    res["prose"] = {"bh_peak": int(bh_c.max()), "bh_peak_trade": wins[int(bh_c.argmax())]["t0"],
                    "bh_peak_form": wins[int(bh_c.argmax())]["f0"][:4], "raw_peak_trade": wins[int(raw_c.argmax())]["t0"],
                    "bh_peak_share": float(bh_c.max() / max(1, bh_c.sum())), "bh_windows_any": int((bh_c > 0).sum()),
                    "ols_sharpe_median_selected": float(sp.ols_sharpe.median()),
                    "ols_sharpe_neg_share": float((sp.ols_sharpe < 0).mean()),
                    "kalman_idle_share": float((sp.kalman_trades == 0).mean()),
                    "round_trip_bps": 2 * cfg["trading"]["cost_bps"],
                    "mle_cost_drag": gross["kalman_mle"] - res["portfolio"]["kalman_mle_raw"]["sharpe"],
                    "ols_cost_drag": gross["ols"] - res["portfolio"]["ols_raw"]["sharpe"],
                    "n_pair_windows": int(nW * nP), "n_selected": int(sel["none"].sum())}
    run = {"port": port, "pw": pw, "P": P, "sel": sel, "wins": wins}
    REPORTS.joinpath("cache").mkdir(exist_ok=True)
    (REPORTS / "cache" / "run.pkl").write_bytes(pickle.dumps(run))
    figures.make_all(px, run, res, cfg)
    tables(res)
    res["thumb"] = {k: [float(v) for v in (1 + port[k]).cumprod().resample("ME").last().to_numpy()]
                    for k in ("ols_all", "ols_raw", "kalman_raw", "kalman_mle_raw")}
    res["runtime_s"] = time.time() - t0
    (REPORTS / "results.json").write_text(json.dumps(res, indent=1, default=_r), encoding="utf-8")
    print(f"{res['n_pass']}/{res['n_claims']} claims; {nW} windows {res['data']['first_trade']} to {res['data']['last_trade']}; "
          f"{res['runtime_s']:.0f}s")
    for k, v in cl.items():
        print(f"  {k:28s} {v['pass']!s:5s} {v}")
    for k in ("c4", "c5", "c6", "c7"):
        print(f"  post hoc {k:19s} {res['post_hoc'][k]['pass']!s:5s} {res['post_hoc'][k]}")
    print("  fit", res["post_hoc"]["fit"], "zsd", res["post_hoc"]["z_sd_median"])


LABEL = {"ols_raw": "Rolling OLS, raw 5% screen", "kalman_raw": "Kalman (registered), raw 5% screen",
         "kalman_mle_raw": "Kalman (fitted, post hoc), raw 5% screen", "ols_bh": "Rolling OLS, BH screen",
         "kalman_bh": "Kalman (registered), BH screen", "kalman_mle_bh": "Kalman (fitted, post hoc), BH screen",
         "ols_all": "Rolling OLS, all 91 pairs", "kalman_all": "Kalman (registered), all 91 pairs",
         "kalman_mle_all": "Kalman (fitted, post hoc), all 91 pairs"}
CLAIM = {"c1_selection_beats_chance": "More pair-windows pass at 5% than chance allows (binomial p below 0.01)",
         "c2_bh_cuts_half": "Benjamini-Hochberg keeps fewer than half of the raw selections",
         "c3_selection_persists": "Selected pairs are cointegrated again in the next 12 months more often (p below 0.05)",
         "c4_kalman_beats_ols": "Kalman Sharpe above rolling OLS on the selected pair-windows (Wilcoxon p below 0.05)",
         "c5_portfolio_positive": "Kalman portfolio of selected pairs has a Sharpe above 0 after costs",
         "c6_selected_beat_rest": "Selected pairs earn more than unselected pairs (permutation p below 0.05)",
         "c7_any_variant_positive": "At least one of four variants has a positive mean after Holm (p below 0.05)"}


def tables(res: dict) -> None:
    T: dict = {}
    T["claims"] = {"columns": ["Claim", "Value", "Result"],
                   "rows": [{"Claim": CLAIM[k], "Value": f"{v['value']:.3g}" + (f" (p = {v['p']:.2g})" if "p" in v else ""),
                             "Result": "pass" if v["pass"] else "fail"} for k, v in res["claims"].items()]}
    ph = res["post_hoc"]
    keys = {"c4": "c4_kalman_beats_ols", "c5": "c5_portfolio_positive", "c6": "c6_selected_beat_rest",
            "c7": "c7_any_variant_positive"}
    T["post_hoc"] = {"columns": ["Claim, rerun with the fitted Kalman", "Value", "Result"],
                     "rows": [{"Claim, rerun with the fitted Kalman": CLAIM[keys[k]],
                               "Value": f"{ph[k]['value']:.3g}" + (f" (p = {ph[k]['p']:.2g})" if "p" in ph[k] else ""),
                               "Result": "pass" if ph[k]["pass"] else "fail"} for k in keys]}
    sc = res["screen"]
    lab = {"none": "None (raw 5%)", "bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg"}
    T["screen"] = {"columns": ["Correction", "Pair-windows selected", "Mean per window", "Windows with none", "Most in one window"],
                   "rows": [{"Correction": lab[c], "Pair-windows selected": str(sc["total"][c]),
                             "Mean per window": f"{sc['mean_per_window'][c]:.2f}", "Windows with none": str(sc["windows_zero"][c]),
                             "Most in one window": str(sc["max_window"][c])} for c in lab]}
    rows = []
    for k in ("ols_all", "ols_raw", "ols_bh", "kalman_all", "kalman_raw", "kalman_bh", "kalman_mle_all", "kalman_mle_raw", "kalman_mle_bh"):
        v, sp = res["portfolio"][k], res["portfolio_split"][k]
        rows.append({"Portfolio": LABEL[k], "Return": f"{v['mean']:.1%}", "Vol": f"{v['vol']:.1%}", "Sharpe": f"{v['sharpe']:.2f}",
                     "HAC t": f"{v['hac_t']:.2f}", "Max drawdown": f"{v['max_dd']:.1%}",
                     "Sharpe 2007-09": f"{sp['to_2009']['sharpe']:.2f}", "Sharpe 2010-25": f"{sp['from_2010']['sharpe']:.2f}"})
    T["portfolio"] = {"columns": list(rows[0]), "rows": rows}
    nm = {"ols": "Rolling OLS", "kalman": "Kalman, registered noise", "kalman_mle": "Kalman, fitted noise (post hoc)"}
    T["trading"] = {"columns": ["Method", "Trades per pair-window", "Days per trade", "Share of days in a trade",
                                "Median z-score sd", "Gross Sharpe, screened"],
                    "rows": [{"Method": nm[m], "Trades per pair-window": f"{res['trading'][m]['trades_per_pair_window']:.2f}",
                              "Days per trade": f"{res['trading'][m]['days_per_trade']:.1f}",
                              "Share of days in a trade": f"{res['trading'][m]['share_days_in']:.1%}",
                              "Median z-score sd": f"{ph['z_sd_median'][m]:.2f}",
                              "Gross Sharpe, screened": f"{res['gross_sharpe_raw'][m]:.2f}"} for m in METHODS]}
    res["tables"] = T


if __name__ == "__main__":
    main()
