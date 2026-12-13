"""Price bounds for frozen DC contrarian long/GC exit candidates."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import NOTIONAL
from dc_long_entry_filters import select, exposure, slices, delta
from dc_long_exit_stop import metrics

OUT = Path("results")
PREFIX = "dc_long_price_sweep"
SOURCE = OUT / "dc_long_entry_filters_candidates.csv.gz"
RSIS = [None, 45, 40, 35, 30, 25]
LOWERS = [None, 100, 300, 500]
UPPERS = [None, 1000, 1500, 2000, 2500, 3000, 3500]

def peak_cash(t, size):
    # At entry, buy size shares; at exit, release original acquisition cost.
    cost = t.entry_price.to_numpy(float) * size
    entry = pd.to_datetime(t.entry_date)
    end = pd.to_datetime(t.exit_date) + pd.to_timedelta(t.status.eq("open_marked").astype(int), unit="D")
    events = pd.concat([pd.Series(cost, index=entry), pd.Series(-cost, index=end)])
    return max(0., float(events.groupby(level=0).sum().sort_index().cumsum().max())) if len(events) else 0.

def price_mask(a, low, high):
    p = a.entry_price.to_numpy(float)
    m = np.isfinite(p) & (p > 0)
    if low is not None:
        m &= p >= low
    if high is not None:
        m &= p <= high
    return m

def self_test():
    a = pd.DataFrame(dict(ticker=["A","A","B","C"], dc_date=["2025-01-01","2025-01-02","2025-01-02","2025-01-03"],
        entry_date=["2025-01-02","2025-01-03","2025-01-03","2025-01-06"],
        exit_date=["2025-01-06","2025-01-06","2025-01-06","2025-01-07"],
        status=["closed"]*4, entry_price=[1100.,1000.,100.,300.]))
    t = select(a, price_mask(a,100,1000))
    assert t.entry_price.tolist() == [1000.,100.,300.]
    assert exposure(t) == 2
    assert np.isclose(peak_cash(t,100),110000)
    assert select(a, price_mask(a,300,1000)).entry_price.tolist() == [1000.,300.]
    assert select(a, price_mask(a,None,3500)).entry_price.tolist() == [1100.,100.,300.]
    print("Boundary, re-entry, and exposure tests passed", flush=True)

def main():
    self_test()
    a = pd.read_csv(SOURCE, dtype={"ticker":str,"dc_date":str,"entry_date":str,"exit_date":str})
    a = a.sort_values(["ticker","dc_date"]).reset_index(drop=True)
    old = pd.read_csv(OUT/"dc_long_entry_filters_summary.csv")
    rows, yearly = [], []
    for rsi in RSIS:
        rm = np.ones(len(a),dtype=bool) if rsi is None else np.isfinite(a.rsi) & (a.rsi <= rsi)
        base = select(a,rm)
        refs = slices(base)
        name = "none" if rsi is None else f"rsi:<={rsi}"
        for scope, b in refs.items():
            o = old[(old.rule==name)&(old.scope==scope)&(old.universe=="Combined")].iloc[0]
            assert len(b)==o.trades and np.isclose(b.pnl_yen.sum(),o.pnl_yen,atol=.02,rtol=0) and exposure(b)==o.peak_positions, (name,scope)
        for lo,hi in product(LOWERS,UPPERS):
            t = select(a, rm & price_mask(a,lo,hi))
            params = dict(rsi_max="none" if rsi is None else rsi, price_min="none" if lo is None else lo, price_max="none" if hi is None else hi,
                bounds="none" if lo is None and hi is None else "upper" if lo is None else "lower" if hi is None else "both")
            for scope,u in slices(t).items():
                b = refs[scope]
                peak=exposure(u)
                rows.append(dict(**params,scope=scope,**metrics(u),**delta(u,b),
                    peak_positions=peak,peak_notional_yen=peak*NOTIONAL,
                    peak_100share_entry_cost_yen=peak_cash(u,100),
                    mean_100share_entry_cost_yen=100*u.entry_price.mean(),
                    trade_count_retention_pct=100*len(u)/len(b) if len(b) else np.nan))
            closed = t[t.status=="closed"]
            for year in sorted(a.entry_date.str[:4].unique()):
                u = closed[closed.entry_date.str.startswith(year)]
                yearly.append(dict(**params,entry_year=year,**metrics(u),peak_positions=exposure(u),peak_100share_entry_cost_yen=peak_cash(u,100)))
    s = pd.DataFrame(rows)
    s.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    cols=["rsi_max","price_min","price_max","trades","pnl_yen","mean_return_pct","win_rate_pct","profit_factor","worst_return_pct","loss_20_count","peak_positions","peak_notional_yen","peak_100share_entry_cost_yen"]
    f=s[(s.scope=="closed_only") & (s.rsi_max==30)]
    print(f[cols].to_string(index=False),flush=True)
    print("Previous unrestricted-price RSI baselines matched.",flush=True)
    print("RSI30 prior 3500 comparison (337 closed trades / ~3.878m yen):",flush=True)
    print(f[(f.price_min=="none")&(f.price_max==3500)][cols].to_string(index=False),flush=True)

if __name__=="__main__":
    main()
