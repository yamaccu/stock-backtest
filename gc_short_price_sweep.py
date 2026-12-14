"""GC contrarian short, DC exit: symmetric comparison with DC long."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_ma5_unfiltered import rsi14
from dc_long_entry_filters import select, exposure, slices
from dc_long_exit_stop import metrics
from dc_long_price_sweep import peak_cash, price_mask

OUT = Path("results")
PREFIX = "gc_short_price_sweep"
RSIS = [None, 55, 60, 65, 70, 75]
UPPERS = [None, 1000, 1500, 2000, 2500, 3000, 3500]

def short_candidates(d, ticker, universe):
    c = d.Close
    exits = np.flatnonzero(d.DC.to_numpy())
    valid = d.GC & (d.Turnover20 >= 100_000_000) & np.isfinite(d.ADX) & np.isfinite(d.di14) & np.isfinite(d.MA25) & (d.MA25 > 0)
    n = len(d)
    records = []
    for s in np.flatnonzero(valid.to_numpy()):
        e = s + 1
        if e >= n:
            continue
        k = np.searchsorted(exits, e)
        g = int(exits[k]) if k < len(exits) else n
        closed = g + 1 < n
        z = g + 1 if closed else n - 1
        p0 = float(d.Open.iloc[e])
        p1 = float(d.Open.iloc[z] if closed else c.iloc[z])
        ret = 100 * (1 - p1 / p0)
        records.append(dict(universe=universe,ticker=ticker,signal_date=d.Date.iloc[s],
            entry_date=d.Date.iloc[e],exit_date=d.Date.iloc[z],status="closed" if closed else "open_marked",
            exit_reason="dc" if closed else "open_marked",entry_price=p0,exit_price=p1,
            holding_sessions=z-e,return_pct=ret,pnl_yen=NOTIONAL*ret/100,rsi=float(d.rsi.iloc[s])))
    return records

def self_test():
    d = pd.DataFrame(dict(Date=pd.date_range("2025-01-01", periods=7).strftime("%Y-%m-%d"),
        Open=[990,1000,1010,900,800,1000,1000],Close=[990,1010,900,800,900,1000,1100],
        GC=[True,False,False,False,True,False,False],DC=[False,False,True,False,False,False,False],
        Turnover20=[1e8]*7,ADX=[20]*7,di14=[0]*7,MA25=[900]*7,rsi=[65,50,50,50,70,50,50]))
    a = pd.DataFrame(short_candidates(d,"TEST","TEST"))
    assert len(a)==2 and a.entry_price.tolist()==[1000,1000]
    assert a.status.tolist()==["closed","open_marked"]
    assert a.exit_date.iloc[0]==d.Date.iloc[3]
    assert np.allclose(a.return_pct,[10,-10])
    assert np.allclose(a.pnl_yen,[NOTIONAL*.1,-NOTIONAL*.1])
    assert len(select(a,(a.rsi>=65)&price_mask(a,None,1000)))==2
    assert len(select(a,(a.rsi>=70)&price_mask(a,None,1000)))==1
    assert not price_mask(a,None,999).any()
    print("Next-open entry/exit, short P&L, marked positions and threshold tests passed.",flush=True)

def stats(t):
    p=exposure(t)
    return dict(**metrics(t),peak_positions=p,peak_notional_yen=p*NOTIONAL,
        peak_100share_entry_notional_yen=peak_cash(t,100),
        pnl_100shares_yen=(100*(t.entry_price-t.exit_price)).sum())

def main():
    self_test()
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]):
        raise ValueError("Overlapping universes")
    records=[]
    for group,codes in groups.items():
        for i,ticker in enumerate(codes,1):
            d=pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d=d.sort_values("Date").reset_index(drop=True)
            if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any() or not d.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise ValueError(f"Invalid data: {ticker}")
            d=d.loc[d.Date.between(START,END)].reset_index(drop=True)
            if d.empty or not np.isfinite(d[COLS[1:]].to_numpy(float)).all() or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any():
                raise ValueError(f"Invalid OHLCV: {ticker}")
            d=indicators(d)
            d["rsi"]=rsi14(d.Close)
            d["di14"]=di_spread(d)
            records.extend(short_candidates(d,ticker,group))
            if i%100==0 or i==len(codes):
                print(group,i,len(codes),flush=True)
    a=pd.DataFrame(records).sort_values(["ticker","signal_date"]).reset_index(drop=True)
    rows,yearly,details=[],[],[]
    for rsi,hi in product(RSIS,UPPERS):
        rm=np.ones(len(a),dtype=bool) if rsi is None else np.isfinite(a.rsi)&(a.rsi>=rsi)
        t=select(a,rm & price_mask(a,None,hi))
        params=dict(rsi_min="none" if rsi is None else rsi,price_max="none" if hi is None else hi)
        for group in (*groups,"Combined"):
            v=t if group=="Combined" else t[t.universe==group]
            for scope,u in slices(v).items():
                rows.append(dict(**params,universe=group,scope=scope,**stats(u)))
            closed=v[v.status=="closed"]
            for year in range(int(START[:4]),int(END[:4])+1):
                u=closed[closed.entry_date.str.startswith(str(year))]
                yearly.append(dict(**params,universe=group,entry_year=year,**stats(u)))
        if rsi==65 and hi==1000:
            details.append(t)
    OUT.mkdir(exist_ok=True)
    s=pd.DataFrame(rows)
    s.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(OUT/f"{PREFIX}_rsi65_1000_trades.csv",index=False)
    a.to_csv(OUT/f"{PREFIX}_candidates.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    # Compare the frozen long reference and the mirrored short, on the same scopes.
    old=pd.read_csv(OUT/"dc_long_price_sweep_summary.csv")
    long=old[(old.rsi_max.astype(str)=="35")&(old.price_min.astype(str)=="none")&(old.price_max.astype(str)=="1000")].copy()
    short=s[(s.rsi_min==65)&(s.price_max==1000)&(s.universe=="Combined")].copy()
    assert len(long)==len(short)==5, (len(long),len(short))
    comparison=pd.concat([long.assign(side="DC long"),short.assign(side="GC short")],ignore_index=True)
    comparison.to_csv(OUT/f"{PREFIX}_comparison.csv",index=False)
    cols=["rsi_min","price_max","trades","pnl_yen","mean_return_pct","win_rate_pct","profit_factor","worst_return_pct","peak_positions"]
    print(s[(s.scope=="closed_only")&(s.universe=="Combined")][cols].to_string(index=False),flush=True)

if __name__=="__main__":
    main()
