"""GC long: compare DI14 vs RSI14 at GC and breakout, using frozen B rules.
A/G controls; B/C/E/F each sweep eight RSI bands; D all 64 pairs.
Daily OHLC only; no midday fills. Fixed 200k per trade, no capital cap or costs.
"""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread, simulate_long
from dc_ma5_unfiltered import rsi14
from small500_comparison import START, END, UNIVERSES, COLS, load_codes
from b_entry_extension import summarize

OUT = Path("results")
PREFIX = "gc_rsi_di_comparison"
BANDS = {f"RSI{n}+": (n,100) for n in (50,55,60,65,70)}
BANDS.update({f"RSI{n}-70":(n,70) for n in (50,55,60)})
RULES = [("A","DI22.5","DI17.5"),("G","none","none")]
for r in BANDS:
    RULES.extend([("B",r,"DI17.5"),("C","DI22.5",r),
                  ("E",r,"none"),("F","none",r)])
RULES += [("D",a,b) for a,b in product(BANDS, repeat=2)]
CAL = pd.date_range(START,END)
YEARS = sorted(set(CAL.year))
TRADE_COLS = ["universe","pattern","gc_filter","breakout_filter","ticker","gc_date",
              "signal_date","entry_date","exit_date","entry_price","exit_price","status",
              "holding_sessions","return_no_half","gc_rsi","signal_rsi","gc_di","signal_di"]

def simulate(d, ticker, eligible, signal_ok):
    # Equivalent to di_sweep.simulate_long; skip idle/holding sessions.
    # Return trade rows, actual watch-start indices and active watch-day indices.
    dates = d.Date.to_numpy()
    op, lo, cl, ma, line = [d[c].to_numpy(float) for c in
                           ("Open","Low","Close","MA25","PriorHigh")]
    gc, dc = d.GC.to_numpy(), d.DC.to_numpy()
    starts = np.flatnonzero(eligible)
    ends = np.flatnonzero(dc)
    n = len(d)
    i = 0
    watch = pending = None
    records, watched, active = [], [], []
    while i < n:
        if pending is not None:
            g,s = pending
            pending = None
            if line[g] < op[i] <= line[g]*1.03:
                k = np.searchsorted(ends,i)
                z = int(ends[k])+1 if k<len(ends) else n
                closed = z<n
                e = z if closed else n-1
                price = op[e] if closed else cl[e]
                records.append(dict(ticker=ticker,gc_date=dates[g],signal_date=dates[s],
                    entry_date=dates[i],exit_date=dates[e],entry_price=op[i],exit_price=price,
                    status="closed" if closed else "open_marked",holding_sessions=e-i,
                    return_no_half=price/op[i]-1, entry_index=i, exit_index=e,
                    gc_index=g, signal_index=s))
                watch = None
                i = z
                continue
        if watch is None:
            k = np.searchsorted(starts,i)
            if k == len(starts): break
            i = int(starts[k])
        if dc[i]:
            watch = None
        if gc[i]:
            watch = None
            if eligible[i]:
                watch = [i,0,0]
                watched.append(i)
        if watch is not None:
            g = watch[0]
            age = i-g
            watch[1] = watch[1]+1 if cl[i]<ma[i] else 0
            watch[2] = watch[2]+1 if cl[i]<lo[g] else 0
            if age>20 or watch[1]>=3 or watch[2]>=3:
                watch = None
            else:
                active.append(i)
                if 1<=age<=20 and cl[i]>line[g] and signal_ok[i]:
                    pending = (g,i)
                if age==20:
                    watch = None
        i += 1
    return records, watched, active

def check_baseline(d,ticker,eligible,signal_ok,rows):
    ref = simulate_long(d,ticker,eligible,signal_ok)
    keys = ("gc_date","signal_date","entry_date","exit_date","status","holding_sessions")
    if len(ref)!=len(rows):
        raise ValueError(f"Baseline count mismatch: {ticker}")
    for a,b in zip(ref,rows):
        if any(a[k]!=b[k] for k in keys) or not np.isclose(a["return_no_half"],b["return_no_half"],rtol=0,atol=1e-12):
            raise ValueError(f"Baseline trade mismatch: {ticker}")

def init():
    return dict(watch=np.zeros(len(CAL),dtype=int),starts=np.zeros(len(CAL),dtype=int),
                positions=np.zeros(len(CAL)+1,dtype=int),pnl_delta=np.zeros(len(CAL)),
                unique={y:set() for y in YEARS})

def update(a,d,idx,rows,watched,active,ticker):
    np.add.at(a["watch"],idx[active],1)
    np.add.at(a["starts"],idx[watched],1)
    for y in set(CAL[idx[watched]].year):
        a["unique"][y].add(ticker)
    close = d.Close.to_numpy(float)
    for t in rows:
        i,e = t["entry_index"],t["exit_index"]
        closed = t["status"]=="closed"
        a["positions"][idx[i]] += 1
        a["positions"][idx[e]+(not closed)] -= 1
        prices = close[i:e+1].copy()
        prices[-1] = t["exit_price"]
        changes = np.diff(np.r_[t["entry_price"],prices])*NOTIONAL/t["entry_price"]
        np.add.at(a["pnl_delta"],idx[i:e+1],changes)

def combine(a,b):
    return {k:a[k]+b[k] for k in ("watch","starts","positions","pnl_delta")} | {
        "unique":{y:a["unique"][y]|b["unique"][y] for y in YEARS}}

def exposure(a,mask):
    p = np.cumsum(a["positions"])[:-1]
    full_equity = np.cumsum(a["pnl_delta"])
    equity = full_equity[mask]
    if len(equity):
        first = np.flatnonzero(mask)[0]
        initial = full_equity[first-1] if first else 0.0
        peak = np.maximum.accumulate(np.r_[initial,equity])
        dd = float(np.max(peak[1:]-equity))
    else: dd=0.0
    return dict(watch_starts=int(a["starts"][mask].sum()),
        peak_watched=int(a["watch"][mask].max()),
        peak_positions=int(p[mask].max()),peak_notional_yen=int(p[mask].max())*NOTIONAL,
        max_mtm_drawdown_yen=dd)

def main():
    OUT.mkdir(exist_ok=True)
    groups = {g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]):
        raise ValueError("Overlapping universes")
    assert len(RULES)==98
    for slope,expected in ((1,100),(-1,0),(0,50)):
        assert rsi14(pd.Series(100+slope*np.arange(30))).iloc[-1]==expected
    stats = {(g,*k):init() for g in groups for k in RULES}
    records=[]
    for group,codes in groups.items():
        for j,ticker in enumerate(codes,1):
            d=pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d=d.loc[d.Date.between(START,END)].sort_values("Date").reset_index(drop=True)
            if (d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any()
                or not np.isfinite(d[COLS[1:]].to_numpy(float)).all()
                or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any()):
                raise ValueError(f"Invalid OHLCV: {ticker}")
            idx=CAL.get_indexer(pd.to_datetime(d.Date))
            if (idx<0).any(): raise ValueError(f"Invalid date: {ticker}")
            d=indicators(d)
            rsi=rsi14(d.Close).to_numpy()
            di=di_spread(d)
            prior=d.PriorHigh.to_numpy()
            valid=d.GC.to_numpy() & (d.Turnover20>=1e8).to_numpy() & np.isfinite(prior) & (prior>0) & np.isfinite(d.ADX.to_numpy())
            filters={"none":np.ones(len(d),dtype=bool),"DI22.5":di>=22.5,"DI17.5":di>=17.5}
            filters.update({k:np.isfinite(rsi)&(rsi>=l)&(rsi<=h) for k,(l,h) in BANDS.items()})
            cache={}
            for k in RULES:
                pattern,gc_filter,signal_filter=k
                eligible=valid & filters[gc_filter]
                signal_ok=filters[signal_filter]
                token=(eligible.tobytes(),signal_ok.tobytes())
                if token not in cache:
                    cache[token]=simulate(d,ticker,eligible,signal_ok)
                rows,watched,active=cache[token]
                if pattern=="A": check_baseline(d,ticker,eligible,signal_ok,rows)
                update(stats[(group,*k)],d,idx,rows,watched,active,ticker)
                for t in rows:
                    g,s=t["gc_index"],t["signal_index"]
                    records.append(dict(universe=group,pattern=pattern,gc_filter=gc_filter,
                        breakout_filter=signal_filter,**{x:t[x] for x in (
                        "ticker","gc_date","signal_date","entry_date","exit_date","entry_price",
                        "exit_price","status","holding_sessions","return_no_half")},
                        gc_rsi=rsi[g],signal_rsi=rsi[s],gc_di=di[g],signal_di=di[s]))
            if j%100==0 or j==len(codes): print(f"{group}: {j}/{len(codes)}",flush=True)
    trades=pd.DataFrame(records,columns=TRADE_COLS)
    keys=["universe","pattern","gc_filter","breakout_filter","ticker","entry_date"]
    if trades.duplicated(keys).any(): raise ValueError("Duplicate trades")
    baseline=trades[trades.pattern=="A"]
    print(f"A: {len(baseline)} trades; marked P&L {baseline.return_no_half.sum()*NOTIONAL:.2f}; verified against existing simulator")
    # Historical B reference is informational, since a data refresh could change it.
    print("Historical frozen B: 1008 trades, marked P&L 6153477.73 yen")
    summaries,yearly=[],[]
    for group in [*groups,"Combined"]:
        t=trades if group=="Combined" else trades[trades.universe==group]
        for k in RULES:
            p,g,s=k
            u=t[(t.pattern==p)&(t.gc_filter==g)&(t.breakout_filter==s)]
            a=combine(stats[("TOPIX500",*k)],stats[("Small500",*k)]) if group=="Combined" else stats[(group,*k)]
            meta=dict(universe=group,pattern=p,gc_filter=g,breakout_filter=s,notional_yen=NOTIONAL)
            mask=np.ones(len(CAL),dtype=bool)
            summaries.append(dict(**meta,period_start=START,period_end=END,**summarize(u),
                **exposure(a,mask),unique_watched_tickers=len(set().union(*a["unique"].values())),
                annual_watch_starts=a["starts"].sum()/((CAL[-1]-CAL[0]).days/365.25),
                annual_trades=len(u)/((CAL[-1]-CAL[0]).days/365.25)))
            for y in YEARS:
                v=u[u.entry_date.str.startswith(str(y))]
                mask=CAL.year==y
                yearly.append(dict(**meta,year=y,**summarize(v),**exposure(a,mask),
                    unique_watched_tickers=len(a["unique"][y])))
            if not np.isclose(a["pnl_delta"].sum(),u.return_no_half.sum()*NOTIONAL,atol=.01,rtol=0):
                raise ValueError(f"MTM mismatch {group} {k}")
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    trades.to_csv(OUT/f"{PREFIX}_trades.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(summary[summary.universe=="Combined"].sort_values("closed_pnl_yen",ascending=False).head(25).to_string(index=False))

if __name__=="__main__":
    main()
