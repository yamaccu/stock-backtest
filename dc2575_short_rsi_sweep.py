"""MA25/MA75 death-cross short; RSI14 filters and exit horizon comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import NOTIONAL
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_ma5_unfiltered import rsi14
from dc_long_entry_filters import exposure, slices
from dc_long_exit_stop import metrics
from dc_long_price_sweep import peak_cash

OUT=Path("results")
PREFIX="dc2575_short_rsi_sweep"
CUTS=list(range(30,71,5))
EXITS={"gc2575":None,"hold5":5,"hold10":10,"hold20":20}
COLUMNS=["universe","ticker","signal_date","entry_date","exit_date","exit_rule","status",
         "exit_reason","entry_price","exit_price","holding_sessions","return_pct","pnl_yen","rsi"]

def signals(d):
    m25=d.Close.rolling(25).mean()
    m75=d.Close.rolling(75).mean()
    d["DC2575"]=(m25<m75)&(m25.shift()>=m75.shift())
    d["GC2575"]=(m25>m75)&(m25.shift()<=m75.shift())
    d["Turnover20"]=(d.Close*d.Volume).rolling(20).mean()
    d["rsi"]=rsi14(d.Close)
    return d

def candidates(d,ticker,universe):
    n=len(d)
    gc=np.flatnonzero(d.GC2575.to_numpy())
    valid=d.DC2575 & (d.Turnover20>=100_000_000) & np.isfinite(d.rsi)
    dates=d.Date.to_numpy()
    op=d.Open.to_numpy(float)
    cl=d.Close.to_numpy(float)
    records=[]
    for s in np.flatnonzero(valid.to_numpy()):
        e=int(s)+1
        if e>=n:
            continue
        k=np.searchsorted(gc,e)
        g=int(gc[k])+1 if k<len(gc) else n
        for rule,h in EXITS.items():
            target=g if h is None else e+h
            closed=target<n
            z=target if closed else n-1
            p0=op[e]
            p1=op[z] if closed else cl[z]
            ret=100*(1-p1/p0)
            records.append(dict(universe=universe,ticker=ticker,signal_date=dates[s],
                entry_date=dates[e],exit_date=dates[z],exit_rule=rule,
                status="closed" if closed else "open_marked",
                exit_reason=rule if closed else "open_marked",entry_price=p0,
                exit_price=p1,holding_sessions=z-e,return_pct=ret,pnl_yen=NOTIONAL*ret/100,
                rsi=float(d.rsi.iloc[s])))
    return records

def select(a):
    # Apply RSI filter first; allow later signals if an earlier one was rejected.
    # Never hold overlapping shorts of one ticker under one strategy.
    keep=[]
    last={}
    for r in a.itertuples():
        prev=last.get(r.ticker)
        if prev is not None and (prev[1]=="open_marked" or r.entry_date<prev[0]):
            continue
        keep.append(r.Index)
        last[r.ticker]=(r.exit_date,r.status)
    return a.loc[keep]

def masks(a):
    x=a.rsi
    yield "none","baseline",np.ones(len(a),dtype=bool)
    for k in CUTS:
        yield f"<={k}","upper",x<=k
        yield f">={k}","lower",x>=k
    yield "<30","band",x<30
    for l,h in zip(CUTS,CUTS[1:]):
        yield f"[{l},{h})","band",(x>=l)&(x<h)
    yield ">=70","band",x>=70

def stats(t):
    peak=exposure(t)
    return dict(**metrics(t),peak_positions=peak,peak_notional_yen=peak*NOTIONAL,
        peak_100share_entry_notional_yen=peak_cash(t,100),
        pnl_100shares_yen=(100*(t.entry_price-t.exit_price)).sum())

def self_test():
    # Verify both MA crosses on a deterministic falling then rising path.
    c=pd.Series(np.r_[np.arange(100,200),np.arange(200,50,-1),np.arange(50,250)])
    d=signals(pd.DataFrame(dict(Close=c,Volume=1e7)))
    assert d.DC2575.sum()==1 and d.GC2575.sum()==1
    d=pd.DataFrame(dict(Date=pd.date_range("2025-01-01",periods=10).strftime("%Y-%m-%d"),
        Open=[100,100,105,100,90,100,95,100,100,100],
        Close=[100,100,100,90,90,100,95,100,100,110],
        DC2575=[True,False,True,False,False,False,False,False,False,False],
        GC2575=[False,False,False,True,False,False,False,False,False,False],
        Turnover20=[1e8]*10,rsi=[30,50,55,50,50,50,50,50,50,50]))
    a=pd.DataFrame(candidates(d,"TEST","TEST"))
    g=a[a.exit_rule=="gc2575"]
    assert len(g)==2 and len(select(g))==1
    assert np.isclose(g.iloc[0].return_pct,10)
    assert g.iloc[0].entry_date==d.Date.iloc[1] and g.iloc[0].exit_date==d.Date.iloc[4]
    assert len(select(g[g.rsi>=55]))==1
    h=a[(a.exit_rule=="hold5")&(a.signal_date==d.Date.iloc[0])].iloc[0]
    assert h.holding_sessions==5 and h.exit_date==d.Date.iloc[6] and np.isclose(h.return_pct,5)
    h=a[(a.exit_rule=="hold20")&(a.signal_date==d.Date.iloc[0])].iloc[0]
    assert h.status=="open_marked" and np.isclose(h.return_pct,-10)
    print("Cross, timing, RSI filter, overlap and short return tests passed.",flush=True)

def main():
    self_test()
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"])&set(groups["Small500"]):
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
            records.extend(candidates(signals(d),ticker,group))
            if i%100==0 or i==len(codes):
                print(group,i,len(codes),flush=True)
    a=pd.DataFrame(records,columns=COLUMNS).sort_values(["ticker","signal_date"]).reset_index(drop=True)
    rows,yearly,details=[],[],[]
    for rule in EXITS:
        b=a[a.exit_rule==rule]
        for label,kind,mask in masks(b):
            t=select(b.loc[mask])
            params=dict(exit_rule=rule,rsi_rule=label,rsi_kind=kind)
            for group in (*groups,"Combined"):
                v=t if group=="Combined" else t[t.universe==group]
                for scope,u in slices(v).items():
                    rows.append(dict(**params,universe=group,scope=scope,**stats(u)))
                closed=v[v.status=="closed"]
                for year in range(int(START[:4]),int(END[:4])+1):
                    u=closed[closed.entry_date.str.startswith(str(year))]
                    yearly.append(dict(**params,universe=group,entry_year=year,**stats(u)))
            if kind in ("baseline","band"):
                details.append(t.assign(rsi_rule=label,rsi_kind=kind))
    OUT.mkdir(exist_ok=True)
    s=pd.DataFrame(rows)
    s.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    a.to_csv(OUT/f"{PREFIX}_candidates.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(details,ignore_index=True).to_csv(OUT/f"{PREFIX}_trades.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cols=["exit_rule","rsi_rule","trades","pnl_yen","mean_return_pct","win_rate_pct","profit_factor","worst_return_pct","peak_positions"]
    v=s[(s.universe=="Combined")&(s.scope=="closed_only")]
    print(v[cols].to_string(index=False),flush=True)

if __name__=="__main__":
    main()
