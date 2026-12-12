"""DC + directional DI, no breakout; 8 x 5 x 6 parameter sweep."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_short_analysis import label, describe

OUT = Path("results")
DI = (None,10,15,17.5,20,22.5,25,30)
CAPS = (None,1,2.5,5,7.5)
TARGETS = (None,2,3,5,10,15)
SPLIT = "2025-01-01"

def gap_ok(gap,cap):
    # No cap = genuinely unfiltered opening price, including above MA25.
    # A numeric cap requires 0 < downward deviation <= cap.
    return np.ones_like(gap,dtype=bool) if cap is None else (gap>0)&(gap<=cap+1e-9)

def candidates(d,ticker):
    op,hi,lo,cl,ma = [d[k].to_numpy(float) for k in ("Open","High","Low","Close","MA25")]
    dates=d.Date.to_numpy()
    spread=-di_spread(d)
    gc=np.flatnonzero(d.GC.to_numpy())
    # Keep the same warm-up as the previous mirrored experiment; no ADX cutoff.
    eligible=d.DC.to_numpy() & (d.Turnover20.to_numpy()>=100_000_000) & np.isfinite(d.ADX.to_numpy()) & np.isfinite(spread) & np.isfinite(ma) & (ma>0)
    records=[]
    for s in np.flatnonzero(eligible):
        e=s+1
        if e>=len(d):
            continue
        p=op[e]
        gpos=np.searchsorted(gc,e,side="left")
        g=int(gc[gpos]) if gpos<len(gc) else len(d)
        gc_closed=g+1<len(d)
        gc_end=g+1 if gc_closed else len(d)-1
        last_intra=gc_end-1 if gc_closed else gc_end
        for target in TARGETS:
            end=gc_end
            price=op[end] if gc_closed else cl[end]
            reason="GC" if gc_closed else "open_marked"
            if target is not None:
                limit=p*(1-target/100)
                hits=np.flatnonzero(lo[e:last_intra+1]<=limit)
                if len(hits):
                    end=e+int(hits[0])
                    price=min(op[end],limit)
                    reason="target"
            closed=reason!="open_marked"
            # GC next-open exit takes priority. For a target exit the intraday
            # path is unknown: do not include that day's full high/low.
            last=end if not closed else end-1
            lows=np.r_[p,lo[e:last+1],price]
            highs=np.r_[p,hi[e:last+1],price]
            days=np.r_[0,np.arange(e,last+1)-e,end-e]
            ret=1-price/p
            records.append(dict(ticker=ticker,dc_index=int(s),entry_index=e,
                blocked_until=end if closed else len(d),dc_date=dates[s],entry_date=dates[e],exit_date=dates[end],
                entry_price=p,exit_price=price,dc_ma25=ma[s],di_diff_pct=spread[s],
                entry_gap_pct=100*(1-p/ma[s]),target_pct=label(target),
                status="closed" if closed else "open_marked",exit_reason=reason,
                holding_sessions=end-e,return_pct=100*ret,pnl_yen=NOTIONAL*ret,
                mfe_pct=100*(1-lows.min()/p),mae_pct=100*(1-highs.max()/p),
                mfe_sessions=int(days[np.argmin(lows)])))
    return records

def select_trades(a,di,cap):
    gap=a.entry_gap_pct.to_numpy(float)
    spread=a.di_diff_pct.to_numpy(float)
    mask=gap_ok(gap,cap)
    if di is not None:
        mask &= spread>=di
    # Equality in moving averages can cause consecutive DC signals before a GC.
    # Enforce one open short per ticker, AFTER applying each rule's filters.
    ticker=a.ticker.to_numpy()
    signal=a.dc_index.to_numpy(int)
    end=a.blocked_until.to_numpy(int)
    chosen=[]
    previous=None
    blocked=-1
    for k in np.flatnonzero(mask):
        if ticker[k]!=previous:
            previous=ticker[k]
            blocked=-1
        if signal[k]<blocked:
            continue
        chosen.append(k)
        blocked=end[k]
    return a.iloc[chosen]

def metrics(t):
    m=describe(t)
    w,l=t[t.pnl_yen>0],t[t.pnl_yen<0]
    return dict(**m,wins=len(w),losses=len(l),flat=len(t)-len(w)-len(l),
        gross_profit_yen=round(w.pnl_yen.sum(),2),gross_loss_yen=round(-l.pnl_yen.sum(),2),
        avg_profit_yen=w.pnl_yen.mean(),avg_loss_yen=-l.pnl_yen.mean(),
        gc_exits=int((t.exit_reason=="GC").sum()),mean_mfe_pct=t.mfe_pct.mean(),
        median_mfe_sessions=t.mfe_sessions.median())

def self_test():
    assert gap_ok(np.array([-1.,0.,1.,2.5,3.]),None).tolist()==[True]*5
    assert gap_ok(np.array([-1.,0.,1.,2.5,3.]),2.5).tolist()==[False,False,True,True,False]
    a=pd.DataFrame(dict(ticker=["A","A","A","B"],dc_index=[1,3,5,1],blocked_until=[5,8,9,4],
        entry_gap_pct=[-1,1,1,1],di_diff_pct=[25,20,25,25]))
    assert select_trades(a,None,None).index.tolist()==[0,2,3]
    assert select_trades(a,None,2.5).index.tolist()==[1,3]
    assert select_trades(a,22.5,2.5).index.tolist()==[2,3]
    # Test next-open GC priority versus target, opening gap and entry-day target.
    d=pd.DataFrame(dict(Date=[f"2024-01-{i:02d}" for i in range(1,7)],
        Open=[101,100,94,98,100,80],High=[105,101,100,100,102,90],
        Low=[99,97,92,95,96,70],Close=[100,98,96,99,101,81],
        MA25=[102]*6,ADX=[25]*6,Turnover20=[1e9]*6,
        DC=[True,False,False,False,False,False],GC=[False,False,False,False,True,False]))
    # Stub DI on the short synthetic frame, where 14-day DI cannot exist.
    global di_spread
    saved=di_spread
    try:
        di_spread=lambda x: np.full(len(x),-25.0)
        rows={r["target_pct"]:r for r in candidates(d,"TEST")}
    finally:
        di_spread=saved
    assert rows["none"]["exit_reason"]=="GC" and rows["none"]["exit_price"]==80
    assert rows["2"]["exit_reason"]=="target" and rows["2"]["exit_price"]==98
    assert rows["5"]["exit_reason"]=="target" and rows["5"]["exit_price"]==94
    assert rows["15"]["exit_reason"]=="GC" and rows["15"]["exit_price"]==80
    print("Synthetic filter and exit tests passed",flush=True)

def main():
    self_test()
    OUT.mkdir(exist_ok=True)
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]):
        raise ValueError("Overlapping universes")
    records,coverage=[],[]
    for group,codes in groups.items():
        for i,ticker in enumerate(codes,1):
            d=pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d=d.sort_values("Date").reset_index(drop=True)
            if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any() or not d.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise ValueError(f"Invalid data: {ticker}")
            d=d.loc[d.Date.between(START,END)].reset_index(drop=True)
            if d.empty or not np.isfinite(d[COLS[1:]].to_numpy(float)).all() or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any():
                raise ValueError(f"Invalid OHLCV: {ticker}")
            coverage.append(dict(universe=group,ticker=ticker,rows=len(d),first=d.Date.iloc[0],last=d.Date.iloc[-1]))
            d=indicators(d)
            records.extend(dict(universe=group,**r) for r in candidates(d,ticker))
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    t=pd.DataFrame(records)
    if t.empty:
        raise RuntimeError("No candidates")
    t=t.sort_values(["ticker","dc_index","target_pct"]).reset_index(drop=True)
    summary,yearly,split=[],[],[]
    for group in [*groups,"Combined"]:
        u=t if group=="Combined" else t[t.universe==group]
        for target in TARGETS:
            a=u[u.target_pct==label(target)]
            for di,cap in product(DI,CAPS):
                x=select_trades(a,di,cap)
                c=x[x.status=="closed"]
                meta=dict(universe=group,di_min=label(di),gap_cap_pct=label(cap),target_pct=label(target))
                for scope,b in (("all_marked",x),("closed_only",c)):
                    summary.append(dict(**meta,scope=scope,**metrics(b)))
                for year in range(int(START[:4]),int(END[:4])+1):
                    yearly.append(dict(**meta,entry_year=year,**metrics(c[c.entry_date.str.startswith(str(year))])))
                for period,b in (("early",c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]),("late",c[c.entry_date>=SPLIT])):
                    split.append(dict(**meta,period=period,**metrics(b)))
        print(f"Finished {group} grid",flush=True)
    s=pd.DataFrame(summary)
    assert len(s)==3*240*2
    ranked=s[(s.universe=="Combined")&(s.scope=="all_marked")].sort_values(["mean_return_pct","trades"],ascending=[False,False])
    # Include explicit anchor and the ten highest expectancy rules with >=100 trades.
    anchor=ranked[(ranked.di_min=="22.5")&(ranked.gap_cap_pct=="none")]
    top=ranked[ranked.trades>=100].head(10)
    chosen=pd.concat([anchor,top]).drop_duplicates(["di_min","gap_cap_pct","target_pct"])
    detailed=[]
    for r in chosen.itertuples(index=False):
        di=None if r.di_min=="none" else float(r.di_min)
        cap=None if r.gap_cap_pct=="none" else float(r.gap_cap_pct)
        a=select_trades(t[t.target_pct==r.target_pct],di,cap).copy()
        a.insert(0,"gap_cap_pct",r.gap_cap_pct)
        a.insert(0,"di_min",r.di_min)
        assert len(a)==r.trades and abs(a.pnl_yen.sum()-r.pnl_yen)<=.02
        detailed.append(a)
    for suffix,rows in (("summary",s),("yearly",pd.DataFrame(yearly)),("split",pd.DataFrame(split)),
                        ("coverage",pd.DataFrame(coverage)),("ranked",ranked)):
        rows.to_csv(OUT/f"dc_di_{suffix}.csv",index=False)
    pd.concat(detailed,ignore_index=True).to_csv(OUT/"dc_di_selected_trades.csv",index=False)
    # All unfiltered candidates can reconstruct every setting; compress to avoid a large Git blob.
    t.to_csv(OUT/"dc_di_candidates.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cols=["di_min","gap_cap_pct","target_pct","trades","pnl_yen","mean_return_pct","profit_factor"]
    print("Anchor DI 22.5, no gap filter:",flush=True)
    print(anchor[cols].to_string(index=False))
    print("Top expectancy, >=100 trades:",flush=True)
    print(top[cols].to_string(index=False))

if __name__=="__main__":
    main()
