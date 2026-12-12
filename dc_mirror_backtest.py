"""Mirror frozen long rule B into a short trend-following strategy."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_short_analysis import describe, label

OUT = Path("results")
TARGETS = {"A":None,"B":5,"C":10,"D":15}
SPLIT = "2025-01-01"
FIELDS = ["ticker","dc_date","signal_date","entry_date","exit_date","entry_price","exit_price",
          "breakout_line","dc_high","dc_di_diff","signal_di_diff","entry_gap_pct",
          "status","exit_reason","holding_sessions","return_pct","pnl_yen","mfe_pct","mae_pct","mfe_sessions"]

def simulate_mirror(d,ticker,eligible,signal_ok,spread,target):
    # Direct reflection of di_sweep.simulate_long, including watch expiry and retry.
    watch = pending = pos = None
    records = []
    counts = dict(watches=0,breakout_signals=0,failed_open=0,entries=0,
                  removed_gc=0,removed_ma=0,removed_high=0,expired=0)
    dates = d.Date.to_numpy()
    op,hi,lo,cl,ma,prior = [d[k].to_numpy(float) for k in ("Open","High","Low","Close","MA25","PriorLow")]
    gc,dc = d.GC.to_numpy(),d.DC.to_numpy()
    def finish(i,price,reason):
        e,p = pos["entry_index"],pos["entry_price"]
        # Do not include post-exit extrema on GC/target exit days.
        end = i+1 if reason=="open_marked" else i
        lows = np.r_[p,lo[e:end],price]
        highs = np.r_[p,hi[e:end],price]
        days = np.r_[0,np.arange(e,end)-e,i-e]
        r = 1-price/p
        records.append(dict(ticker=ticker,dc_date=pos["dc_date"],signal_date=pos["signal_date"],
            entry_date=dates[e],exit_date=dates[i],entry_price=p,exit_price=price,
            breakout_line=pos["line"],dc_high=pos["dc_high"],dc_di_diff=pos["dc_di_diff"],
            signal_di_diff=pos["signal_di_diff"],entry_gap_pct=100*(1-p/pos["line"]),
            status="open_marked" if reason=="open_marked" else "closed",exit_reason=reason,
            holding_sessions=i-e,return_pct=100*r,pnl_yen=NOTIONAL*r,
            mfe_pct=100*(1-lows.min()/p),mae_pct=100*(1-highs.max()/p),
            mfe_sessions=int(days[np.argmin(lows)])))
    for i in range(len(d)):
        if pos is not None and pos["exit_pending"]:
            finish(i,op[i],"GC")
            pos = None
        if pending is not None:
            if pos is None and pending["line"]*.97 <= op[i] < pending["line"]:
                pos = dict(**pending,entry_index=i,entry_price=op[i],exit_pending=False)
                watch = None
                counts["entries"]+=1
            else:
                counts["failed_open"]+=1
            pending = None
        if pos is not None:
            if target is not None and lo[i] <= pos["entry_price"]*(1-target/100):
                limit = pos["entry_price"]*(1-target/100)
                finish(i,min(op[i],limit),"target")
                pos = None
            else:
                if gc[i]:
                    pos["exit_pending"]=True
                continue
        if gc[i]:
            if watch is not None:
                counts["removed_gc"]+=1
            watch = None
        if dc[i]:
            watch = None
            if eligible[i]:
                watch = dict(start=i,dc_date=dates[i],line=prior[i],dc_high=hi[i],
                             dc_di_diff=float(spread[i]),above_ma=0,above_high=0)
                counts["watches"]+=1
        if watch is not None:
            age=i-watch["start"]
            watch["above_ma"]=watch["above_ma"]+1 if cl[i]>ma[i] else 0
            watch["above_high"]=watch["above_high"]+1 if cl[i]>watch["dc_high"] else 0
            if age>20 or watch["above_ma"]>=3 or watch["above_high"]>=3:
                key="expired" if age>20 else ("removed_ma" if watch["above_ma"]>=3 else "removed_high")
                counts[key]+=1
                watch=None
            else:
                if 1<=age<=20 and cl[i]<watch["line"] and signal_ok[i]:
                    pending=dict(dc_date=watch["dc_date"],signal_date=dates[i],line=watch["line"],
                        dc_high=watch["dc_high"],dc_di_diff=watch["dc_di_diff"],signal_di_diff=float(spread[i]))
                    counts["breakout_signals"]+=1
                if age==20:
                    counts["expired"]+=1
                    watch=None
    if pos is not None:
        finish(len(d)-1,cl[-1],"open_marked")
    return records,counts

def metrics(t):
    m=describe(t)
    w,l=t[t.pnl_yen>0],t[t.pnl_yen<0]
    return dict(**m,wins=len(w),losses=len(l),flat=len(t)-len(w)-len(l),
                gross_profit_yen=round(w.pnl_yen.sum(),2),gross_loss_yen=round(-l.pnl_yen.sum(),2),
                avg_profit_yen=w.pnl_yen.mean(),avg_loss_yen=-l.pnl_yen.mean(),
                gc_exits=int((t.exit_reason=="GC").sum()),mean_mfe_pct=t.mfe_pct.mean(),
                median_mfe_sessions=t.mfe_sessions.median())

def self_test():
    # DC on day 0; no entry on DC itself; day 1 DI fails; day 2 confirms;
    # day 3 open fails; day 3 close confirms again; day 4 opens exactly 3% below line.
    d=pd.DataFrame(dict(Date=[f"2024-01-{i:02d}" for i in range(1,9)],
        Open=[101,99,98,96,97,90,96,85],High=[103,101,100,99,98,96,99,90],
        Low=[98,97,96,94,94,88,92,80],Close=[99,98,97,98,96,94,98,86],
        MA25=[102]*8,PriorLow=[100]*8,GC=[False]*6+[True,False],DC=[True]+[False]*7))
    spread=np.array([25,10,20,20,20,20,20,20])
    rr,counts=simulate_mirror(d,"TEST",d.DC.to_numpy(),spread>=17.5,spread,None)
    assert len(rr)==1 and rr[0]["entry_date"]==d.Date.iloc[4] and rr[0]["exit_date"]==d.Date.iloc[7]
    assert rr[0]["exit_price"]==85 and counts["failed_open"]==1
    rr,_=simulate_mirror(d,"TEST",d.DC.to_numpy(),spread>=17.5,spread,5)
    assert len(rr)==1 and rr[0]["exit_price"]==90 and rr[0]["exit_reason"]=="target"
    # Day 6 GC confirms; day 7 open has priority even if intraday low hits target.
    rr,_=simulate_mirror(d,"TEST",d.DC.to_numpy(),spread>=17.5,spread,15)
    assert rr[0]["exit_price"]==85 and rr[0]["exit_reason"]=="GC"
    # DC itself cannot trigger breakout. Three closes above MA25 remove watch.
    x=d.copy()
    x.loc[1:3,"Close"]=104
    rr,_=simulate_mirror(x,"TEST",x.DC.to_numpy(),spread>=17.5,spread,None)
    assert not rr
    print("Synthetic mirror tests passed",flush=True)

def main():
    self_test()
    OUT.mkdir(exist_ok=True)
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]):
        raise ValueError("Overlapping universes")
    records,coverage,counters=[],[],[]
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
            d["PriorLow"]=d.Low.shift().rolling(20).min()
            spread=-di_spread(d)
            # Match historical rule B's DI implementation and finite ADX warm-up
            # only; there is no ADX threshold.
            eligible=d.DC.to_numpy() & (d.Turnover20>=100_000_000).to_numpy() & np.isfinite(d.PriorLow.to_numpy()) & (d.PriorLow.to_numpy()>0) & np.isfinite(d.ADX.to_numpy()) & (spread>=22.5)
            for rule,target in TARGETS.items():
                rr,count=simulate_mirror(d,ticker,eligible,spread>=17.5,spread,target)
                records.extend(dict(universe=group,rule=rule,target_pct=label(target),**r) for r in rr)
                counters.append(dict(universe=group,rule=rule,ticker=ticker,eligible_dc=int(eligible.sum()),**count))
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    t=pd.DataFrame(records,columns=["universe","rule","target_pct"]+FIELDS)
    if t.empty:
        raise RuntimeError("No trades")
    counts=pd.DataFrame(counters)
    summary,yearly,split=[],[],[]
    for group in [*groups,"Combined"]:
        u=t if group=="Combined" else t[t.universe==group]
        uc=counts if group=="Combined" else counts[counts.universe==group]
        for rule,target in TARGETS.items():
            a=u[u.rule==rule]
            c=a[a.status=="closed"]
            meta=dict(universe=group,rule=rule,target_pct=label(target))
            totals=uc[uc.rule==rule].drop(columns=["universe","rule","ticker"]).sum().to_dict()
            for scope,x in (("all_marked",a),("closed_only",c)):
                summary.append(dict(**meta,scope=scope,**metrics(x),**totals))
            for year in range(int(START[:4]),int(END[:4])+1):
                yearly.append(dict(**meta,entry_year=year,**metrics(c[c.entry_date.str.startswith(str(year))])))
            for period,x in (("early",c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]),("late",c[c.entry_date>=SPLIT])):
                split.append(dict(**meta,period=period,**metrics(x)))
    for suffix,rows in (("summary",summary),("yearly",yearly),("split",split),("coverage",coverage),("watch_counts",counters)):
        pd.DataFrame(rows).to_csv(OUT/f"dc_mirror_{suffix}.csv",index=False)
    t.to_csv(OUT/"dc_mirror_trades.csv",index=False)
    s=pd.DataFrame(summary)
    print(s[s.scope=="all_marked"][["universe","rule","target_pct","trades","gross_profit_yen","gross_loss_yen","pnl_yen","profit_factor","worst_return_pct"]].to_string(index=False))

if __name__=="__main__":
    main()
