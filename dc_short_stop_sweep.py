"""DC short stop-loss sweep, frozen 2.5% gap cap and 5% full take-profit."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_short_analysis import simulate_short, describe, label

OUT = Path("results")
CAP, TARGET = 2.5, 5.0
STOPS = (None, 2, 3, 4, 5, 7.5)
SPLIT = "2025-01-01"
RULES = [(None,"stop_first")] + [(s,p) for s in STOPS[1:] for p in ("stop_first","target_first")]

def intraday_exit(op, hi, lo, limit, stop, policy):
    # Opening gaps have a known ordering. Only if the open lies between
    # both thresholds and both are touched intraday is ordering ambiguous.
    if op <= limit:
        return op, "target", False
    if stop is not None and op >= stop:
        return op, "stop", False
    hit_target = lo <= limit
    hit_stop = stop is not None and hi >= stop
    if hit_target and hit_stop:
        return (stop,"stop",True) if policy=="stop_first" else (limit,"target",True)
    if hit_stop:
        return stop,"stop",False
    if hit_target:
        return limit,"target",False
    return None

def run(d, ticker, stop_pct, policy):
    dates = d.Date.to_numpy()
    op, hi, lo, cl, ma = [d[k].to_numpy(float) for k in ("Open","High","Low","Close","MA25")]
    gc = np.flatnonzero(d.GC.to_numpy())
    eligible = d.DC & (d.ADX>=20) & (d.Turnover20>=100_000_000) & d.MA75up & (d.MA75>0) & (d.MA25/d.MA75>=1.07)
    records = []
    blocked_until = -1
    for s in np.flatnonzero(eligible.to_numpy()):
        if s < blocked_until or s+1>=len(d):
            continue
        e = s+1
        p = op[e]
        if not ma[s]*(1-CAP/100)<=p<ma[s]:
            continue
        j = np.searchsorted(gc,e,side="left")
        g = int(gc[j]) if j<len(gc) else len(d)
        closed = g+1<len(d)
        end = g+1 if closed else len(d)-1
        price = op[end] if closed else cl[end]
        reason = "GC" if closed else "open_marked"
        limit = p*(1-TARGET/100)
        stop = p*(1+stop_pct/100) if stop_pct is not None else None
        ambiguous = False
        # GC next-open exit has priority; do not use its intraday range.
        for i in range(e,end if closed else end+1):
            hit = intraday_exit(op[i],hi[i],lo[i],limit,stop,policy)
            if hit is not None:
                price,reason,ambiguous = hit
                end,closed = i,True
                break
        ret = 1-price/p
        records.append(dict(ticker=ticker,dc_date=dates[s],entry_date=dates[e],
            exit_date=dates[end],entry_price=p,exit_price=price,
            status="closed" if closed else "open_marked",exit_reason=reason,
            holding_sessions=end-e,return_pct=100*ret,pnl_yen=NOTIONAL*ret,
            entry_gap_pct=100*(1-p/ma[s]),ambiguous=ambiguous,
            stop_gap=reason=="stop" and price>stop+1e-9 if stop is not None else False))
        blocked_until = end if closed else len(d)
    return records

def metrics(t):
    m = describe(t)
    w,l = t[t.pnl_yen>0],t[t.pnl_yen<0]
    m.update(wins=len(w),losses=len(l),flat=len(t)-len(w)-len(l),
        gross_profit_yen=round(w.pnl_yen.sum(),2),gross_loss_yen=round(-l.pnl_yen.sum(),2),
        avg_profit_yen=w.pnl_yen.mean(),avg_loss_yen=-l.pnl_yen.mean(),
        stop_exits=int((t.exit_reason=="stop").sum()),gc_exits=int((t.exit_reason=="GC").sum()),
        ambiguous_count=int(t.ambiguous.sum()),stop_gap_count=int(t.stop_gap.sum()))
    return m

def check_baseline(d,ticker,rr):
    old=simulate_short(d,ticker,CAP,TARGET)
    if len(old)!=len(rr):
        raise RuntimeError(f"Baseline count differs: {ticker}")
    for a,b in zip(old,rr):
        if any(a[k]!=b[k] for k in ("entry_date","exit_date","exit_reason","status")) or abs(a["pnl_yen"]-b["pnl_yen"])>1e-6:
            raise RuntimeError(f"Baseline trade differs: {ticker} {a['entry_date']}")

def self_test():
    assert intraday_exit(100,104,94,95,103,"stop_first")== (103,"stop",True)
    assert intraday_exit(100,104,94,95,103,"target_first")== (95,"target",True)
    assert intraday_exit(105,106,93,95,103,"target_first")== (105,"stop",False)
    assert intraday_exit(93,106,92,95,103,"stop_first")== (93,"target",False)
    assert intraday_exit(100,102,96,95,103,"stop_first") is None
    assert intraday_exit(100,104,96,95,103,"stop_first")== (103,"stop",False)
    assert intraday_exit(100,102,94,95,None,"stop_first")== (95,"target",False)
    print("Synthetic fill tests passed",flush=True)

def main():
    self_test()
    OUT.mkdir(exist_ok=True)
    universes={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(universes["TOPIX500"]) & set(universes["Small500"]):
        raise ValueError("Overlapping universes")
    records,coverage=[],[]
    for group,codes in universes.items():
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
            for stop,policy in RULES:
                rr=run(d,ticker,stop,policy)
                if stop is None:
                    check_baseline(d,ticker,rr)
                records.extend(dict(universe=group,stop_pct=label(stop),policy=policy,**x) for x in rr)
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    t=pd.DataFrame(records)
    if t.empty:
        raise RuntimeError("No trades")
    old=pd.read_csv(OUT/"dc_short_summary.csv",dtype={"gap_cap_pct":str,"target_pct":str})
    summary,yearly,split,checks=[],[],[],[]
    for group in [*universes,"Combined"]:
        u=t if group=="Combined" else t[t.universe==group]
        base=u[u.stop_pct=="none"]
        ref=old[(old.universe==group)&(old.gap_cap_pct=="2.5")&(old.target_pct=="5")]
        if len(ref)!=1:
            raise RuntimeError(f"Missing prior reference: {group}")
        ref=ref.iloc[0]
        match=len(base)==int(ref.trades) and abs(base.pnl_yen.sum()-float(ref.pnl_yen))<=.02
        checks.append(dict(universe=group,matched=match,prior_trades=int(ref.trades),new_trades=len(base),prior_pnl_yen=ref.pnl_yen,new_pnl_yen=round(base.pnl_yen.sum(),2)))
        if not match:
            raise RuntimeError(f"Historical baseline mismatch: {group}")
        for stop,policy in RULES:
            a=u[(u.stop_pct==label(stop))&(u.policy==policy)]
            c=a[a.status=="closed"]
            meta=dict(universe=group,gap_cap_pct=CAP,target_pct=TARGET,stop_pct=label(stop),policy=policy)
            for scope,x in (("all_marked",a),("closed_only",c)):
                summary.append(dict(**meta,scope=scope,**metrics(x)))
            for year in range(int(START[:4]),int(END[:4])+1):
                yearly.append(dict(**meta,entry_year=year,**metrics(c[c.entry_date.str.startswith(str(year))])))
            for period,x in (("early",c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]),("late",c[c.entry_date>=SPLIT])):
                split.append(dict(**meta,period=period,**metrics(x)))
    for suffix,rows in (("summary",summary),("yearly",yearly),("split",split),("baseline",checks),("coverage",coverage)):
        pd.DataFrame(rows).to_csv(OUT/f"dc_short_stop_{suffix}.csv",index=False)
    t.to_csv(OUT/"dc_short_stop_trades.csv",index=False)
    s=pd.DataFrame(summary)
    print(pd.DataFrame(checks).to_string(index=False))
    print(s[(s.universe=="Combined")&(s.scope=="all_marked")][["stop_pct","policy","trades","gross_profit_yen","gross_loss_yen","pnl_yen","profit_factor","worst_return_pct","ambiguous_count"]].to_string(index=False))

if __name__=="__main__":
    main()
