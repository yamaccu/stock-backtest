"""DC contrarian long entry filters; frozen GC-exit baseline, train/test split."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_ma5_unfiltered import rsi14
from dc_long_exit_stop import metrics

OUT = Path("results")
PREFIX = "dc_long_entry_filters"
SPLIT = "2025-01-01"

def candidates(d, ticker, universe):
    c = d.Close
    d = indicators(d)
    d["rsi"] = rsi14(c)
    d["ma75_1"] = 100*(d.MA75/d.MA75.shift(1)-1)
    d["ma75_5"] = 100*(d.MA75/d.MA75.shift(5)-1)
    d["di14"] = -di_spread(d)
    d["adr20"] = 100*(d.High-d.Low).rolling(20).mean()/c
    d["adx"] = d.ADX
    h,l = d.High,d.Low
    up,down = h.diff(),-l.diff()
    p = up.where((up>down)&(up>0),0.0)
    m = down.where((down>up)&(down>0),0.0)
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    p.iloc[0]=m.iloc[0]=tr.iloc[0]=np.nan
    d["di9"] = 100*(m.rolling(9).sum()-p.rolling(9).sum())/tr.rolling(9).sum().replace(0,np.nan)
    gc = np.flatnonzero(d.GC.to_numpy())
    valid = d.DC & (d.Turnover20>=100_000_000) & np.isfinite(d.ADX) & np.isfinite(d.di14) & np.isfinite(d.MA25) & (d.MA25>0)
    n=len(d)
    out=[]
    for s in np.flatnonzero(valid.to_numpy()):
        e=s+1
        if e>=n: continue
        k=np.searchsorted(gc,e)
        g=int(gc[k]) if k<len(gc) else n
        closed=g+1<n
        z=g+1 if closed else n-1
        p0=float(d.Open.iloc[e]); p1=float(d.Open.iloc[z] if closed else c.iloc[z])
        ret=100*(p1/p0-1)
        out.append(dict(universe=universe,ticker=ticker,dc_date=d.Date.iloc[s],entry_date=d.Date.iloc[e],
            exit_date=d.Date.iloc[z],status="closed" if closed else "open_marked",exit_reason="gc" if closed else "open_marked",
            entry_price=p0,exit_price=p1,holding_sessions=z-e,return_pct=ret,pnl_yen=NOTIONAL*ret/100,
            **{f:float(d[f].iloc[s]) for f in ("rsi","ma75_1","ma75_5","di14","di9","adr20","adx")}))
    return out

def select(a, mask):
    # DCs sharing the same subsequent GC belong to one holding opportunity.
    # A rejected early DC may allow a later qualifying DC before the same GC.
    return a.loc[mask].drop_duplicates(["ticker","exit_date","status"],keep="first")

def exposure(t):
    # Sales at the open free capital before new entries at the same open.
    # An open-marked position is held through the last close.
    entry=pd.to_datetime(t.entry_date)
    exit=pd.to_datetime(t.exit_date)+pd.to_timedelta(t.status.eq("open_marked").astype(int),unit="D")
    events=pd.concat([pd.Series(1,index=entry),pd.Series(-1,index=exit)])
    peak=int(events.groupby(level=0).sum().sort_index().cumsum().max()) if len(events) else 0
    return max(0,peak)

def slices(t):
    closed=t[t.status=="closed"]
    return {"all_marked":t,"closed_only":closed,
            "train_closed":closed[(closed.entry_date<SPLIT)&(closed.exit_date<SPLIT)],
            "test_closed":closed[closed.entry_date>=SPLIT],
            "test_marked":t[t.entry_date>=SPLIT]}

def rules():
    result={}
    for f,cuts in {"rsi":[25,30,35,40,45,50],"di14":[0,5,10,15,20,25,30],
                   "di9":[0,5,10,15,20,25,30],"adr20":[1,2,3,4,5,6],
                   "adx":[15,20,25,30,35,40],"ma75_5":[-2,-1,0,1,2]}.items():
        v=[]
        for x in cuts:
            v.extend([(f,f">={x}",x,None),(f,f"<={x}",None,x)])
        for x,y in zip(cuts,cuts[1:]):
            v.append((f,f"[{x},{y})",x,y,"halfopen"))
        result[f]=v
    result["ma75_1"]=[("ma75_1","up",0,None,"strict"),("ma75_1","down",None,0,"strict")]
    return result

def label(rule):
    return rule[0]+":"+rule[1]

def mask_for(a,rule):
    f,_,lo,hi,*mode=rule
    x=a[f].to_numpy()
    ok=np.isfinite(x)
    if lo is not None: ok &= x>lo if mode==["strict"] else x>=lo
    if hi is not None: ok &= x<hi if mode in (["strict"],["halfopen"]) else x<=hi
    return ok

def delta(t,b):
    # Compare common trades by exact entry key, not only aggregate totals.
    tk=pd.MultiIndex.from_frame(t[["ticker","entry_date"]])
    bk=pd.MultiIndex.from_frame(b[["ticker","entry_date"]])
    removed=b.loc[~bk.isin(tk)]
    added=t.loc[~tk.isin(bk)]
    return dict(removed_trades=len(removed),removed_profit_yen=removed.pnl_yen.clip(lower=0).sum(),
                avoided_loss_yen=-removed.pnl_yen.clip(upper=0).sum(),added_trades=len(added),
                added_pnl_yen=added.pnl_yen.sum(),
                pnl_retention_pct=100*t.pnl_yen.sum()/b.pnl_yen.sum() if b.pnl_yen.sum()>0 else np.nan)

def evaluate(t,base,name,kind,chosen):
    out=[]
    for scope,u in slices(t).items():
        b=slices(base)[scope]
        peak=exposure(u)
        out.append(dict(rule=name,kind=kind,train_selected=chosen,universe="Combined",scope=scope,
            **metrics(u),**delta(u,b),peak_positions=peak,peak_notional_yen=peak*NOTIONAL))
    return out

def main():
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]): raise ValueError("overlapping universes")
    records=[]
    for group,codes in groups.items():
        for i,ticker in enumerate(codes,1):
            d=pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d=d.sort_values("Date").reset_index(drop=True)
            if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any() or not d.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all(): raise ValueError(f"Invalid data: {ticker}")
            d=d.loc[d.Date.between(START,END)].reset_index(drop=True)
            if d.empty or not np.isfinite(d[COLS[1:]].to_numpy(float)).all() or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any(): raise ValueError(f"Invalid OHLCV: {ticker}")
            records.extend(candidates(d,ticker,group))
            if i%100==0 or i==len(codes): print(group,i,len(codes),flush=True)
    a=pd.DataFrame(records).sort_values(["ticker","dc_date"]).reset_index(drop=True)
    allmask=np.ones(len(a),dtype=bool)
    base=select(a,allmask)
    old=pd.read_csv(OUT/"dc_long_exit_stop_summary.csv")
    for group in (*groups,"Combined"):
        for scope in ("all_marked","closed_only"):
            b=slices(base if group=="Combined" else base[base.universe==group])[scope]
            o=old[(old.universe==group)&(old.exit_rule=="gc")&(old.stop_pct=="none")&(old.scope==scope)].iloc[0]
            assert len(b)==o.trades and np.isclose(b.pnl_yen.sum(),o.pnl_yen,atol=.02,rtol=0), (group,scope,len(b),o.trades)
    print("Frozen GC-exit baseline matched",flush=True)
    rows=evaluate(base,base,"none","baseline",False)
    rr=rules()
    masks={label(r):mask_for(a,r) for rs in rr.values() for r in rs}
    train_base=slices(base)["train_closed"]
    shortlist={}
    for f,rs in rr.items():
        rank=[]
        for r in rs:
            name=label(r)
            t=select(a,masks[name])
            rows.extend(evaluate(t,base,name,"single",False))
            u=slices(t)["train_closed"]
            if len(u)<max(100,.10*len(train_base)): continue
            m=metrics(u)
            # Favor profitable filters with sufficient sample, retaining absolute P&L.
            if m["pnl_yen"]>0 and m["profit_factor"]>=metrics(train_base)["profit_factor"]:
                rank.append((m["pnl_yen"],m["profit_factor"],name))
        shortlist[f]=[x[2] for x in sorted(rank,reverse=True)[:2]]
    # Combine training-selected filters only; MA75 directions and DI lookbacks are alternatives.
    axes=[shortlist["rsi"],shortlist["ma75_1"]+shortlist["ma75_5"],shortlist["di14"]+shortlist["di9"],shortlist["adr20"]]
    combos={}
    for items in product(*[[None]+x for x in axes]):
        names=[x for x in items if x]
        if len(names)<2: continue
        name=" & ".join(names)
        t=select(a,np.logical_and.reduce([masks[x] for x in names]))
        u=slices(t)["train_closed"]
        if len(u)<max(100,.05*len(train_base)): continue
        rows.extend(evaluate(t,base,name,"combined",True))
        combos[name]=t
    s=pd.DataFrame(rows)
    # Select finalists by training metrics only, then report test and annual results.
    rank=s[(s.scope=="train_closed")&(s.kind!="baseline")&(s.trades>=max(100,.05*len(train_base)))].copy()
    rank["risk_reduction_pct"]=100*(1-rank.loss_20_count/max(1,int((train_base.return_pct<=-20).sum())))
    rank["meets_target"]=(rank.mean_return_pct>=2.5)&(rank.win_rate_pct>=75)&(rank.profit_factor>=3)&(rank.pnl_retention_pct>=80)&(rank.risk_reduction_pct>=70)&(rank.trades<=.5*len(train_base))
    rank=rank.sort_values(["meets_target","pnl_retention_pct","profit_factor"],ascending=False)
    # Separate high-PF / high-return alternatives from high-total-P&L candidates.
    finalists=list(dict.fromkeys(rank.head(15).rule.tolist()+rank.sort_values("profit_factor",ascending=False).head(10).rule.tolist()+rank.sort_values("mean_return_pct",ascending=False).head(10).rule.tolist()))
    yearly=[]; details=[]; groups_out=[]
    for name in ["none"]+finalists:
        t=base if name=="none" else combos[name] if name in combos else select(a,masks[name])
        for group in (*groups,"Combined"):
            v=t if group=="Combined" else t[t.universe==group]
            for scope,u in slices(v).items():
                groups_out.append(dict(rule=name,universe=group,scope=scope,**metrics(u)))
            for year in range(int(START[:4]),int(END[:4])+1):
                u=v[(v.status=="closed")&v.entry_date.str.startswith(str(year))]
                yearly.append(dict(rule=name,universe=group,entry_year=year,**metrics(u)))
        if name=="none": details.append(t.assign(rule=name))
        else: details.append(t.assign(rule=name))
    OUT.mkdir(exist_ok=True)
    s.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    rank.to_csv(OUT/f"{PREFIX}_train_rank.csv",index=False)
    s[s.rule.isin(["none"]+finalists)].to_csv(OUT/f"{PREFIX}_finalists.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    pd.DataFrame(groups_out).to_csv(OUT/f"{PREFIX}_universes.csv",index=False)
    a.to_csv(OUT/f"{PREFIX}_candidates.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(details,ignore_index=True).to_csv(OUT/f"{PREFIX}_finalist_trades.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print("Training-selected shortlist:",shortlist,flush=True)
    print(s[(s.rule.isin(["none"]+finalists[:10]))&(s.scope=="test_closed")][["rule","trades","mean_return_pct","profit_factor","pnl_yen","loss_20_count","peak_positions"]].to_string(index=False),flush=True)

if __name__=="__main__":
    main()
