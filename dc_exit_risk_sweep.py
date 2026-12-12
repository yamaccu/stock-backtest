"""DC short exit grid: 6 frozen entry rules x 10 targets x 7 stops x 4 MAs."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from dc_ret5_fine_sweep import ret5, self_test as prior_test
from dc_exit_ma_sweep import metrics as previous_metrics
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_ma25_exit_sweep import SPLIT
from dc_short_analysis import label

OUT=Path("results")
PREFIX="dc_exit_risk_sweep"
RULES={"B":(25,-5,4),"C":(27.5,-4.5,4),"D":(25,-5.5,4),
       "E":(22.5,-4,3.5),"F":(22.5,-4.5,4),"G":(20,-5,3)}
TARGETS=(None,*range(2,11))
STOPS=(None,2,3,4,5,7.5,10)
MAS=(3,5,7,10)
CONFIGS=list(product(RULES,MAS,TARGETS,STOPS))
PARAMS=["rule","exit_ma","target_pct","stop_pct"]
FIELDS=["trades","pnl_yen","mean_return_pct","profit_factor","win_rate_pct","worst_return_pct"]
OLD_KEYS=["universe","di_min","ret5_max_pct","gap_cap_pct","exit_ma","target_pct","scope"]

def exit_trade(op,hi,lo,cl,e,ma_signal,exit_ma,target,stop):
    """First close > MA schedules next open, ahead of that day's intraday events.
    Open gap triggers are known first; simultaneous intraday touches use stop first.
    """
    p=op[e]
    gpos=np.searchsorted(ma_signal,e,side="left")
    g=int(ma_signal[gpos]) if gpos<len(ma_signal) else len(op)
    ma_closed=g+1<len(op)
    end=g+1 if ma_closed else len(op)-1
    price=op[end] if ma_closed else cl[end]
    reason=f"MA{exit_ma}" if ma_closed else "open_marked"
    last_intra=end-1 if ma_closed else end
    tp=p*(1-target/100) if target is not None else -np.inf
    sl=p*(1+stop/100) if stop is not None else np.inf
    ambiguous=False
    gap_exit=False
    for j in range(e,last_intra+1):
        if op[j]>=sl:
            end,price,reason=j,op[j],"stop"
            gap_exit=op[j]>sl
            break
        if op[j]<=tp:
            end,price,reason=j,op[j],"target"
            gap_exit=op[j]<tp
            break
        hit_sl=hi[j]>=sl
        hit_tp=lo[j]<=tp
        if hit_sl:
            end,price,reason=j,sl,"stop"
            ambiguous=bool(hit_tp)
            break
        if hit_tp:
            end,price,reason=j,tp,"target"
            break
    closed=reason!="open_marked"
    last=end-1 if closed else end
    lows=np.r_[p,lo[e:last+1],price]
    highs=np.r_[p,hi[e:last+1],price]
    days=np.r_[0,np.arange(e,last+1)-e,end-e]
    ret=1-price/p
    # On a gap/MA exit, overnight adverse price is included; intraday path on exit
    # day is unknown, so full exit-day high/low is deliberately not included.
    return dict(end=end,exit_price=price,exit_reason=reason,
        status="closed" if closed else "open_marked",
        blocked_until=end if closed else len(op),holding_sessions=end-e,
        return_pct=100*ret,pnl_yen=NOTIONAL*ret,
        mfe_pct=100*(1-lows.min()/p),mae_pct=100*(1-highs.max()/p),
        mfe_sessions=int(days[np.argmin(lows)]),ambiguous_intraday=ambiguous,
        gap_exit=gap_exit)

def ticker_records(d,ticker,universe,buckets):
    op,hi,lo,cl,ma=[d[k].to_numpy(float) for k in ("Open","High","Low","Close","MA25")]
    dates=d.Date.to_numpy()
    spread=-di_spread(d)
    r5=ret5(d).to_numpy(float)
    eligible=d.DC.to_numpy() & (d.Turnover20.to_numpy()>=100_000_000) & np.isfinite(d.ADX.to_numpy()) & np.isfinite(spread) & np.isfinite(ma) & (ma>0)
    signals={n:np.flatnonzero(cl>d.Close.rolling(n).mean().to_numpy(float)) for n in MAS}
    blocked=defaultdict(lambda:-1)
    for s in np.flatnonzero(eligible):
        e=s+1
        if e>=len(d):
            continue
        p=op[e]
        gap=100*(1-p/ma[s])
        rules=[r for r,(di,threshold,cap) in RULES.items()
               if spread[s]>=di and r5[s]<=threshold+1e-9 and 0<gap<=cap+1e-9]
        if not rules:
            continue
        common=dict(ticker=ticker,universe=universe,dc_index=int(s),entry_index=e,
                    dc_date=dates[s],entry_date=dates[e],entry_price=p,dc_ma25=ma[s],
                    di_diff_pct=spread[s],ret5_pct=r5[s],entry_gap_pct=gap)
        for n,target,stop in product(MAS,TARGETS,STOPS):
            keys=[(r,n,target,stop) for r in rules if s>=blocked[(r,n,target,stop)]]
            if not keys:
                continue
            x=exit_trade(op,hi,lo,cl,e,signals[n],n,target,stop)
            end=x.pop("end")
            record=dict(**common,exit_date=dates[end],**x)
            for key in keys:
                blocked[key]=x["blocked_until"]
                buckets[key].append(record)

def metrics(t):
    m=previous_metrics(t)
    m["stop_exits"]=int((t.exit_reason=="stop").sum())
    m["ambiguous_intraday_count"]=int(t.ambiguous_intraday.sum())
    m["stop_gap_count"]=int(((t.exit_reason=="stop")&t.gap_exit).sum())
    m["target_gap_count"]=int(((t.exit_reason=="target")&t.gap_exit).sum())
    return m

def self_test():
    prior_test()
    assert len(CONFIGS)==1680
    def run(op,hi,lo,cl,sig=(),target=5,stop=3):
        return exit_trade(*(np.array(v,dtype=float) for v in (op,hi,lo,cl)),
                          0,np.array(sig,dtype=int),5,target,stop)
    x=run([100,100],[104,101],[94,99],[100,100])
    assert x["exit_reason"]=="stop" and x["exit_price"]==103 and x["ambiguous_intraday"]
    x=run([100,94],[101,105],[99,93],[100,100])
    assert x["exit_reason"]=="target" and x["exit_price"]==94 and x["gap_exit"]
    x=run([100,108],[101,109],[99,94],[100,100])
    assert x["exit_reason"]=="stop" and x["exit_price"]==108 and x["gap_exit"]
    x=run([100,100],[101,104],[99,94],[100,100],sig=(0,))
    assert x["exit_reason"]=="MA5" and x["exit_price"]==100 and not x["ambiguous_intraday"]
    x=run([100,100],[101,101],[94,99],[100,100],sig=(0,))
    assert x["exit_reason"]=="target" and x["exit_price"]==95
    x=run([100,100],[101,101],[99,99],[100,101],sig=(1,),target=None,stop=None)
    assert x["status"]=="open_marked" and x["exit_price"]==101
    x=run([100,100],[101,104],[99,94],[100,100],stop=None)
    assert x["exit_reason"]=="target" and x["exit_price"]==95 and not x["ambiguous_intraday"]
    print("Exit priority, gap, ambiguity and mark tests passed",flush=True)

def main():
    self_test()
    OUT.mkdir(exist_ok=True)
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]):
        raise ValueError("Overlapping universes")
    buckets=defaultdict(list)
    coverage=[]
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
            ticker_records(indicators(d),ticker,group,buckets)
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    cov=pd.DataFrame(coverage)
    old_cov=pd.read_csv(OUT/"dc_ret5_fine_sweep_coverage.csv",dtype={"ticker":str})
    pd.testing.assert_frame_equal(cov,old_cov)
    summary,yearly,split,stability=[],[],[],[]
    for i,key in enumerate(CONFIGS,1):
        r,n,target,stop=key
        di,threshold,cap=RULES[r]
        t=pd.DataFrame(buckets[key])
        if t.empty:
            raise RuntimeError(f"No trades for {key}")
        meta=dict(rule=r,di_min=label(di),ret5_max_pct=label(threshold),gap_cap_pct=label(cap),
                  exit_ma=n,target_pct=label(target),stop_pct=label(stop))
        for group in [*groups,"Combined"]:
            a=t if group=="Combined" else t[t.universe==group]
            c=a[a.status=="closed"]
            for scope,b in (("all_marked",a),("closed_only",c)):
                summary.append(dict(**meta,universe=group,scope=scope,**metrics(b)))
            for year in range(2022,2027):
                yearly.append(dict(**meta,universe=group,entry_year=year,
                                   **metrics(c[c.entry_date.str.startswith(str(year))])))
            for period,b in (("early",c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]),
                             ("late",c[c.entry_date>=SPLIT])):
                split.append(dict(**meta,universe=group,period=period,**metrics(b)))
            pre=c[(c.entry_date<"2026-01-01")&(c.exit_date<"2026-01-01")]
            late=c[c.entry_date>="2026-01-01"]
            m0,m1=metrics(pre),metrics(late)
            stability.append(dict(**meta,universe=group,
                **{"pre2026_"+k:m0[k] for k in FIELDS},
                **{"2026_"+k:m1[k] for k in FIELDS},
                positive_years=sum(c[c.entry_date.str.startswith(str(y))].pnl_yen.sum()>0 for y in range(2022,2027))))
        if i%280==0:
            print(f"Aggregated {i}/{len(CONFIGS)}",flush=True)
    s=pd.DataFrame(summary)
    assert len(s)==1680*3*2
    old=pd.read_csv(OUT/"dc_ret5_fine_sweep_summary.csv",dtype={k:str for k in OLD_KEYS if k!="exit_ma"})
    base=s[(s.exit_ma==5)&(s.target_pct=="5")&(s.stop_pct=="none")]
    b=base.merge(old,on=OLD_KEYS,suffixes=("_new","_old"),validate="one_to_one")
    assert len(b)==len(base)==36,"Missing baseline rows"
    for k in ("trades","closed_trades","open_trades","target_exits","ma_exits"):
        assert (b[k+"_new"]==b[k+"_old"]).all(),f"Baseline {k} mismatch"
    for k in ("pnl_yen","mean_return_pct","profit_factor","worst_return_pct"):
        assert np.allclose(b[k+"_new"],b[k+"_old"],rtol=0,atol=.02 if k=="pnl_yen" else 1e-9,equal_nan=True),f"Baseline {k} mismatch"
    print("Previous 36 baseline rows matched",flush=True)
    baseline=pd.DataFrame([dict(matched=True,baseline_rows=len(b),max_pnl_delta_yen=(b.pnl_yen_new-b.pnl_yen_old).abs().max())])
    comp=s.merge(base[["rule","universe","scope"]+FIELDS],on=["rule","universe","scope"],suffixes=("_new","_base"),validate="many_to_one")
    for k in FIELDS:
        comp[k+"_delta"]=comp[k+"_new"]-comp[k+"_base"]
    ranked=s[(s.universe=="Combined")&(s.scope=="all_marked")].sort_values(["mean_return_pct","trades"],ascending=False)
    st=pd.DataFrame(stability)
    ranked=ranked.merge(st[st.universe=="Combined"][PARAMS+["universe"]+
        [k for k in st.columns if k.startswith(("pre2026_","2026_"))]+["positive_years"]],
        on=PARAMS+["universe"],validate="one_to_one")
    ranked["pnl_2026_share_pct"]=np.where(ranked.pnl_yen>0,100*ranked["2026_pnl_yen"]/ranked.pnl_yen,np.nan)
    stable=ranked[ranked.trades>=100]
    robust=stable[(stable.pre2026_trades>=50)&(stable.pre2026_pnl_yen>0)&(stable["2026_pnl_yen"]>0)].sort_values("pre2026_mean_return_pct",ascending=False)
    goal=stable[(stable.trades>=300)&(stable.profit_factor>=1.5)&(stable.mean_return_pct>=.5)]
    chosen=pd.concat([ranked[(ranked.exit_ma==5)&(ranked.target_pct=="5")&(ranked.stop_pct=="none")],
        stable.groupby("rule",sort=False).head(5),stable.nlargest(15,"pnl_yen"),robust.head(15),goal.head(10)]).drop_duplicates(PARAMS)
    details=[]
    for row in chosen.itertuples(index=False):
        target=None if row.target_pct=="none" else float(row.target_pct)
        stop=None if row.stop_pct=="none" else float(row.stop_pct)
        t=pd.DataFrame(buckets[(row.rule,row.exit_ma,target,stop)]).copy()
        for k in reversed(PARAMS):
            t.insert(0,k,getattr(row,k))
        assert len(t)==row.trades and abs(t.pnl_yen.sum()-row.pnl_yen)<=.02
        details.append(t)
    for suffix,df in (("summary",s),("ranked",ranked),("yearly",pd.DataFrame(yearly)),
        ("split",pd.DataFrame(split)),("stability",st),("baseline",baseline),("coverage",cov),
        ("vs_baseline",comp),("goal",goal),("selected_trades",pd.concat(details,ignore_index=True))):
        df.to_csv(OUT/f"{PREFIX}_{suffix}.csv",index=False)
    print("Top expectancy >=100 trades:")
    print(stable.head(20)[PARAMS+FIELDS].to_string(index=False))
    print("Top pre-2026 expectancy:")
    print(robust.head(20)[PARAMS+FIELDS+["pre2026_mean_return_pct","pre2026_profit_factor"]].to_string(index=False))

if __name__=="__main__":
    main()
