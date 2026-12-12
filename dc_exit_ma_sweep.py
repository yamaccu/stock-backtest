"""DC/DI short strategy: compare MA5/10/15/20/25 exits with identical entry grid."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_short_analysis import label
from dc_ma25_exit_sweep import DI, CAPS, TARGETS, SPLIT, select_trades, metrics as previous_metrics, self_test as previous_test

OUT = Path("results")
EXIT_MAS = (5,10,15,20,25)
KEYS = ["universe","di_min","gap_cap_pct","target_pct","scope"]
ANCHORS = [("22.5","1","2"),("25","3.5","2"),("30","4","3"),("30","5","2")]

def candidates(d,ticker,exit_ma):
    op,hi,lo,cl,ma = [d[k].to_numpy(float) for k in ("Open","High","Low","Close","MA25")]
    dates=d.Date.to_numpy()
    spread=-di_spread(d)
    exit_line=d.Close.rolling(exit_ma).mean().to_numpy(float)
    gc=np.flatnonzero(cl>exit_line)  # First held close above the selected exit MA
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
            reason=f"MA{exit_ma}" if gc_closed else "open_marked"
            if target is not None:
                limit=p*(1-target/100)
                hits=np.flatnonzero(lo[e:last_intra+1]<=limit)
                if len(hits):
                    end=e+int(hits[0])
                    price=min(op[end],limit)
                    reason="target"
            closed=reason!="open_marked"
            # Selected MA next-open exit takes priority. For a target exit the intraday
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

def metrics(t):
    m=previous_metrics(t)
    m.pop("ma25_exits")
    m["ma_exits"]=int(t.exit_reason.str.startswith("MA").sum())
    m["mean_mae_pct"]=t.mae_pct.mean()
    return m

def self_test():
    previous_test()
    # Hold MA25 constant to prove entry deviation stays anchored to it.
    # At entry close MA5=96, close=98, while MA25=102: MA5 exits next open.
    d=pd.DataFrame(dict(Date=[f"2024-01-{i:02d}" for i in range(1,9)],
        Open=[100,100,100,100,96,98,97,90],
        High=[101,101,101,101,97,99,98,91],
        Low=[99,99,99,99,95,97,96,89],
        Close=[100,100,100,100,90,98,97,90],
        MA25=[102]*8,ADX=[25]*8,Turnover20=[1e9]*8,
        DC=[False]*4+[True,False,False,False]))
    global di_spread
    saved=di_spread
    try:
        di_spread=lambda x: np.full(len(x),-25.0)
        r={a["target_pct"]:a for a in candidates(d,"TEST",5)}
        assert r["none"]["exit_reason"]=="MA5"
        assert r["none"]["exit_date"]==d.Date.iloc[6]
        assert r["none"]["exit_price"]==97
        assert abs(r["none"]["entry_gap_pct"]-100*(1-98/102))<1e-9
        # A 5% target touched on the next-open exit day cannot override MA5.
        x=d.copy()
        x.loc[6,"Low"]=85
        r={a["target_pct"]:a for a in candidates(x,"TEST",5)}
        assert r["5"]["exit_reason"]=="MA5" and r["5"]["exit_price"]==97
        # On entry day a valid target is executed before the close signal.
        x.loc[5,"Low"]=94
        r={a["target_pct"]:a for a in candidates(x,"TEST",5)}
        assert r["3"]["exit_reason"]=="target" and abs(r["3"]["exit_price"]-98*.97)<1e-9
    finally:
        di_spread=saved
    print("MA period tests passed",flush=True)

def run_period(groups,exit_ma):
    records,coverage=[],[]
    for group,codes in groups.items():
        for i,ticker in enumerate(codes,1):
            d=pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d=d.sort_values("Date").reset_index(drop=True)
            if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any() or not d.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise ValueError(f"Invalid data: {ticker}")
            d=d.loc[d.Date.between(START,END)].reset_index(drop=True)
            if d.empty or not np.isfinite(d[COLS[1:]].to_numpy(dtype=float)).all() or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any():
                raise ValueError(f"Invalid OHLCV: {ticker}")
            coverage.append(dict(universe=group,ticker=ticker,rows=len(d),first=d.Date.iloc[0],last=d.Date.iloc[-1]))
            d=indicators(d)
            records.extend(dict(universe=group,**r) for r in candidates(d,ticker,exit_ma))
            if i%100==0 or i==len(codes):
                print(f"MA{exit_ma} {group}: {i}/{len(codes)}",flush=True)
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
                meta=dict(exit_ma=exit_ma,universe=group,di_min=label(di),gap_cap_pct=label(cap),target_pct=label(target))
                for scope,b in (("all_marked",x),("closed_only",c)):
                    summary.append(dict(**meta,scope=scope,**metrics(b)))
                for year in range(int(START[:4]),int(END[:4])+1):
                    yearly.append(dict(**meta,entry_year=year,**metrics(c[c.entry_date.str.startswith(str(year))])))
                for period,b in (("early",c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]),("late",c[c.entry_date>=SPLIT])):
                    split.append(dict(**meta,period=period,**metrics(b)))
        print(f"MA{exit_ma}: finished {group} grid",flush=True)
    s=pd.DataFrame(summary)
    assert len(s)==3*len(DI)*len(CAPS)*len(TARGETS)*2
    ranked=s[(s.universe=="Combined")&(s.scope=="all_marked")].sort_values(["mean_return_pct","trades"],ascending=[False,False])
    top=ranked[ranked.trades>=100].head(10)
    anchor_mask=[(r.di_min,r.gap_cap_pct,r.target_pct) in ANCHORS for r in ranked.itertuples(index=False)]
    chosen=pd.concat([ranked.loc[anchor_mask],top]).drop_duplicates(["di_min","gap_cap_pct","target_pct"])
    detailed=[]
    for r in chosen.itertuples(index=False):
        di=None if r.di_min=="none" else float(r.di_min)
        cap=None if r.gap_cap_pct=="none" else float(r.gap_cap_pct)
        a=select_trades(t[t.target_pct==r.target_pct],di,cap).copy()
        a.insert(0,"gap_cap_pct",r.gap_cap_pct)
        a.insert(0,"di_min",r.di_min)
        a.insert(0,"exit_ma",exit_ma)
        assert len(a)==r.trades and abs(a.pnl_yen.sum()-r.pnl_yen)<=.02
        detailed.append(a)
    return s,pd.DataFrame(yearly),pd.DataFrame(split),pd.concat(detailed,ignore_index=True),pd.DataFrame(coverage)

def main():
    self_test()
    OUT.mkdir(exist_ok=True)
    groups={g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(groups["TOPIX500"]) & set(groups["Small500"]):
        raise ValueError("Overlapping universes")
    all_s,all_y,all_split,all_detail=[],[],[],[]
    ref_coverage=None
    for exit_ma in EXIT_MAS:
        s,y,sp,detail,cov=run_period(groups,exit_ma)
        if ref_coverage is None:
            ref_coverage=cov
        else:
            pd.testing.assert_frame_equal(ref_coverage,cov)
        all_s.append(s)
        all_y.append(y)
        all_split.append(sp)
        all_detail.append(detail)
    s=pd.concat(all_s,ignore_index=True)
    baseline=s[s.exit_ma==25]
    old=pd.read_csv(OUT/"dc_ma25_exit_summary.csv",dtype={k:str for k in KEYS})
    b=baseline.merge(old,on=KEYS,suffixes=("_new","_old"),validate="one_to_one")
    assert len(b)==len(old)==len(baseline),"Incomplete prior MA25 baseline"
    assert (b.trades_new==b.trades_old).all(),"MA25 baseline trade counts differ"
    assert np.allclose(b.pnl_yen_new,b.pnl_yen_old,atol=.02,rtol=0),"MA25 baseline PnL differs"
    assert np.allclose(b.mean_return_pct_new,b.mean_return_pct_old,equal_nan=True,atol=1e-9,rtol=0),"MA25 baseline returns differ"
    print("MA25 baseline matches all previous rows",flush=True)
    fields=["trades","pnl_yen","mean_return_pct","profit_factor","win_rate_pct","gross_profit_yen","gross_loss_yen",
            "mean_holding_sessions","worst_return_pct"]
    comp=s[s.exit_ma!=25][["exit_ma"]+KEYS+fields].merge(baseline[KEYS+fields],on=KEYS,
        suffixes=("_new","_ma25"),validate="many_to_one")
    for k in fields:
        comp[k+"_delta"]=comp[k+"_new"]-comp[k+"_ma25"]
    ranked=s[(s.universe=="Combined")&(s.scope=="all_marked")].sort_values(["mean_return_pct","trades"],ascending=[False,False])
    overview=[]
    for exit_ma in EXIT_MAS:
        r=ranked[ranked.exit_ma==exit_ma]
        c=r[r.trades>=100]
        z=comp[(comp.exit_ma==exit_ma)&(comp.universe=="Combined")&(comp.scope=="all_marked")]
        overview.append(dict(exit_ma=exit_ma,patterns=len(r),positive=int((r.pnl_yen>0).sum()),
            positive_100=int((c.pnl_yen>0).sum()),positive_no_target=int(((r.target_pct=="none")&(r.pnl_yen>0)).sum()),
            best_pnl_yen=r.pnl_yen.max(),best_mean_100_pct=c.mean_return_pct.max(),
            compared_to_ma25=len(z),improved_mean_count=int((z.mean_return_pct_delta>0).sum())))
    for suffix,df in (("summary",s),("yearly",pd.concat(all_y,ignore_index=True)),
                      ("split",pd.concat(all_split,ignore_index=True)),("coverage",ref_coverage),
                      ("ranked",ranked),("vs_ma25",comp),("overview",pd.DataFrame(overview)),
                      ("selected_trades",pd.concat(all_detail,ignore_index=True))):
        df.to_csv(OUT/f"dc_exit_ma_sweep_{suffix}.csv",index=False)
    pd.DataFrame([dict(matched=True,baseline_rows=len(b),max_pnl_delta_yen=(b.pnl_yen_new-b.pnl_yen_old).abs().max())]).to_csv(OUT/"dc_exit_ma_sweep_baseline.csv",index=False)
    print(pd.DataFrame(overview).to_string(index=False))
    print(ranked[ranked.trades>=100].head(15)[["exit_ma","di_min","gap_cap_pct","target_pct","trades","pnl_yen","mean_return_pct","profit_factor"]].to_string(index=False))

if __name__=="__main__":
    main()
