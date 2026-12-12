"""Fine 525-rule DC/DI/5-session decline sweep, using the verified MA5 exit engine."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from backtest import indicators
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_short_analysis import label
from dc_exit_ma_sweep import candidates, metrics, self_test as previous_test
from dc_ma25_exit_sweep import select_trades, gap_ok, DI as OLD_DI, CAPS as OLD_CAPS, SPLIT

OUT = Path("results")
PREFIX = "dc_ret5_fine_sweep"
DI = (20,22.5,25,27.5,30)
DECLINES = tuple(-n//2 if n%2==0 else -n/2 for n in range(6,21))
CAPS = tuple(n//2 if n%2==0 else n/2 for n in range(4,11))
TARGET = "5"
KEYS = ["universe","di_min","gap_cap_pct","target_pct","scope"]
PARAMS = ["di_min","ret5_max_pct","gap_cap_pct"]
FIELDS = ["trades","pnl_yen","mean_return_pct","profit_factor","win_rate_pct","worst_return_pct"]
ANCHORS = {("25","-3","4"),("25","-4","4"),("25","-5","4"),("25","-6","4"),("20","-5","4")}
COMPARE_KEYS = KEYS + ["ret5_max_pct"]

def ret5(d):
    return 100*(d.Close/d.Close.shift(5)-1)

def decline_filter(a, threshold):
    if threshold is None:
        return a
    return a.loc[a.ret5_pct<=threshold+1e-9]

def select(a,di,threshold,cap):
    # All signal filters must precede the per-ticker overlapping-position check.
    return select_trades(decline_filter(a,threshold),di,cap)

def self_test():
    previous_test()
    d=pd.DataFrame({"Close":[100,200,200,200,200,97,250]})
    r=ret5(d)
    assert np.isnan(r.iloc[4]) and np.isclose(r.iloc[5],-3)
    assert np.isclose(r.iloc[6],25)
    a=pd.DataFrame(dict(ticker=["A","A","A","B"],dc_index=[1,3,5,1],
        blocked_until=[5,8,9,4],entry_gap_pct=[2,2,2,2],
        di_diff_pct=[25,20,30,-5],ret5_pct=[-1,-3,-4,-5]))
    assert select(a,None,None,4).index.tolist()==[0,2,3]
    assert select(a,0,-3,4).index.tolist()==[1]
    assert select(a,None,-3,4).index.tolist()==[1,3]
    assert select(a,25,-3,4).index.tolist()==[2]
    assert len(DI)*len(DECLINES)*len(CAPS)==525
    assert DECLINES[0]==-3 and DECLINES[-1]==-10 and CAPS[0]==2 and CAPS[-1]==5
    assert label(DECLINES[0])=="-3" and label(CAPS[0])=="2"
    print("Fine-grid tests passed",flush=True)

def add_counts(a,di,threshold,cap):
    spread=a.di_diff_pct.to_numpy(float)
    dmask=np.ones(len(a),dtype=bool) if di is None else spread>=di
    rmask=np.ones(len(a),dtype=bool) if threshold is None else a.ret5_pct.to_numpy(float)<=threshold+1e-9
    gmask=gap_ok(a.entry_gap_pct.to_numpy(float),cap)
    return dict(eligible_dc=len(a),after_di=int(dmask.sum()),
        after_di_ret5=int((dmask&rmask).sum()),after_di_ret5_gap=int((dmask&rmask&gmask).sum()))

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
            r5=ret5(d).to_numpy(float)
            for r in candidates(d,ticker,5):
                if r["target_pct"]==TARGET:
                    records.append(dict(universe=group,ret5_pct=r5[r["dc_index"]],**r))
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    t=pd.DataFrame(records)
    if t.empty:
        raise RuntimeError("No candidates")
    t=t.sort_values(["ticker","dc_index"]).reset_index(drop=True)
    summary,yearly,split,funnel=[],[],[],[]
    for group in [*groups,"Combined"]:
        a=t if group=="Combined" else t[t.universe==group]
        for di,threshold,cap in product(DI,DECLINES,CAPS):
            x=select(a,di,threshold,cap)
            c=x[x.status=="closed"]
            meta=dict(exit_ma=5,universe=group,di_min=label(di),ret5_max_pct=label(threshold),
                gap_cap_pct=label(cap),target_pct=TARGET)
            for scope,b in (("all_marked",x),("closed_only",c)):
                summary.append(dict(**meta,scope=scope,**metrics(b)))
            for year in range(int(START[:4]),int(END[:4])+1):
                yearly.append(dict(**meta,entry_year=year,**metrics(c[c.entry_date.str.startswith(str(year))])))
            for period,b in (("early",c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]),("late",c[c.entry_date>=SPLIT])):
                split.append(dict(**meta,period=period,**metrics(b)))
            funnel.append(dict(**meta,**add_counts(a,di,threshold,cap),selected=len(x)))
        print(f"Finished {group} grid",flush=True)
    s=pd.DataFrame(summary)
    assert len(s)==3*len(DI)*len(DECLINES)*len(CAPS)*2
    # Verify all common rules against the immediately preceding committed 280-rule run.
    old=pd.read_csv(OUT/"dc_ret5_sweep_summary.csv",dtype={k:str for k in COMPARE_KEYS})
    old=old[(old.exit_ma==5)&(old.target_pct==TARGET)]
    shared_di=set(old.di_min)&{label(v) for v in DI}
    shared_r5=set(old.ret5_max_pct)&{label(v) for v in DECLINES}
    shared_cap=set(old.gap_cap_pct)&{label(v) for v in CAPS}
    base=s[s.di_min.isin(shared_di)&s.ret5_max_pct.isin(shared_r5)&s.gap_cap_pct.isin(shared_cap)]
    b=base.merge(old,on=COMPARE_KEYS,suffixes=("_new","_old"),validate="one_to_one")
    assert len(b)==len(base)==288,"Incomplete shared baseline rows"
    assert (b.trades_new==b.trades_old).all(),"Prior trade counts differ"
    assert np.allclose(b.pnl_yen_new,b.pnl_yen_old,atol=.02,rtol=0),"Prior PnL differs"
    assert np.allclose(b.mean_return_pct_new,b.mean_return_pct_old,atol=1e-9,rtol=0,equal_nan=True),"Prior returns differ"
    assert np.allclose(b.profit_factor_new,b.profit_factor_old,atol=1e-9,rtol=0,equal_nan=True),"Prior PF differs"
    baseline=pd.DataFrame([dict(matched=True,baseline_rows=len(b),max_pnl_delta_yen=(b.pnl_yen_new-b.pnl_yen_old).abs().max())])
    print(f"Prior baseline matched: {len(b)} rows",flush=True)
    # The original DI30/no-decline/4% rule is outside the new grid.
    reference=old[(old.di_min=="30")&(old.ret5_max_pct=="none")&(old.gap_cap_pct=="4")].copy()
    assert len(reference)==6
    comp=s.merge(reference[["universe","scope"]+FIELDS],on=["universe","scope"],
        suffixes=("_new","_reference"),validate="many_to_one")
    for k in FIELDS:
        comp[k+"_delta"]=comp[k+"_new"]-comp[k+"_reference"]
    ranked=s[(s.universe=="Combined")&(s.scope=="all_marked")].sort_values(["mean_return_pct","trades"],ascending=[False,False])
    stable=ranked[ranked.trades>=100]
    goal=stable[(stable.trades>=300)&(stable.profit_factor>=1.5)&(stable.mean_return_pct>=.5)]
    # Assess dependence on the exceptional 2026 results, using only positions
    # fully closed before 2026 for the pre-2026 statistics.
    stability=[]
    for r in ranked.itertuples(index=False):
        vals=[float(getattr(r,k)) for k in PARAMS]
        x=select(t,*vals)
        c=x[x.status=="closed"]
        pre=c[(c.entry_date<"2026-01-01")&(c.exit_date<"2026-01-01")]
        late=c[c.entry_date>="2026-01-01"]
        m0,m1=metrics(pre),metrics(late)
        stability.append(dict(**{k:getattr(r,k) for k in PARAMS},
            **{"pre2026_"+k:m0[k] for k in FIELDS},
            **{"2026_"+k:m1[k] for k in FIELDS},
            crossing_2026_trades=int(((c.entry_date<"2026-01-01")&(c.exit_date>="2026-01-01")).sum())))
    robust=ranked.merge(pd.DataFrame(stability),on=PARAMS,validate="one_to_one")
    robust["pnl_2026_share_pct"]=np.where(robust.pnl_yen>0,100*robust["2026_pnl_yen"]/robust.pnl_yen,np.nan)
    y=pd.DataFrame(yearly)
    y=y[(y.universe=="Combined")&(y.entry_year>=2022)]
    positive=y.assign(positive_year=(y.pnl_yen>0).astype(int)).groupby(PARAMS,as_index=False).positive_year.sum()
    robust=robust.merge(positive,on=PARAMS,validate="one_to_one")
    robust=robust.sort_values(["pre2026_mean_return_pct","pre2026_trades"],ascending=[False,False])
    robust_top=robust[(robust.trades>=100)&(robust.pre2026_trades>=50)&(robust.pre2026_pnl_yen>0)&(robust["2026_pnl_yen"]>0)]
    chosen=pd.concat([ranked.loc[[tuple(r) in ANCHORS for r in ranked[PARAMS].itertuples(index=False,name=None)]],
        stable.head(10),stable.nlargest(10,"pnl_yen"),goal.head(10),robust_top.head(10)]).drop_duplicates(PARAMS)
    detail=[]
    for r in chosen.itertuples(index=False):
        vals=[None if getattr(r,k)=="none" else float(getattr(r,k)) for k in PARAMS]
        x=select(t,*vals).copy()
        for k in reversed(PARAMS):
            x.insert(0,k,getattr(r,k))
        assert len(x)==r.trades and abs(x.pnl_yen.sum()-r.pnl_yen)<=.02
        detail.append(x)
    for suffix,df in (("summary",s),("yearly",pd.DataFrame(yearly)),("split",pd.DataFrame(split)),
        ("funnel",pd.DataFrame(funnel)),("coverage",pd.DataFrame(coverage)),("baseline",baseline),
        ("ranked",ranked),("goal",goal),("vs_reference",comp),("reference",reference),("stability",robust),("selected_trades",pd.concat(detail,ignore_index=True))):
        df.to_csv(OUT/f"{PREFIX}_{suffix}.csv",index=False)
    print("Top expectancy, >=100 trades:",flush=True)
    print(stable.head(15)[PARAMS+FIELDS].to_string(index=False))
    print("Target >=300 trades, PF>=1.5, mean>=0.5%:",flush=True)
    print(goal.head(20)[PARAMS+FIELDS].to_string(index=False))
    print("Top pre-2026 expectancy, >=100 total / >=50 pre-2026 trades:",flush=True)
    print(robust_top.head(15)[PARAMS+FIELDS+["pre2026_trades","pre2026_profit_factor","pre2026_mean_return_pct","pnl_2026_share_pct","positive_year"]].to_string(index=False))

if __name__=="__main__":
    main()
