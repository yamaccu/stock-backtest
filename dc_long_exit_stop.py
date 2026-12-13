"""DC long exit comparison with fixed intraday stop losses."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import load_codes, UNIVERSES, START, END, COLS

OUT = Path("results")
PREFIX = "dc_long_exit_stop"
EXITS = ("ma5_above", "ma5_rebreak_down", "gc", "next_dc")
STOPS = (None, 3, 5, 7.5, 10, 15)

def first_at_or_after(indices, start, n):
    k = np.searchsorted(indices, start)
    return int(indices[k]) if k < len(indices) else n

def simulate(d, ticker, group):
    op, lo, cl, ma5, ma25 = [d[k].to_numpy(float) for k in ("Open","Low","Close","MA5","MA25")]
    dates = d.Date.to_numpy()
    n = len(d)
    above = np.flatnonzero(cl > ma5)
    below = np.flatnonzero(cl < ma5)
    gc = np.flatnonzero(d.GC.to_numpy())
    dc = np.flatnonzero(d.DC.to_numpy())
    eligible = np.flatnonzero(d.DC.to_numpy() & (d.Turnover20.to_numpy() >= 100_000_000)
        & np.isfinite(d.ADX.to_numpy()) & np.isfinite(di_spread(d))
        & np.isfinite(ma25) & (ma25 > 0))
    records = []
    for mode in EXITS:
        for stop in STOPS:
            blocked = -1
            for s in eligible:
                e = int(s)+1
                if s < blocked or e >= n:
                    continue
                p = op[e]
                a = first_at_or_after(above, e, n)
                g = first_at_or_after(gc, e, n)
                if mode == "ma5_above":
                    signal = a
                elif mode == "ma5_rebreak_down":
                    signal = first_at_or_after(below, a+1, n)
                elif mode == "gc":
                    signal = g
                else:
                    # Require an intervening GC; a repeated DC after equality is not enough.
                    signal = first_at_or_after(dc, g+1, n)
                closed = signal+1 < n
                end = signal+1 if closed else n-1
                price = op[end] if closed else cl[end]
                reason = mode if closed else "open_marked"
                if stop is not None:
                    level = p*(1-stop/100)
                    # A scheduled next-open sale has priority over later intraday movements.
                    last = end-1 if closed else end
                    hits = np.flatnonzero(lo[e:last+1] <= level)
                    if len(hits):
                        end = e+int(hits[0])
                        price = min(op[end], level)
                        reason = "stop"
                        closed = True
                blocked = end if closed else n
                ret = (price/p-1)*100
                records.append(dict(universe=group,ticker=ticker,exit_rule=mode,
                    stop_pct="none" if stop is None else str(stop),dc_date=dates[s],
                    entry_date=dates[e],exit_date=dates[end],entry_price=p,exit_price=price,
                    status="closed" if closed else "open_marked",exit_reason=reason,
                    holding_sessions=end-e,return_pct=ret,pnl_yen=NOTIONAL*ret/100))
    return records

def metrics(t):
    r=t.return_pct
    w=t.loc[r>0,"pnl_yen"]
    l=t.loc[r<0,"pnl_yen"]
    gross=w.sum()
    loss=-l.sum()
    days=t.holding_sessions.sum()
    return dict(trades=len(t),closed_trades=int((t.status=="closed").sum()),
        open_trades=int((t.status=="open_marked").sum()),pnl_yen=t.pnl_yen.sum(),
        mean_return_pct=r.mean(),median_return_pct=r.median(),
        win_rate_pct=100*(r>0).mean(),profit_factor=gross/loss if loss else np.nan,
        gross_profit_yen=gross,gross_loss_yen=loss,mean_win_pct=r[r>0].mean(),
        mean_loss_pct=r[r<0].mean(),worst_return_pct=r.min(),best_return_pct=r.max(),
        wins=int((r>0).sum()),losses=int((r<0).sum()),flat=int((r==0).sum()),
        loss_10_count=int((r<=-10).sum()),loss_20_count=int((r<=-20).sum()),
        gain_10_count=int((r>=10).sum()),gain_20_count=int((r>=20).sum()),
        stop_exits=int((t.exit_reason=="stop").sum()),
        mean_holding_sessions=t.holding_sessions.mean(),
        return_per_exposure_session_pct=r.sum()/max(1,(t.holding_sessions.clip(lower=1)).sum()),
        total_holding_sessions=days)

def self_test():
    global di_spread
    orig=di_spread
    di_spread=lambda d: np.ones(len(d))
    try:
        n=10
        d=pd.DataFrame(dict(Date=pd.date_range("2024-01-01",periods=n).strftime("%Y-%m-%d"),
            Open=[100,100,100,102,105,107,103,101,100,99],
            Low=[99,99,98,101,104,106,102,100,99,98],
            Close=[99,99,102,105,107,103,101,100,99,98],
            MA5=[100,100,100,100,100,104,104,104,104,104],
            MA25=[105]*n,ADX=[25]*n,Turnover20=[1e9]*n,
            DC=[True,False,False,False,False,False,True,False,False,False],
            GC=[False,False,False,True,False,False,False,False,False,False]))
        a=pd.DataFrame(simulate(d,"TEST","TEST"))
        b=a[(a.stop_pct=="none")&(a.dc_date==d.Date.iloc[0])].set_index("exit_rule")
        assert b.loc["ma5_above","exit_date"]==d.Date.iloc[3]
        assert b.loc["ma5_rebreak_down","exit_date"]==d.Date.iloc[6]
        assert b.loc["gc","exit_date"]==d.Date.iloc[4]
        assert b.loc["next_dc","exit_date"]==d.Date.iloc[7]
        d.loc[2,["Open","Low"]]=[90,89]
        a=pd.DataFrame(simulate(d,"TEST","TEST"))
        b=a[(a.stop_pct=="5")&(a.dc_date==d.Date.iloc[0])]
        assert len(b)==4 and (b.exit_price==90).all() and (b.exit_reason=="stop").all()
        d.loc[2,["Open","Low"]]=[100,94]
        a=pd.DataFrame(simulate(d,"TEST","TEST"))
        b=a[(a.stop_pct=="5")&(a.dc_date==d.Date.iloc[0])]
        assert len(b)==4 and (b.exit_price==95).all()
        d.loc[2,"Low"]=98
        d.loc[3,"Low"]=80
        a=pd.DataFrame(simulate(d,"TEST","TEST"))
        b=a[(a.stop_pct=="5")&(a.dc_date==d.Date.iloc[0])&(a.exit_rule=="ma5_above")]
        assert len(b)==1 and b.iloc[0].exit_price==102 and b.iloc[0].exit_reason=="ma5_above"
    finally:
        di_spread=orig
    print("Synthetic exit and stop tests passed",flush=True)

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
            records.extend(simulate(indicators(d),ticker,group))
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    t=pd.DataFrame(records)
    summary,yearly=[],[]
    for group in [*groups,"Combined"]:
        u=t if group=="Combined" else t[t.universe==group]
        for (mode,stop),a in u.groupby(["exit_rule","stop_pct"],sort=False):
            meta=dict(universe=group,exit_rule=mode,stop_pct=stop)
            c=a[a.status=="closed"]
            for scope,b in (("all_marked",a),("closed_only",c)):
                summary.append(dict(**meta,scope=scope,**metrics(b)))
            for year in range(int(START[:4]),int(END[:4])+1):
                yearly.append(dict(**meta,entry_year=year,**metrics(c[c.entry_date.str.startswith(str(year))])))
    s=pd.DataFrame(summary)
    # The original comparison was short; validate the exact inverse of its baseline.
    old=pd.read_csv(OUT/"dc_ma5_unfiltered_summary.csv")
    b=s[(s.exit_rule=="ma5_above")&(s.stop_pct=="none")].merge(old,on=["universe","scope"],suffixes=("_new","_old"),validate="one_to_one")
    assert len(b)==len(old)==6
    for k in ("trades","closed_trades","open_trades","flat"):
        assert (b[k+"_new"]==b[k+"_old"]).all(),k
    assert (b.wins_new==b.losses_old).all() and (b.losses_new==b.wins_old).all()
    assert np.allclose(b.pnl_yen_new,-b.pnl_yen_old,atol=.02,rtol=0)
    assert np.allclose(b.mean_return_pct_new,-b.mean_return_pct_old,atol=1e-9,rtol=0)
    OUT.mkdir(exist_ok=True)
    s.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    # Full trade records are compressed to stay below GitHub's file size limit.
    t.to_csv(OUT/f"{PREFIX}_trades.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame([dict(matched=True,rows=len(b),max_pnl_delta_yen=(b.pnl_yen_new+b.pnl_yen_old).abs().max())]).to_csv(OUT/f"{PREFIX}_baseline.csv",index=False)
    print(s[(s.universe=="Combined")&(s.scope=="closed_only")].to_string(index=False))

if __name__=="__main__":
    main()
