"""Unfiltered DC short, MA5 close exit: rank realized trades by return."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from small500_comparison import load_codes, UNIVERSES, START, END, COLS
from dc_exit_ma_sweep import candidates, metrics, self_test
from dc_ma25_exit_sweep import select_trades

OUT=Path("results")
PREFIX="dc_ma5_unfiltered"

def rsi14(close):
    # Same EWM convention as marketdata/fetch_data.py.
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    return (100-100/(1+gain/loss)).mask((gain==0)&(loss==0),50.0).mask((gain>0)&(loss==0),100.0).mask((gain==0)&(loss>0),0.0)

def main():
    self_test()
    for slope,expected in ((1,100),(-1,0),(0,50)):
        assert rsi14(pd.Series(100+slope*np.arange(30))).iloc[-1]==expected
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
            d=indicators(d)
            d["RSI14"]=rsi14(d.Close)
            # Match prior sweep's warm-up, entry, MA5 exit and overlap rules exactly.
            for r in candidates(d,ticker,5):
                if r["target_pct"]!="none":
                    continue
                s=r["dc_index"]
                row=d.iloc[s]
                r.update(universe=group,turnover20_yen=row.Turnover20,dc_close=row.Close,
                         dc_ma5=row.MA5,dc_adx=row.ADX,dc_rsi14=row.RSI14)
                for n in (5,10,20):
                    # From n sessions before DC through the confirmed DC close.
                    r[f"dc_ret{n}_pct"]=100*(row.Close/d.Close.iloc[s-n]-1) if s>=n else np.nan
                records.append(r)
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    a=pd.DataFrame(records).sort_values(["ticker","dc_index"]).reset_index(drop=True)
    t=select_trades(a,None,None).copy()
    c=t[t.status=="closed"].copy()
    summary=[]
    for group in [*groups,"Combined"]:
        u=t if group=="Combined" else t[t.universe==group]
        for scope,b in (("all_marked",u),("closed_only",u[u.status=="closed"])):
            summary.append(dict(universe=group,scope=scope,**metrics(b)))
    s=pd.DataFrame(summary)
    # Fail if the frozen prior baseline differs: no silent rule or data changes.
    old=pd.read_csv(OUT/"dc_exit_ma_sweep_ranked.csv",dtype={"di_min":str,"gap_cap_pct":str,"target_pct":str})
    b=old[(old.exit_ma==5)&(old.universe=="Combined")&(old.di_min=="none")&(old.gap_cap_pct=="none")&(old.target_pct=="none")&(old.scope=="all_marked")]
    assert len(b)==1
    prev=b.iloc[0]
    now=s[(s.universe=="Combined")&(s.scope=="all_marked")].iloc[0]
    for k in ("trades","closed_trades","open_trades","wins","losses","flat"):
        assert now[k]==prev[k], f"Baseline mismatch: {k}"
    assert abs(now.pnl_yen-prev.pnl_yen)<=.02,"Baseline PnL mismatch"
    assert abs(now.mean_return_pct-prev.mean_return_pct)<1e-9,"Baseline mean mismatch"
    rank=c[c.return_pct>0].sort_values(["return_pct","ticker","entry_date"],ascending=[False,True,True]).head(20).copy()
    rank.insert(0,"rank",range(1,len(rank)+1))
    assert len(rank)==20
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT/f"{PREFIX}_trades.csv",index=False)
    s.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    rank.to_csv(OUT/f"{PREFIX}_top20.csv",index=False)
    print("Prior baseline matched")
    print(rank[["rank","universe","ticker","dc_date","entry_date","exit_date","entry_price","exit_price","return_pct","pnl_yen","holding_sessions","di_diff_pct","dc_rsi14","dc_ret5_pct"]].to_string(index=False))
if __name__=="__main__":
    main()
