"""Analyze B trades by ex-ante MA25 distance and ADX, without changing the trading rule."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import START, END, COLS

OUT = Path("results")
PREFIX = "b_entry_extension"
GAPS = [-np.inf,0,2.5,5,7.5,10,12.5,15,20,25,np.inf]
GAP_LABELS = ["<0","0-2.5","2.5-5","5-7.5","7.5-10","10-12.5","12.5-15","15-20","20-25",">=25"]
ADX_BINS = [-np.inf,15,20,25,30,35,40,np.inf]
ADX_LABELS = ["<15","15-20","20-25","25-30","30-35","35-40",">=40"]
THRESHOLDS = [5,7.5,10,12.5,15,20,25]

def summarize(t):
    c = t[t.status=="closed"]
    r = c.return_no_half.to_numpy(float)*100
    w,l = r[r>0],r[r<0]
    return dict(trades=len(t),closed=len(c),open=len(t)-len(c),
                closed_pnl_yen=float(r.sum()*NOTIONAL/100),
                mean_return_pct=float(r.mean()) if len(r) else np.nan,
                median_return_pct=float(np.median(r)) if len(r) else np.nan,
                win_rate_pct=float((r>0).mean()*100) if len(r) else np.nan,
                pf=float(w.sum()/-l.sum()) if len(l) else np.nan,
                mean_win_pct=float(w.mean()) if len(w) else np.nan,
                mean_loss_pct=float(l.mean()) if len(l) else np.nan,
                worst_return_pct=float(r.min()) if len(r) else np.nan,
                best_return_pct=float(r.max()) if len(r) else np.nan,
                loss10_count=int((r<=-10+1e-9).sum()),
                loss15_count=int((r<=-15+1e-9).sum()),
                loss20_count=int((r<=-20+1e-9).sum()),
                loss10_rate_pct=float((r<=-10+1e-9).mean()*100) if len(r) else np.nan,
                win15_count=int((r>=15-1e-9).sum()),
                win30_count=int((r>=30-1e-9).sum()),
                win50_count=int((r>=50-1e-9).sum()),
                mean_holding_sessions=float(c.holding_sessions.mean()),
                all_marked_mean_return_pct=float(t.return_no_half.mean()*100),
                all_marked_pnl_yen=float(t.return_no_half.sum()*NOTIONAL))

def main():
    t = pd.read_csv(OUT/"small500_comparison_trades.csv",dtype={"ticker":str,"gc_date":str,"signal_date":str,"entry_date":str,"exit_date":str})
    t = t.loc[t.rule=="B"].copy()
    if t.duplicated(["ticker","entry_date"]).any() or len(t)!=1008 or (t.status=="closed").sum()!=993:
        raise ValueError("Unexpected original B trade history")
    rows=[]
    for ticker,sub in t.groupby("ticker",sort=False):
        d=pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
        d=d.loc[d.Date.between(START,END)].sort_values("Date").reset_index(drop=True)
        if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any():
            raise ValueError(f"Invalid OHLCV: {ticker}")
        d=indicators(d)
        d["DIspread"]=di_spread(d)
        ix={date:i for i,date in enumerate(d.Date)}
        for x in sub.to_dict("records"):
            i,s,g,e=(ix[x[k]] for k in ("entry_date","signal_date","gc_date","exit_date"))
            if i!=s+1 or g>=i or not bool(d.iloc[g].GC):
                raise ValueError(f"Original signal not reproduced: {ticker} {x['entry_date']}")
            p=d.iloc[i]; prev=d.iloc[s]; gc=d.iloc[g]; end=d.iloc[e]
            exit_price=end.Open if x["status"]=="closed" else end.Close
            if not np.isclose(p.Open,x["entry_price"],rtol=0,atol=1e-7) or not np.isclose(exit_price/p.Open-1,x["return_no_half"],rtol=0,atol=1e-9):
                raise ValueError(f"Original price mismatch: {ticker} {x['entry_date']}")
            if not np.isfinite([prev.MA25,prev.ADX,prev.DIspread,gc.MA25,gc.ADX,gc.DIspread]).all():
                raise ValueError(f"Missing indicator: {ticker} {x['entry_date']}")
            rows.append(dict(**x,exit_price=exit_price,return_pct=x["return_no_half"]*100,
                             prev_ma25=prev.MA25,signal_close=prev.Close,
                             entry_gap_pct=100*(p.Open/prev.MA25-1),
                             signal_gap_pct=100*(prev.Close/prev.MA25-1),
                             gc_gap_pct=100*(gc.Close/gc.MA25-1),
                             signal_adx=prev.ADX,gc_adx=gc.ADX,
                             signal_di_diff=prev.DIspread,gc_di_diff=gc.DIspread,
                             breakout_line=gc.PriorHigh,entry_breakout_gap_pct=100*(p.Open/gc.PriorHigh-1)))
    z=pd.DataFrame(rows)
    if len(z)!=len(t) or abs(z.return_no_half.sum()*NOTIONAL-6153477.73)>.02:
        raise ValueError("Original B baseline mismatch")
    z["entry_gap_band"]=pd.cut(z.entry_gap_pct,GAPS,labels=GAP_LABELS,right=False)
    z["signal_adx_band"]=pd.cut(z.signal_adx,ADX_BINS,labels=ADX_LABELS,right=False)
    bins,thresholds,adx,cross,yearly=[],[],[],[],[]
    for group in ["TOPIX500","Small500","Combined"]:
        a=z if group=="Combined" else z[z.universe==group]
        for label in ["all"]+GAP_LABELS:
            b=a if label=="all" else a[a.entry_gap_band==label]
            bins.append(dict(universe=group,entry_gap_band=label,**summarize(b)))
        for th in THRESHOLDS:
            for relation,b in [("at_or_above",a[a.entry_gap_pct>=th]),("below",a[a.entry_gap_pct<th])]:
                thresholds.append(dict(universe=group,gap_threshold_pct=th,relation=relation,**summarize(b)))
        for label in ADX_LABELS:
            b=a[a.signal_adx_band==label]
            adx.append(dict(universe=group,signal_adx_band=label,**summarize(b)))
            for gap in GAP_LABELS:
                cross.append(dict(universe=group,signal_adx_band=label,entry_gap_band=gap,**summarize(b[b.entry_gap_band==gap])))
        for year in sorted(a.entry_date.str[:4].unique()):
            y=a[a.entry_date.str.startswith(year)]
            for label in ["all"]+GAP_LABELS:
                b=y if label=="all" else y[y.entry_gap_band==label]
                yearly.append(dict(universe=group,entry_year=year,entry_gap_band=label,**summarize(b)))
    z=z.sort_values(["entry_gap_pct","entry_date"],ascending=[False,True])
    outputs={"trades":z,"high_gap_trades":z[z.entry_gap_pct>=10],
             "gap_bands":pd.DataFrame(bins),"thresholds":pd.DataFrame(thresholds),
             "adx_bands":pd.DataFrame(adx),"gap_adx":pd.DataFrame(cross),"yearly":pd.DataFrame(yearly)}
    for name,frame in outputs.items():
        frame.to_csv(OUT/f"{PREFIX}_{name}.csv",index=False)
    print("Baseline verified: 1008 trades, 993 closed")
    print(outputs["gap_bands"].query("universe=='Combined'")[["entry_gap_band","closed","mean_return_pct","win_rate_pct","pf","worst_return_pct","loss10_count","win30_count"]].to_string(index=False))
    print("Top 20 entry gaps:")
    print(z[["universe","ticker","entry_date","entry_gap_pct","signal_adx","status","return_pct"]].head(20).to_string(index=False))

if __name__=="__main__":
    main()
