"""Independent DI thresholds and ADX lower-bound sweep, using the prior simulator."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread, simulate_long
from filter_sweep import metrics

OUT = Path("results")
ADX = (None, 5, 10, 15, 20)
DI = (15, 17.5, 20, 22.5, 25, 27.5, 30)
SIGNAL_DI = (None,) + DI
KEYS = [(a,g,b) for a in ADX for g in DI for b in SIGNAL_DI]
REF = (15,20,20)
SPLIT = "2025-01-01"

def label(x):
    return "none" if x is None else x

def trade_key(x):
    return x["ticker"], x["entry_date"]

def main():
    OUT.mkdir(exist_ok=True)
    codes = pd.read_csv("tickers.csv",dtype=str)["ticker"].str.strip().str.upper().str.replace(r"\.T$", "", regex=True)
    if codes.empty or codes.duplicated().any():
        raise ValueError("Empty or duplicate universe")
    records = {k: [] for k in KEYS}
    watch_counts = {k: {} for k in KEYS}
    all_dates = set()
    total_rows = 0
    cols = ["Date","Open","High","Low","Close","Volume"]
    for n,ticker in enumerate(codes,1):
        d = pd.read_csv(Path("data")/f"{ticker}.csv")[cols].sort_values("Date").reset_index(drop=True)
        if d.empty or d.Date.duplicated().any() or d[cols].isna().any().any() or (d[["Open","High","Low","Close"]]<=0).any().any():
            raise ValueError(f"Invalid data: {ticker}")
        total_rows += len(d)
        all_dates.update(d.Date)
        d = indicators(d)
        spread = di_spread(d)
        adx, prior = d.ADX.to_numpy(), d.PriorHigh.to_numpy()
        valid = d.GC.to_numpy() & (d.Turnover20>=100_000_000).to_numpy() & np.isfinite(prior) & (prior>0) & np.isfinite(adx)
        adx_masks = {a: valid if a is None else valid & (adx>=a) for a in ADX}
        di_masks = {v: spread>=v for v in DI}
        di_masks[None] = np.ones(len(d),dtype=bool)
        cache = {}
        for a in ADX:
            for g in DI:
                eligible = adx_masks[a] & di_masks[g]
                if not eligible.any():
                    continue
                dates = d.loc[eligible,"Date"].tolist()
                ek = eligible.tobytes()
                for b in SIGNAL_DI:
                    k = a,g,b
                    signal_ok = di_masks[b]
                    token = (ek,signal_ok.tobytes())
                    if token not in cache:
                        cache[token] = simulate_long(d,ticker,eligible,signal_ok)
                    records[k].extend(cache[token])
                    counts = watch_counts[k]
                    for date in dates:
                        counts[date] = counts.get(date,0)+1
        if n%50==0 or n==len(codes):
            print(f"Processed {n}/{len(codes)}",flush=True)

    # Validate several overlapping rules against the earlier DI sweep.
    old = pd.read_csv(OUT/"di_sweep.csv")
    for k,stage,threshold in [((15,15,None),"gc",15),((15,20,None),"gc",20),
                              ((15,15,15),"both",15),(REF,"both",20)]:
        ref = old[(old.base=="A") & (old.di_stage==stage) & (old.di_diff_min.astype(str)==str(threshold))]
        m = metrics(records[k])
        if len(ref)!=1 or int(ref.iloc[0].trades)!=m["trades"] or abs(float(ref.iloc[0].pnl_yen)-m["pnl_yen"])>0.02:
            raise RuntimeError(f"Baseline mismatch: {k}")
    baseline = records[REF]
    bm = metrics(baseline)
    bc = [x for x in baseline if x["status"]=="closed"]
    big_ref = {trade_key(x) for x in bc if x["return_no_half"]>=.30}
    huge_ref = {trade_key(x) for x in bc if x["return_no_half"]>=.50}
    base_gc = sum(watch_counts[REF].values())
    years = sorted({date[:4] for date in all_dates})
    rows, yearly = [], []
    for a,g,b in KEYS:
        k = a,g,b
        rr = records[k]
        closed = [x for x in rr if x["status"]=="closed"]
        big = [x for x in closed if x["return_no_half"]>=.30]
        huge = [x for x in closed if x["return_no_half"]>=.50]
        keys = {trade_key(x) for x in closed}
        early = [x for x in closed if x["entry_date"]<SPLIT and x["exit_date"]<SPLIT]
        late = [x for x in closed if x["entry_date"]>=SPLIT]
        m,c,e,l = map(metrics,(rr,closed,early,late))
        wc = watch_counts[k]
        annual = []
        for year in years:
            cohort = [x for x in closed if x["entry_date"].startswith(year)]
            y = metrics(cohort)
            yearly.append(dict(adx_min=label(a),gc_di_min=g,breakout_di_min=label(b),entry_year=year,**y))
            if y["trades"]:
                annual.append(y["mean_return_pct"])
        rows.append(dict(adx_min=label(a),gc_di_min=g,breakout_di_min=label(b),**m,
                         closed_trades=len(closed),closed_pnl_yen=c["pnl_yen"],closed_mean_return_pct=c["mean_return_pct"],closed_pf=c["profit_factor"],
                         mean_holding_sessions=float(np.mean([x["holding_sessions"] for x in rr])) if rr else np.nan,
                         trade_change_vs_ref_pct=100*(len(rr)/len(baseline)-1),
                         pnl_retention_vs_ref_pct=100*m["pnl_yen"]/bm["pnl_yen"] if bm["pnl_yen"] else np.nan,
                         avg_daily_entries=len(rr)/len(all_dates),
                         eligible_gc=sum(wc.values()),avg_daily_eligible_gc=sum(wc.values())/len(all_dates),
                         max_daily_eligible_gc=max(wc.values(),default=0),gc_change_vs_ref_pct=100*(sum(wc.values())/base_gc-1),
                         big30_count=len(big),big30_rate_pct=100*len(big)/len(closed) if closed else np.nan,
                         big30_pnl_yen=sum(x["return_no_half"]*NOTIONAL for x in big),
                         big30_ref_retained_pct=100*len(big_ref & keys)/len(big_ref) if big_ref else np.nan,
                         big50_count=len(huge),big50_ref_retained_pct=100*len(huge_ref & keys)/len(huge_ref) if huge_ref else np.nan,
                         early_trades=e["trades"],early_mean_return_pct=e["mean_return_pct"],early_pf=e["profit_factor"],
                         late_trades=l["trades"],late_mean_return_pct=l["mean_return_pct"],late_pf=l["profit_factor"],
                         closed_years=len(annual),positive_closed_years=sum(v>0 for v in annual),
                         worst_year_mean_return_pct=min(annual) if annual else np.nan))
    s = pd.DataFrame(rows)
    s.to_csv(OUT/"di_detail_sweep.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/"di_detail_sweep_yearly.csv",index=False)
    print(f"Tickers={len(codes)}, rows={total_rows}, sessions={len(all_dates)}, combinations={len(s)}; four baselines matched")
    print("Reference:",bm)
    print(s.sort_values("mean_return_pct",ascending=False).head(30)[["adx_min","gc_di_min","breakout_di_min","trades","mean_return_pct","profit_factor","closed_mean_return_pct","big30_count","avg_daily_eligible_gc","early_mean_return_pct","late_mean_return_pct"]].to_string(index=False))

if __name__=="__main__":
    main()
