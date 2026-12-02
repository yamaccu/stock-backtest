"""DI filter sweep at GC and/or confirmed breakout; long only, no partial exits."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from filter_sweep import metrics

OUT = Path("results")
BASES = {"A": (15, None, None), "B": (15, 20, 2), "C": (15, 20, 1)}
RULES = [("none", None)] + [(stage, threshold) for stage in ("gc", "breakout", "both") for threshold in (0, 5, 10, 15, 20)]
KEYS = [(base, stage, threshold) for base in BASES for stage, threshold in RULES]
SPLIT = "2025-01-01"

def di_spread(d):
    h, l, c = d.High, d.Low, d.Close
    up, down = h.diff(), -l.diff()
    p = up.where((up > down) & (up > 0), 0.0)
    m = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    p.iloc[0] = m.iloc[0] = tr.iloc[0] = np.nan
    denom = tr.rolling(14).sum().replace(0, np.nan)
    return (100*(p.rolling(14).sum()-m.rolling(14).sum())/denom).to_numpy()

def simulate_long(d, ticker, eligible, signal_ok):
    watch = pending = pos = None
    records = []
    def finish(i, price, closed):
        r = price/pos["entry_price"]-1
        records.append(dict(ticker=ticker, **pos, exit_date=d.iloc[i].Date,
                            status="closed" if closed else "open_marked",
                            return_no_half=r, holding_sessions=i-pos["entry_index"]))
    for i, r in enumerate(d.itertuples(index=False)):
        op, lo, cl = r.Open, r.Low, r.Close
        if pos is not None and pos["exit_pending"]:
            finish(i, op, True)
            pos = None
        if pending is not None:
            if pos is None and pending["line"] < op <= pending["line"]*1.03:
                pos = dict(gc_date=pending["gc_date"], signal_date=pending["date"],
                           entry_date=r.Date, entry_index=i, entry_price=op, exit_pending=False)
                watch = None
            pending = None
        if pos is not None:
            if r.DC:
                pos["exit_pending"] = True
            continue
        if r.DC:
            watch = None
        if r.GC:
            watch = None
            if eligible[i]:
                watch = dict(start=i, gc_date=r.Date, line=r.PriorHigh, gc_low=lo, below_ma=0, below_low=0)
        if watch is not None:
            age = i-watch["start"]
            watch["below_ma"] = watch["below_ma"]+1 if cl < r.MA25 else 0
            watch["below_low"] = watch["below_low"]+1 if cl < watch["gc_low"] else 0
            if age > 20 or watch["below_ma"] >= 3 or watch["below_low"] >= 3:
                watch = None
            else:
                # If DI fails at a breakout close, keep watching until expiry.
                if 1 <= age <= 20 and cl > watch["line"] and signal_ok[i]:
                    pending = dict(date=r.Date, gc_date=watch["gc_date"], line=watch["line"])
                if age == 20:
                    watch = None
    if pos is not None:
        finish(len(d)-1, d.iloc[-1].Close, False)
    return records

def trade_key(x):
    return (x["ticker"], x["entry_date"])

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
        if d.empty or d.Date.duplicated().any() or d[cols].isna().any().any() or (d[["Open","High","Low","Close"]] <= 0).any().any():
            raise ValueError(f"Invalid data: {ticker}")
        total_rows += len(d)
        all_dates.update(d.Date)
        d = indicators(d)
        spread = di_spread(d)
        adx, prior = d.ADX.to_numpy(), d.PriorHigh.to_numpy()
        gap = 100*(1-d.Close.to_numpy()/prior)
        valid = d.GC.to_numpy() & (d.Turnover20 >= 100_000_000).to_numpy() & np.isfinite(prior) & (prior>0)
        all_ok = np.ones(len(d),dtype=bool)
        di_masks = {v: (spread>0 if v==0 else spread>=v) for v in (0,5,10,15,20)}
        cache = {}
        for base,(amin,amax,gmax) in BASES.items():
            base_ok = valid & (adx>=amin)
            if amax is not None:
                base_ok &= adx<=amax
            if gmax is not None:
                base_ok &= gap<=gmax+1e-10
            for stage,threshold in RULES:
                k = (base,stage,threshold)
                eligible = base_ok & di_masks[threshold] if stage in ("gc","both") else base_ok
                signal_ok = di_masks[threshold] if stage in ("breakout","both") else all_ok
                token = (eligible.tobytes(),signal_ok.tobytes())
                if token not in cache:
                    cache[token] = simulate_long(d,ticker,eligible,signal_ok)
                records[k].extend(cache[token])
                counts = watch_counts[k]
                for date in d.loc[eligible,"Date"]:
                    counts[date] = counts.get(date,0)+1
        if n%50==0 or n==len(codes):
            print(f"Processed {n}/{len(codes)}",flush=True)
    # Refuse to publish results unless all three no-DI baselines reproduce the prior run.
    reference = pd.read_csv(OUT/"adx_upper_sweep.csv",dtype={"adx_max":str,"gap_max_pct":str},keep_default_na=False)
    for base,(amin,amax,gmax) in BASES.items():
        ref = reference[(reference.adx_min.astype(str)==str(amin)) &
                        (reference.adx_max==("none" if amax is None else str(amax))) &
                        (reference.gap_max_pct==("none" if gmax is None else str(gmax)))]
        m = metrics(records[(base,"none",None)])
        if len(ref)!=1 or int(ref.iloc[0].trades)!=m["trades"] or abs(float(ref.iloc[0].pnl_yen)-m["pnl_yen"])>0.02:
            raise RuntimeError(f"Baseline mismatch: {base}; data or execution changed")
    rows, yearly = [], []
    for base,stage,threshold in KEYS:
        k = (base,stage,threshold)
        rr = records[k]
        closed = [x for x in rr if x["status"]=="closed"]
        baseline = records[(base,"none",None)]
        bc = [x for x in baseline if x["status"]=="closed"]
        big = [x for x in closed if x["return_no_half"]>=.30]
        huge = [x for x in closed if x["return_no_half"]>=.50]
        bb = {trade_key(x) for x in bc if x["return_no_half"]>=.30}
        bh = {trade_key(x) for x in bc if x["return_no_half"]>=.50}
        keys = {trade_key(x) for x in closed}
        early = [x for x in closed if x["entry_date"]<SPLIT and x["exit_date"]<SPLIT]
        late = [x for x in closed if x["entry_date"]>=SPLIT]
        m,c,e,l = map(metrics,(rr,closed,early,late))
        wc = watch_counts[k]
        base_gc = sum(watch_counts[(base,"none",None)].values())
        amin,amax,gmax = BASES[base]
        label = "none" if threshold is None else threshold
        rows.append(dict(base=base,adx_min=amin,adx_max=amax,gap_max_pct=gmax,di_stage=stage,di_diff_min=label,**m,
                         closed_trades=len(closed),closed_pnl_yen=c["pnl_yen"],closed_mean_return_pct=c["mean_return_pct"],closed_pf=c["profit_factor"],
                         trade_reduction_pct=100*(1-len(rr)/len(baseline)),avg_daily_entries=len(rr)/len(all_dates),
                         eligible_gc=sum(wc.values()),avg_daily_eligible_gc=sum(wc.values())/len(all_dates),max_daily_eligible_gc=max(wc.values(),default=0),
                         gc_reduction_pct=100*(1-sum(wc.values())/base_gc),
                         big30_count=len(big),big30_rate_pct=100*len(big)/len(closed) if closed else np.nan,
                         big30_pnl_yen=sum(x["return_no_half"]*NOTIONAL for x in big),
                         big30_original_retained_pct=100*len(bb & keys)/len(bb) if bb else np.nan,
                         big50_count=len(huge),big50_original_retained_pct=100*len(bh & keys)/len(bh) if bh else np.nan,
                         early_trades=e["trades"],early_mean_return_pct=e["mean_return_pct"],early_pf=e["profit_factor"],
                         late_trades=l["trades"],late_mean_return_pct=l["mean_return_pct"],late_pf=l["profit_factor"]))
        for year in sorted({x[:4] for x in all_dates}):
            cohort=[x for x in closed if x["entry_date"].startswith(year)]
            yearly.append(dict(base=base,di_stage=stage,di_diff_min=label,entry_year=year,**metrics(cohort)))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"di_sweep.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/"di_sweep_yearly.csv",index=False)
    print(f"Tickers={len(codes)}, rows={total_rows}, sessions={len(all_dates)}; all baselines matched")
    print(summary[["base","di_stage","di_diff_min","trades","mean_return_pct","profit_factor","big30_count","big30_original_retained_pct","avg_daily_eligible_gc"]].to_string(index=False))

if __name__=="__main__":
    main()
