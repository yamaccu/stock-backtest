"""Long-only GC ADX lower/upper bounds and high-gap sweep."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, simulate, NOTIONAL

ADX_LEVELS = (None, 5, 10, 15)
ADX_MAX = (20, 25, 30, 35, None)
GAPS = (None, 2, 1)
SPLIT = "2025-01-01"
OUT = Path("results")
KEYS = [(a, b, g) for a in ADX_LEVELS for b in ADX_MAX for g in GAPS]

def metrics(records):
    r = np.asarray([x["return_no_half"] for x in records], dtype=float)
    win = r[r>0].sum()
    loss = -r[r<0].sum()
    return dict(trades=len(r), pnl_yen=round(float(r.sum()*NOTIONAL),2),
                mean_return_pct=round(float(r.mean()*100),6) if len(r) else np.nan,
                win_rate_pct=round(float((r>0).mean()*100),4) if len(r) else np.nan,
                profit_factor=round(float(win/loss),6) if loss else np.nan)

def main():
    OUT.mkdir(exist_ok=True)
    codes = pd.read_csv("tickers.csv", dtype=str)["ticker"].str.strip().str.upper().str.replace(r"\.T$", "", regex=True)
    if codes.empty or codes.duplicated().any():
        raise ValueError("Empty or duplicate universe")
    records = {k: [] for k in KEYS}
    watch_counts = {k: {} for k in KEYS}
    all_dates = set()
    total_rows = 0
    cols = ["Date","Open","High","Low","Close","Volume"]
    for n, ticker in enumerate(codes, 1):
        d = pd.read_csv(Path("data")/f"{ticker}.csv")[cols].sort_values("Date").reset_index(drop=True)
        if d.empty or d.Date.duplicated().any() or d[cols].isna().any().any() or (d[["Open","High","Low","Close"]] <= 0).any().any():
            raise ValueError(f"Invalid data: {ticker}")
        all_dates.update(d.Date)
        total_rows += len(d)
        d = indicators(d)
        gc = d.GC.to_numpy()
        adx = d.ADX.to_numpy(copy=True)
        liquid = (d.Turnover20 >= 100_000_000).to_numpy()
        prior = d.PriorHigh.to_numpy()
        gap = 100*(1-d.Close.to_numpy()/prior)
        valid = gc & liquid & np.isfinite(prior) & (prior > 0)
        # Preserve GC/DC events and all watch/entry/exit mechanics; change only
        # eligibility at the GC close. The original simulator hardcodes ADX >= 15.
        # Raise eligible sub-15 values to 15 only for that simulator gate;
        # actual ADX determines eligibility above. No other rule reads ADX.
        # Cache identical eligible GC sets within each ticker.
        cache = {}
        for a, b, g in KEYS:
            eligible = valid & np.isfinite(adx)
            if a is not None:
                eligible &= adx >= a
            if b is not None:
                eligible &= adx <= b
            if g is not None:
                eligible &= gap <= g + 1e-10
            token = eligible.tobytes()
            if token not in cache:
                d["ADX"] = np.where(gc, np.where(eligible, np.maximum(adx, 15.0), np.nan), adx)
                cache[token] = simulate(d, ticker, "long")
            records[(a,b,g)].extend(cache[token])
            counts = watch_counts[(a,b,g)]
            for date in d.loc[eligible,"Date"]:
                counts[date] = counts.get(date,0)+1
        if n % 50 == 0 or n == len(codes):
            print(f"Processed {n}/{len(codes)} tickers", flush=True)

    baseline = metrics(records[(15,None,None)])
    base_watch = sum(watch_counts[(15,None,None)].values())
    rows, yearly = [], []
    for a,b,g in KEYS:
        rr = records[(a,b,g)]
        closed = [x for x in rr if x["status"]=="closed"]
        # The early sample excludes positions still open at the split, to
        # prevent later exits from contributing to historical selection.
        early = [x for x in closed if x["entry_date"] < SPLIT and x["exit_date"] < SPLIT]
        late = [x for x in closed if x["entry_date"] >= SPLIT]
        m, e, l, c = map(metrics,(rr,early,late,closed))
        wc = watch_counts[(a,b,g)]
        watch = sum(wc.values())
        row = dict(adx_min="none" if a is None else a, adx_max="none" if b is None else b, gap_max_pct="none" if g is None else g,
                   **m, closed_trades=len(closed), open_trades=len(rr)-len(closed),
                   closed_pnl_yen=c["pnl_yen"], closed_mean_return_pct=c["mean_return_pct"],
                   closed_profit_factor=c["profit_factor"],
                   eligible_gc=watch, avg_daily_eligible_gc=watch/len(all_dates),
                   max_daily_eligible_gc=max(wc.values(),default=0),
                   avg_daily_entries=len(rr)/len(all_dates),
                   trade_reduction_pct=100*(1-len(rr)/baseline["trades"]),
                   gc_reduction_pct=100*(1-watch/base_watch),
                   pnl_retention_pct=100*m["pnl_yen"]/baseline["pnl_yen"] if baseline["pnl_yen"] else np.nan,
                   early_trades=e["trades"], early_mean_return_pct=e["mean_return_pct"], early_pf=e["profit_factor"],
                   late_trades=l["trades"], late_mean_return_pct=l["mean_return_pct"], late_pf=l["profit_factor"])
        rows.append(row)
        for year in sorted({x[:4] for x in all_dates}):
            cohort = [x for x in rr if x["entry_date"].startswith(year)]
            yearly.append(dict(adx_min=row["adx_min"],adx_max=row["adx_max"],gap_max_pct=row["gap_max_pct"],entry_year=year,**metrics(cohort)))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"adx_upper_sweep.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/"adx_upper_sweep_yearly.csv",index=False)
    print(f"Tickers={len(codes)}, daily rows={total_rows}, sessions={len(all_dates)}")
    print(f"Baseline: {baseline}")
    if (OUT/"summary.csv").exists():
        old = pd.read_csv(OUT/"summary.csv")
        old = old[(old.scenario=="no_half") & (old.side=="long") & (old.scope=="all_marked")]
        if len(old)==1:
            ref=old.iloc[0]
            same=baseline["trades"]==ref.trades and abs(baseline["pnl_yen"]-ref.pnl_yen)<0.02
            print("Original baseline match:",same,flush=True)
            if not same:
                raise RuntimeError("Baseline mismatch; verify data and simulator before comparing.")
    print(summary[["adx_min","adx_max","gap_max_pct","trades","pnl_yen","mean_return_pct","profit_factor","eligible_gc","trade_reduction_pct","late_mean_return_pct"]].to_string(index=False))

if __name__ == "__main__":
    main()
