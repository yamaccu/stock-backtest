"""Frozen-rule comparison of the original TOPIX500 and added Small500 universes."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread, simulate_long
from filter_sweep import metrics

OUT = Path("results")
START, END = "2021-12-02", "2026-12-02"
UNIVERSES = {"TOPIX500": "tickers_topix500.csv", "Small500": "tickers_small500.csv"}
RULES = {"A": (None,20,20), "B": (None,22.5,17.5), "C": (20,25,20)}
COLS = ["Date","Open","High","Low","Close","Volume"]

def load_codes(path):
    codes = pd.read_csv(path,dtype=str)["ticker"].str.strip().str.upper().str.replace(r"\.T$", "",regex=True)
    if codes.empty or codes.isna().any() or codes.duplicated().any():
        raise ValueError(f"Invalid ticker list: {path}")
    if not codes.str.fullmatch(r"(?:[0-9]{4}|[0-9]{3}[A-Z])").all():
        raise ValueError(f"Unexpected ticker format: {path}")
    return codes.tolist()

def describe(records):
    closed = [x for x in records if x["status"]=="closed"]
    c = metrics(closed)
    returns = np.array([x["return_no_half"] for x in closed],dtype=float)
    winners = returns[returns>0]
    losers = returns[returns<0]
    return dict(**metrics(records), closed_trades=len(closed),
                open_trades=len(records)-len(closed),
                closed_pnl_yen=c["pnl_yen"],
                closed_mean_return_pct=c["mean_return_pct"],closed_pf=c["profit_factor"],
                closed_win_rate_pct=c["win_rate_pct"],
                mean_holding_sessions=float(np.mean([x["holding_sessions"] for x in records])) if records else np.nan,
                mean_win_pct=float(winners.mean()*100) if len(winners) else np.nan,
                mean_loss_pct=float(losers.mean()*100) if len(losers) else np.nan,
                big30_count=int((returns>=.30).sum()),big50_count=int((returns>=.50).sum()),
                big30_rate_pct=float((returns>=.30).mean()*100) if len(returns) else np.nan,
                big30_pnl_yen=float(returns[returns>=.30].sum()*NOTIONAL))

def main():
    OUT.mkdir(exist_ok=True)
    codes = {g: load_codes(p) for g,p in UNIVERSES.items()}
    if set(codes["TOPIX500"]) & set(codes["Small500"]):
        raise ValueError("Overlapping universes; combined results would double-count")
    groups = {**codes,"Combined":codes["TOPIX500"]+codes["Small500"]}
    records = {(g,r):[] for g in codes for r in RULES}
    counts = {(g,r):{} for g in codes for r in RULES}
    coverage, dates = [], set()
    for group,tickers in codes.items():
        for i,ticker in enumerate(tickers,1):
            d = pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d = d.sort_values("Date").reset_index(drop=True)
            if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any():
                raise ValueError(f"Missing or duplicate data: {ticker}")
            if not d.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise ValueError(f"Invalid date: {ticker}")
            d = d.loc[d.Date.between(START,END)].reset_index(drop=True)
            if d.empty or not np.isfinite(d[COLS[1:]].to_numpy(dtype=float)).all() or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any():
                raise ValueError(f"Invalid OHLCV in comparison period: {ticker}")
            coverage.append(dict(universe=group,ticker=ticker,rows=len(d),first=d.Date.iloc[0],last=d.Date.iloc[-1]))
            dates.update(d.Date)
            d = indicators(d)
            adx, prior, spread = d.ADX.to_numpy(), d.PriorHigh.to_numpy(), di_spread(d)
            # Same warm-up and eligibility conventions as di_detail_sweep.py.
            valid = d.GC.to_numpy() & (d.Turnover20>=100_000_000).to_numpy() & np.isfinite(prior) & (prior>0) & np.isfinite(adx)
            for rule,(amin,gc,br) in RULES.items():
                eligible = valid & (spread>=gc)
                if amin is not None:
                    eligible &= adx>=amin
                rr = simulate_long(d,ticker,eligible,spread>=br)
                records[group,rule].extend(rr)
                wc = counts[group,rule]
                for date in d.loc[eligible,"Date"]:
                    wc[date] = wc.get(date,0)+1
            if i%100==0 or i==len(tickers):
                print(f"{group}: {i}/{len(tickers)}",flush=True)
    for rule in RULES:
        records["Combined",rule] = records["TOPIX500",rule]+records["Small500",rule]
        wc = counts["TOPIX500",rule].copy()
        for date,n in counts["Small500",rule].items():
            wc[date] = wc.get(date,0)+n
        counts["Combined",rule] = wc
    years = sorted({date[:4] for date in dates})
    summary, yearly, trades = [],[],[]
    for group,tickers in groups.items():
        for rule,(amin,gc,br) in RULES.items():
            rr = records[group,rule]
            wc = counts[group,rule]
            meta = dict(universe=group,rule=rule,adx_min="none" if amin is None else amin,
                        gc_di_min=gc,breakout_di_min=br)
            m = describe(rr)
            annual = []
            for year in years:
                cohort = [x for x in rr if x["entry_date"].startswith(year)]
                y = describe(cohort)
                yearly.append(dict(**meta,entry_year=year,**y))
                if y["closed_trades"]:
                    annual.append(y["closed_mean_return_pct"])
            summary.append(dict(**meta,tickers=len(tickers),period_start=START,period_end=END,
                                sessions=len(dates),notional_yen=NOTIONAL,**m,
                                trades_per_100_tickers=100*len(rr)/len(tickers),
                                eligible_gc=sum(wc.values()),
                                avg_daily_eligible_gc=sum(wc.values())/len(dates),
                                max_daily_eligible_gc=max(wc.values(),default=0),
                                avg_daily_entries=len(rr)/len(dates),
                                positive_closed_years=sum(v>0 for v in annual),closed_years=len(annual),
                                worst_year_closed_mean_return_pct=min(annual) if annual else np.nan))
            if group!="Combined":
                for x in rr:
                    trades.append(dict(**meta,**x,pnl_yen=x["return_no_half"]*NOTIONAL))
    # Compare with the historical TOPIX500 sweep. Differences are disclosed, not hidden.
    ref = pd.read_csv(OUT/"di_detail_sweep.csv",dtype={"adx_min":str,"breakout_di_min":str})
    checks = []
    for rule,(amin,gc,br) in RULES.items():
        row = ref[(ref.adx_min==("none" if amin is None else str(amin))) &
                  (ref.gc_di_min==gc) & (pd.to_numeric(ref.breakout_di_min,errors="coerce")==br)]
        if len(row)!=1:
            raise ValueError(f"Historical reference missing or ambiguous: {rule}")
        old = row.iloc[0]
        new = next(x for x in summary if x["universe"]=="TOPIX500" and x["rule"]==rule)
        match = int(old.trades)==new["trades"] and abs(float(old.pnl_yen)-new["pnl_yen"])<=.02
        checks.append(dict(rule=rule,matched=match,prior_trades=int(old.trades),
                           reproduced_trades=new["trades"],prior_pnl_yen=float(old.pnl_yen),
                           reproduced_pnl_yen=new["pnl_yen"],
                           prior_mean_return_pct=float(old.mean_return_pct),
                           reproduced_mean_return_pct=new["mean_return_pct"]))
        if not match:
            print(f"::warning::Historical TOPIX500 baseline differs for {rule}; inspect coverage or data changes.")
    s = pd.DataFrame(summary)
    s.to_csv(OUT/"small500_comparison.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/"small500_comparison_yearly.csv",index=False)
    pd.DataFrame(trades).drop(columns=["entry_index","exit_pending"],errors="ignore").to_csv(OUT/"small500_comparison_trades.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/"small500_comparison_coverage.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"small500_comparison_baseline.csv",index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    print(s[["universe","rule","tickers","trades","mean_return_pct","profit_factor","pnl_yen","closed_mean_return_pct","avg_daily_eligible_gc","big30_count"]].to_string(index=False))

if __name__=="__main__":
    main()
