"""Compare frozen B entry rules with DC and five MA periods, including consecutive MA25 exits."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread, simulate_long
from small500_comparison import START, END, UNIVERSES, COLS, load_codes
from b_entry_extension import summarize

OUT = Path("results")
PREFIX = "gc_exit_ma25_comparison"
MA_RULES = {"MA5": (5, 1), "MA10": (10, 1), "MA15": (15, 1),
            "MA20": (20, 1), "MA25": (25, 1), "MA25_2D": (25, 2),
            "MA25_3D": (25, 3)}
RULES = ["DC", *MA_RULES]
# Compare every alternative with DC, plus each non-DC rule against MA25.
PAIRS = [("DC", rule) for rule in MA_RULES] + [("MA25", rule) for rule in MA_RULES if rule != "MA25"]

def simulate_ma(d, ticker, eligible, signal_ok, period, consecutive=1):
    if (period, consecutive) not in MA_RULES.values():
        raise ValueError("Unsupported MA exit rule")
    below_count = 0
    # Keep the original watch/pending/entry logic from di_sweep.simulate_long.
    watch = pending = pos = None
    records = []
    def finish(i, price, closed):
        records.append(dict(ticker=ticker, **pos, exit_date=d.iloc[i].Date,
                            status="closed" if closed else "open_marked",
                            return_no_half=price/pos["entry_price"]-1,
                            holding_sessions=i-pos["entry_index"]))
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
                below_count = 0
            pending = None
        if pos is not None:
            # Count only completed closes during this position, including entry day.
            # An equal or above-MA close resets the count to zero.
            ma = getattr(r, f"MA{period}")
            below_count = below_count + 1 if cl < ma else 0
            if below_count >= consecutive:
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
                if 1 <= age <= 20 and cl > watch["line"] and signal_ok[i]:
                    pending = dict(date=r.Date, gc_date=watch["gc_date"], line=watch["line"])
                if age == 20:
                    watch = None
    if pos is not None:
        finish(len(d)-1, d.iloc[-1].Close, False)
    return records

def summarize_extended(t):
    c = t[t.status=="closed"]
    days = c.holding_sessions.sum()
    all_days = t.holding_sessions.sum()
    return dict(**summarize(t),
                closed_capital_days=int(days),
                closed_return_per_holding_day_pct=float(100*c.return_no_half.sum()/days) if days else np.nan,
                marked_capital_days=int(all_days),
                marked_return_per_holding_day_pct=float(100*t.return_no_half.sum()/all_days) if all_days else np.nan)

def main():
    OUT.mkdir(exist_ok=True)
    codes = {g: load_codes(p) for g,p in UNIVERSES.items()}
    if set(codes["TOPIX500"]) & set(codes["Small500"]):
        raise ValueError("Overlapping universes")
    all_trades = []
    for group, tickers in codes.items():
        for i, ticker in enumerate(tickers, 1):
            d = pd.read_csv(Path("data")/f"{ticker}.csv", usecols=COLS, dtype={"Date":str})
            d = d.loc[d.Date.between(START,END)].sort_values("Date").reset_index(drop=True)
            if (d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any()
                or not np.isfinite(d[COLS[1:]].to_numpy(float)).all()
                or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any()):
                raise ValueError(f"Invalid OHLCV: {ticker}")
            d = indicators(d)
            for period in (10, 15, 20):
                d[f"MA{period}"] = d.Close.rolling(period, min_periods=period).mean()
            prior, adx, spread = d.PriorHigh.to_numpy(), d.ADX.to_numpy(), di_spread(d)
            eligible = d.GC.to_numpy() & (d.Turnover20>=1e8).to_numpy() & np.isfinite(prior) & (prior>0) & np.isfinite(adx) & (spread>=22.5)
            simulations = {"DC": simulate_long(d,ticker,eligible,spread>=17.5)}
            for rule, (period, consecutive) in MA_RULES.items():
                simulations[rule] = simulate_ma(d,ticker,eligible,spread>=17.5,period,consecutive)
            for rule, rr in simulations.items():
                for x in rr:
                    all_trades.append(dict(universe=group,exit_rule=rule,**x))
            if i%100==0 or i==len(tickers):
                print(f"{group}: {i}/{len(tickers)}",flush=True)
    t = pd.DataFrame(all_trades)
    keys = ["universe","ticker","entry_date"]
    if t.duplicated(keys+["exit_rule"]).any():
        raise ValueError("Duplicate trades")
    t["pnl_yen"] = t.return_no_half*NOTIONAL
    # Confirm unchanged baseline against frozen historical trade rows.
    ref = pd.read_csv(OUT/"small500_comparison_trades.csv",dtype={"ticker":str})
    ref = ref.loc[ref.rule=="B"]
    a = t[t.exit_rule=="DC"]
    check = a.merge(ref,on=keys,how="outer",suffixes=("_new","_old"),indicator=True,validate="one_to_one")
    if (len(check)!=1008 or not (check["_merge"]=="both").all()
            or not (check.status_new==check.status_old).all()
            or not (check.exit_date_new==check.exit_date_old).all()
            or not np.allclose(check.return_no_half_new,check.return_no_half_old,rtol=0,atol=1e-9)
            or abs(a.pnl_yen.sum()-6153477.73)>.02):
        raise ValueError("Frozen B baseline mismatch")
    # Validate earlier MA exit results as well; the three previously tested rules
    # must reproduce the same counts and mark-to-market P&L before publication.
    for rule, closed, pnl in [("MA25", 998, 4829850.523358672), ("MA5", 1006, 630677.1129186057)]:
        old = t[t.exit_rule==rule]
        if len(old)!=1008 or (old.status=="closed").sum()!=closed or abs(old.pnl_yen.sum()-pnl)>.02:
            raise ValueError(f"Historical {rule} baseline mismatch")
    rows, yearly, pairs, paired_summary = [], [], [], []
    for group in ["TOPIX500","Small500","Combined"]:
        z = t if group=="Combined" else t[t.universe==group]
        for rule in RULES:
            b = z[z.exit_rule==rule]
            rows.append(dict(universe=group,exit_rule=rule,period_start=START,period_end=END,
                             notional_yen=NOTIONAL,**summarize_extended(b)))
            for year in sorted(z.entry_date.str[:4].unique()):
                y = b[b.entry_date.str.startswith(year)]
                yearly.append(dict(universe=group,exit_rule=rule,entry_year=year,**summarize_extended(y)))
        cols = keys+["status","exit_date","return_no_half","holding_sessions","pnl_yen"]
        for left, right in PAIRS:
            p = z[z.exit_rule==left][cols].merge(z[z.exit_rule==right][cols],on=keys,how="outer",
                      suffixes=("_base","_alt"),indicator=True,validate="one_to_one")
            p["base_rule"], p["alt_rule"] = left, right
            p["delta_return_pct"] = 100*(p.return_no_half_alt-p.return_no_half_base)
            p["delta_holding_sessions"] = p.holding_sessions_alt-p.holding_sessions_base
            p["delta_pnl_yen"] = p.pnl_yen_alt.fillna(0)-p.pnl_yen_base.fillna(0)
            q = p[(p.status_base=="closed") & (p.status_alt=="closed")]
            delta = q.delta_return_pct
            paired_summary.append(dict(universe=group,base_rule=left,alt_rule=right,
                shared_entries=int((p["_merge"]=="both").sum()),
                base_only=int((p["_merge"]=="left_only").sum()),alt_only=int((p["_merge"]=="right_only").sum()),
                both_closed=len(q),alt_better=int((delta>1e-8).sum()),base_better=int((delta< -1e-8).sum()),
                equal=int((delta.abs()<=1e-8).sum()),mean_delta_pct=float(delta.mean()),
                earlier_exit=int((q.delta_holding_sessions<0).sum()),later_exit=int((q.delta_holding_sessions>0).sum()),
                saved_losses_yen=float(q.loc[(q.return_no_half_base<0)&(delta>0),"delta_pnl_yen"].sum()),
                reduced_wins_yen=float(-q.loc[(q.return_no_half_base>0)&(delta<0),"delta_pnl_yen"].sum())))
            if group=="Combined":
                pairs.append(p)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/f"{PREFIX}_summary.csv",index=False)
    pd.DataFrame(yearly).to_csv(OUT/f"{PREFIX}_yearly.csv",index=False)
    t.drop(columns=["entry_index","exit_pending"]).sort_values(["entry_date","ticker","exit_rule"]).to_csv(OUT/f"{PREFIX}_trades.csv",index=False)
    pd.concat(pairs,ignore_index=True).to_csv(OUT/f"{PREFIX}_paired.csv",index=False)
    pd.DataFrame(paired_summary).to_csv(OUT/f"{PREFIX}_paired_summary.csv",index=False)
    print("Frozen DC, MA25 and MA5 baselines verified; eight exit rules tested")
    print(summary.to_string(index=False))
    print(pd.DataFrame(paired_summary).to_string(index=False))

if __name__=="__main__":
    main()
