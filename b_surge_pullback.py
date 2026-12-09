"""Characterize surge/pullback cohorts of the frozen B backtest (not a new entry filter)."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, NOTIONAL
from di_sweep import di_spread
from small500_comparison import START, END, COLS
from b_entry_extension import summarize

OUT = Path("results")
PREFIX = "b_surge_pullback"
# Each bin includes its lower bound, except the positive-drop bins which
# are implemented separately so that zero belongs to "no decline".
BANDS = {
    "gc_day_return_pct": ([-np.inf, 3, 5, 10, np.inf], ["<3", "3-<5", "5-<10", ">=10"]),
    "gc_5session_return_pct": ([-np.inf, 5, 10, 20, np.inf], ["<5", "5-<10", "10-<20", ">=20"]),
    "pre_gc_5session_return_pct": ([-np.inf, 5, 10, 20, np.inf], ["<5", "5-<10", "10-<20", ">=20"]),
    "entry_ma25_gap_pct": ([-np.inf, 5, 10, 20, np.inf], ["<5", "5-<10", "10-<20", ">=20"]),
}
DROP_LABELS = ["no decline", "0-<5", "5-<10", ">=10"]
DROP_FIELDS = ["signal_to_entry_drop_pct", "first_signal_to_entry_drop_pct", "peak_close_to_entry_drop_pct"]

def drop_band(v):
    if not np.isfinite(v):
        return "missing"
    if v <= 0:
        return "no decline"
    if v < 5:
        return "0-<5"
    if v < 10:
        return "5-<10"
    return ">=10"

def pct(a, b):
    return 100 * (a / b - 1)

def enrich(t):
    rows = []
    for ticker, sub in t.groupby("ticker", sort=False):
        d = pd.read_csv(Path("data") / f"{ticker}.csv", usecols=COLS, dtype={"Date": str})
        d = d.loc[d.Date.between(START, END)].sort_values("Date").reset_index(drop=True)
        if (d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any()
                or not np.isfinite(d[COLS[1:]].to_numpy(float)).all()
                or (d[["Open", "High", "Low", "Close"]] <= 0).any().any() or (d.Volume < 0).any()):
            raise ValueError(f"Invalid OHLCV: {ticker}")
        d = indicators(d)
        d["DIspread"] = di_spread(d)
        ix = {date: i for i, date in enumerate(d.Date)}
        for x in sub.to_dict("records"):
            g, s, i, e = (ix[x[k]] for k in ("gc_date", "signal_date", "entry_date", "exit_date"))
            gc, sig, ent, end = (d.iloc[k] for k in (g, s, i, e))
            line = gc.PriorHigh
            if not (g >= 6 and 1 <= s-g <= 20 and i == s+1 and e >= i
                    and bool(gc.GC) and gc.Turnover20 >= 1e8 and gc.DIspread >= 22.5
                    and sig.Close > line and sig.DIspread >= 17.5
                    and line < ent.Open <= line*1.03):
                raise ValueError(f"B signal mismatch: {ticker} {x['entry_date']}")
            exit_price = end.Open if x["status"] == "closed" else end.Close
            if (not np.isclose(ent.Open, x["entry_price"], rtol=0, atol=1e-7)
                    or not np.isclose(exit_price/ent.Open-1, x["return_no_half"], rtol=0, atol=1e-9)
                    or (x["status"] == "closed" and not bool(d.iloc[e-1].DC))):
                raise ValueError(f"B exit/price mismatch: {ticker} {x['entry_date']}")
            # The first eligible breakout is distinct from the signal immediately
            # before the actual purchase; the latter is always one session earlier.
            watch = d.iloc[g+1:s+1]
            valid = watch[(watch.Close > line) & (watch.DIspread >= 17.5)]
            first = valid.iloc[0]
            first_idx = int(first.name)
            peak_close = d.iloc[g:s+1].Close.max()
            peak_high = d.iloc[g:s+1].High.max()
            # All features use only the entry open and earlier completed sessions.
            rows.append(dict(**x, exit_price=exit_price, return_pct=x["return_no_half"]*100,
                gc_day_return_pct=pct(gc.Close, d.iloc[g-1].Close),
                gc_5session_return_pct=pct(gc.Close, d.iloc[g-5].Close),
                pre_gc_5session_return_pct=pct(d.iloc[g-1].Close, d.iloc[g-6].Close),
                entry_ma25_gap_pct=pct(ent.Open, sig.MA25),
                signal_to_entry_drop_pct=-pct(ent.Open, sig.Close),
                first_signal_to_entry_drop_pct=-pct(ent.Open, first.Close),
                peak_close_to_entry_drop_pct=-pct(ent.Open, peak_close),
                peak_high_to_entry_drop_pct=-pct(ent.Open, peak_high),
                gc_to_entry_sessions=i-g, first_signal_to_entry_sessions=i-first_idx,
                earlier_eligible_signals=len(valid)-1,
                first_signal_date=first.Date, first_signal_close=first.Close,
                actual_signal_close=sig.Close, prior_peak_close=peak_close,
                prior_peak_high=peak_high, gc_di_diff=gc.DIspread,
                signal_di_diff=sig.DIspread, signal_adx=sig.ADX,
                breakout_line=line, entry_breakout_gap_pct=pct(ent.Open,line),
                previous_ma25=sig.MA25))
    return pd.DataFrame(rows)

def stats(b, baseline):
    m = summarize(b)
    total = baseline.loc[baseline.status=="closed", "return_no_half"]
    r = b.loc[b.status=="closed", "return_no_half"]
    gross = total[total>0].sum()
    losses = -total[total<0].sum()
    m.update(
        closed_trade_share_pct=100*len(r)/len(total) if len(total) else np.nan,
        net_pnl_share_pct=100*r.sum()/total.sum() if abs(total.sum())>1e-12 else np.nan,
        gross_profit_share_pct=100*r[r>0].sum()/gross if gross>0 else np.nan,
        gross_loss_share_pct=100*(-r[r<0].sum())/losses if losses>0 else np.nan,
        win30_share_pct=100*(r>=.30-1e-9).sum()/(total>=.30-1e-9).sum() if (total>=.30-1e-9).any() else np.nan,
        win50_share_pct=100*(r>=.50-1e-9).sum()/(total>=.50-1e-9).sum() if (total>=.50-1e-9).any() else np.nan)
    return m

def main():
    t = pd.read_csv(OUT/"small500_comparison_trades.csv", dtype={"ticker":str,"gc_date":str,"signal_date":str,"entry_date":str,"exit_date":str})
    t = t.loc[t.rule=="B"].copy()
    if (len(t)!=1008 or (t.status=="closed").sum()!=993
            or t.duplicated(["ticker","entry_date"]).any()
            or set(t.universe)!={"TOPIX500","Small500"}
            or not t.status.isin(["closed","open_marked"]).all()
            or abs(t.return_no_half.sum()*NOTIONAL-6153477.73)>.02):
        raise ValueError("Frozen B baseline mismatch")
    z = enrich(t)
    if len(z)!=len(t) or not np.isfinite(z[list(BANDS)+DROP_FIELDS].to_numpy(float)).all():
        raise ValueError("Missing trade features")
    labels = {}
    for field,(bins,names) in BANDS.items():
        z[field+"_band"] = pd.cut(z[field], bins, labels=names, right=False)
        labels[field] = names
    for field in DROP_FIELDS:
        z[field+"_band"] = z[field].map(drop_band)
        labels[field] = DROP_LABELS
    z["entry_timing"] = np.where(z.first_signal_to_entry_sessions==1,"first opportunity","later opportunity")
    labels["entry_timing"] = ["first opportunity","later opportunity"]
    z["entry_timing_band"] = z.entry_timing
    bins, yearly, cross, thresholds = [], [], [], []
    for universe in ["TOPIX500","Small500","Combined"]:
        a = z if universe=="Combined" else z[z.universe==universe]
        for field,names in labels.items():
            for name in ["all"]+names:
                b = a if name=="all" else a[a[field+"_band"]==name]
                bins.append(dict(universe=universe,feature=field,band=name,**stats(b,a)))
            for year in sorted(a.entry_date.str[:4].unique()):
                y = a[a.entry_date.str.startswith(year)]
                for name in ["all"]+names:
                    b = y if name=="all" else y[y[field+"_band"]==name]
                    yearly.append(dict(universe=universe,entry_year=year,feature=field,band=name,**stats(b,y)))
            if sum((a[field+"_band"]==name).sum() for name in names)!=len(a):
                raise ValueError(f"Incomplete bins: {universe} {field}")
        for surge in ["gc_day_return_pct","gc_5session_return_pct","pre_gc_5session_return_pct"]:
            for drop in DROP_FIELDS:
                for sb in labels[surge]:
                    for db in labels[drop]:
                        b=a[(a[surge+"_band"]==sb)&(a[drop+"_band"]==db)]
                        cross.append(dict(universe=universe,surge_feature=surge,surge_band=sb,
                                          pullback_feature=drop,pullback_band=db,**stats(b,a)))
        # Exclusion cohorts are descriptive, not re-simulated portfolios.
        for field, cuts in {"gc_day_return_pct":[3,5,10],
                            "gc_5session_return_pct":[5,10,20],
                            "pre_gc_5session_return_pct":[5,10,20],
                            "entry_ma25_gap_pct":[5,10,20]}.items():
            for cut in cuts:
                for relation,b in [("below",a[a[field]<cut]),("at_or_above",a[a[field]>=cut])]:
                    thresholds.append(dict(universe=universe,feature=field,threshold_pct=cut,
                                           relation=relation,**stats(b,a)))
    outputs = {"trades":z.sort_values(["entry_date","ticker"]), "bands":pd.DataFrame(bins),
               "yearly":pd.DataFrame(yearly),"surge_x_pullback":pd.DataFrame(cross),
               "thresholds":pd.DataFrame(thresholds)}
    for name, frame in outputs.items():
        frame.to_csv(OUT/f"{PREFIX}_{name}.csv", index=False)
    print("Frozen B baseline verified: 1008 trades / 993 closed / 6153477.73 yen marked P&L")
    print(outputs["bands"].query("universe=='Combined'")[["feature","band","closed","mean_return_pct",
          "pf","win_rate_pct","worst_return_pct","loss10_count","win30_count","net_pnl_share_pct"]].to_string(index=False))

if __name__=="__main__":
    main()
