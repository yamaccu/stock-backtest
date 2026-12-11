"""Short DC diagnostics; preserve the historical backtest.py short baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import indicators, simulate, NOTIONAL
from small500_comparison import load_codes, UNIVERSES, START, END, COLS

OUT = Path("results")
CAPS = (None, 2.5, 5, 7.5, 10, 12.5, 15)
TARGETS = (None, 5, 10, 15)
SPLIT = "2025-01-01"
KEYS = [(c, t) for c in CAPS for t in TARGETS]

def label(x):
    return "none" if x is None else str(x)

def simulate_short(d, ticker, cap, target):
    dates = d.Date.to_numpy()
    op, hi, lo, cl, ma = [d[k].to_numpy(float) for k in ("Open","High","Low","Close","MA25")]
    gc = np.flatnonzero(d.GC.to_numpy())
    eligible = d.DC & (d.ADX >= 20) & (d.Turnover20 >= 100_000_000) & d.MA75up & (d.MA75 > 0) & (d.MA25/d.MA75 >= 1.07)
    records = []
    blocked_until = -1
    for s in np.flatnonzero(eligible.to_numpy()):
        # The old simulator skips signals on a day when a position is held at the close.
        if s < blocked_until or s+1 >= len(d):
            continue
        e = s+1
        p = op[e]
        gap = 100*(1-p/ma[s])
        if not p < ma[s] or (cap is not None and p < ma[s]*(1-cap/100)):
            continue
        j = np.searchsorted(gc, e, side="left")
        g = int(gc[j]) if j < len(gc) else len(d)
        closed = g+1 < len(d)
        end = g+1 if closed else len(d)-1
        price = op[end] if closed else cl[end]
        reason = "GC" if closed else "open_marked"
        # At the GC next open, exit takes priority over any intraday price.
        last_intra = end-1 if closed else end
        if target is not None:
            limit = p*(1-target/100)
            hits = np.flatnonzero(lo[e:last_intra+1] <= limit)
            if len(hits):
                end = e+int(hits[0])
                price = min(op[end], limit)
                closed, reason = True, "target"
        # For diagnostic MFE/MAE use only the period actually held.
        # On a target exit day the intraday path after execution is unknown;
        # only the exit price is guaranteed, so omit the day's full range.
        last_intra = end if not closed else end-1
        low_path = np.r_[p, lo[e:last_intra+1], price]
        high_path = np.r_[p, hi[e:last_intra+1], price]
        day_path = np.r_[0, np.arange(e,last_intra+1)-e, end-e]
        best = int(np.argmin(low_path))
        mfe = 100*(1-low_path[best]/p)
        ret = 1-price/p
        rec = dict(ticker=ticker, dc_date=dates[s], entry_date=dates[e],
                   exit_date=dates[end], entry_price=p, exit_price=price,
                   status="closed" if closed else "open_marked", exit_reason=reason,
                   holding_sessions=end-e, return_pct=100*ret,
                   pnl_yen=NOTIONAL*ret, entry_gap_pct=gap,
                   dc_gap_pct=100*(1-cl[s]/ma[s]), dc_adx=float(d.ADX.iloc[s]),
                   dc_ma25_ma75_pct=100*(ma[s]/float(d.MA75.iloc[s])-1),
                   mfe_pct=mfe, mfe_sessions=int(day_path[best]),
                   mae_pct=100*(1-high_path.max()/p), giveback_pct=mfe-100*ret)
        for n in (5,10,20):
            # n full close-to-close intervals ending BEFORE the DC.
            rec[f"pre_dc_{n}d_pct"] = 100*(cl[s-1]/cl[s-1-n]-1) if s>=n+1 else np.nan
            rec[f"through_dc_{n}d_pct"] = 100*(cl[s]/cl[s-n]-1) if s>=n else np.nan
        records.append(rec)
        # When a target hits, a new DC on that same close can be evaluated.
        # GC exits occur at the open, so that day's close is also eligible.
        blocked_until = end if closed else len(d)
    return records

def describe(t):
    r = t.return_pct.to_numpy(float)
    win, loss = r[r>0], r[r<0]
    c = t[t.status=="closed"]
    return dict(trades=len(t), closed_trades=len(c), open_trades=len(t)-len(c),
                pnl_yen=round(t.pnl_yen.sum(),2),
                mean_return_pct=r.mean() if len(r) else np.nan,
                median_return_pct=np.median(r) if len(r) else np.nan,
                win_rate_pct=100*(r>0).mean() if len(r) else np.nan,
                profit_factor=win.sum()/-loss.sum() if len(loss) else np.nan,
                mean_win_pct=win.mean() if len(win) else np.nan,
                mean_loss_pct=loss.mean() if len(loss) else np.nan,
                worst_return_pct=r.min() if len(r) else np.nan,
                loss_10_count=int((r<=-10).sum()), loss_20_count=int((r<=-20).sum()),
                target_exits=int((t.exit_reason=="target").sum()),
                mean_holding_sessions=t.holding_sessions.mean())

def baseline_check(d,ticker,new):
    old = simulate(d,ticker,"short")
    if len(old)!=len(new):
        raise RuntimeError(f"Baseline count differs: {ticker}: {len(old)} vs {len(new)}")
    for a,b in zip(old,new):
        if (a["entry_date"]!=b["entry_date"] or a["exit_date"]!=b["exit_date"]
            or a["status"]!=b["status"] or abs(100*a["return_no_half"]-b["return_pct"])>1e-8):
            raise RuntimeError(f"Baseline trade mismatch: {ticker} {a['entry_date']}")

def diagnostic(t, group, pre_rows, mfe_rows, outcome_rows):
    # Closed GC baseline only: no target truncation or right-censored holding periods.
    t = t[t.status=="closed"].copy()
    for n in (5,10,20):
        for kind in ("pre_dc","through_dc"):
            col = f"{kind}_{n}d_pct"
            bins = [-np.inf,-20,-15,-10,-5,0,5,10,15,20,np.inf]
            bands = pd.cut(t[col], bins, right=False)
            for band in bands.cat.categories:
                a = t[bands==band]
                pre_rows.append(dict(universe=group, measure=kind, lookback=n, band=str(band),
                                     **describe(a), mean_mfe_pct=a.mfe_pct.mean()))
    for name, a in (("all",t),("win",t[t.return_pct>0]),("loss",t[t.return_pct<0]),("flat",t[t.return_pct==0])):
        outcome_rows.append(dict(universe=group,outcome=name,**describe(a),
            mean_mfe_pct=a.mfe_pct.mean(), median_mfe_pct=a.mfe_pct.median(),
            mean_mfe_sessions=a.mfe_sessions.mean(), median_mfe_sessions=a.mfe_sessions.median(),
            p75_mfe_sessions=a.mfe_sessions.quantile(.75), p90_mfe_sessions=a.mfe_sessions.quantile(.90),
            mean_giveback_pct=a.giveback_pct.mean(),
            **{f"mfe_ge_{v}_count":int((a.mfe_pct>=v-1e-9).sum()) for v in (5,10,15)},
            **{f"mean_pre_dc_{n}d_pct":a[f"pre_dc_{n}d_pct"].mean() for n in (5,10,20)}))
        for start,stop in ((0,0),(1,2),(3,5),(6,10),(11,20),(21,40),(41,np.inf)):
            b = a[a.mfe_sessions.between(start,stop)]
            mfe_rows.append(dict(universe=group,outcome=name,from_session=start,
                                 to_session=stop,count=len(b),share_pct=100*len(b)/len(a) if len(a) else np.nan,
                                 mean_mfe_pct=b.mfe_pct.mean(),mean_final_return_pct=b.return_pct.mean()))

def self_test():
    # Synthetic case: one signal, target gaps, GC exit open must exclude its low.
    d = pd.DataFrame(dict(Date=["2024-01-0"+str(i) for i in range(1,7)],
        Open=[100,96,89,94,92,95], High=[102,98,93,99,98,99],
        Low=[98,94,85,92,60,90], Close=[100,95,90,95,95,96],
        MA25=[100]*6, MA75=[90]*6, MA75up=[True]*6, ADX=[25]*6,
        Turnover20=[200_000_000]*6, DC=[True,False,False,False,False,False],
        GC=[False,False,False,True,False,False]))
    base=simulate_short(d,"TEST",7.5,None)
    assert len(base)==1 and base[0]["exit_price"]==92
    assert base[0]["mfe_sessions"]==1 and np.isclose(base[0]["mfe_pct"],100*(1-85/96))
    assert not simulate_short(d,"TEST",2.5,None)
    tp=simulate_short(d,"TEST",7.5,5)[0]
    assert tp["exit_price"]==89 and tp["exit_reason"]=="target"
    tp10=simulate_short(d,"TEST",7.5,10)[0]
    assert np.isclose(tp10["exit_price"],86.4)
    baseline_check(d,"TEST",base)
    print("Synthetic tests passed",flush=True)

def main():
    self_test()
    OUT.mkdir(exist_ok=True)
    universes = {g:load_codes(p) for g,p in UNIVERSES.items()}
    if set(universes["TOPIX500"]) & set(universes["Small500"]):
        raise ValueError("Overlapping universes")
    records, coverage = [], []
    for group,codes in universes.items():
        for i,ticker in enumerate(codes,1):
            d = pd.read_csv(Path("data")/f"{ticker}.csv",usecols=COLS,dtype={"Date":str})
            d = d.sort_values("Date").reset_index(drop=True)
            if d.empty or d.Date.duplicated().any() or d[COLS].isna().any().any() or not d.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise ValueError(f"Invalid or duplicate data: {ticker}")
            d = d.loc[d.Date.between(START,END)].reset_index(drop=True)
            if d.empty or not np.isfinite(d[COLS[1:]].to_numpy(float)).all() or (d[["Open","High","Low","Close"]]<=0).any().any() or (d.Volume<0).any():
                raise ValueError(f"Invalid OHLCV: {ticker}")
            coverage.append(dict(universe=group,ticker=ticker,rows=len(d),first=d.Date.iloc[0],last=d.Date.iloc[-1]))
            d = indicators(d)
            for cap,target in KEYS:
                rr = simulate_short(d,ticker,cap,target)
                if cap==7.5 and target is None:
                    baseline_check(d,ticker,rr)
                records.extend(dict(universe=group,gap_cap_pct=label(cap),target_pct=label(target),**x) for x in rr)
            if i%100==0 or i==len(codes):
                print(f"{group}: {i}/{len(codes)}",flush=True)
    t = pd.DataFrame(records)
    if t.empty:
        raise RuntimeError("No trades generated")
    summary, yearly, pre, mfe, outcome, checks = [],[],[],[],[],[]
    for group in [*universes,"Combined"]:
        u = t if group=="Combined" else t[t.universe==group]
        for cap,target in KEYS:
            a = u[(u.gap_cap_pct==label(cap)) & (u.target_pct==label(target))]
            c = a[a.status=="closed"]
            meta = dict(universe=group,gap_cap_pct=label(cap),target_pct=label(target))
            early = c[(c.entry_date<SPLIT)&(c.exit_date<SPLIT)]
            late = c[c.entry_date>=SPLIT]
            summary.append(dict(**meta,**describe(a),
                closed_pnl_yen=round(c.pnl_yen.sum(),2),closed_mean_return_pct=c.return_pct.mean(),
                closed_profit_factor=describe(c)["profit_factor"],closed_win_rate_pct=describe(c)["win_rate_pct"],
                early_trades=len(early),early_mean_return_pct=early.return_pct.mean(),early_pf=describe(early)["profit_factor"],
                late_trades=len(late),late_mean_return_pct=late.return_pct.mean(),late_pf=describe(late)["profit_factor"]))
            for year in range(int(START[:4]),int(END[:4])+1):
                yearly.append(dict(**meta,entry_year=year,**describe(c[c.entry_date.str.startswith(str(year))])))
        for diagnostic_cap in (None,7.5):
            base = u[(u.gap_cap_pct==label(diagnostic_cap)) & (u.target_pct=="none")]
            p,m,o = [],[],[]
            diagnostic(base,group,p,m,o)
            for rows,new in ((pre,p),(mfe,m),(outcome,o)):
                rows.extend(dict(gap_cap_pct=label(diagnostic_cap),**x) for x in new)
    base = t[(t.universe=="TOPIX500") & (t.gap_cap_pct=="7.5") & (t.target_pct=="none")]
    old = pd.read_csv(OUT/"summary.csv")
    for scope,a in (("all_marked",base),("closed_only",base[base.status=="closed"])):
        ref = old[(old.side=="short") & (old.scenario=="no_half") & (old.scope==scope)]
        if len(ref)!=1:
            raise RuntimeError("Historical short reference missing")
        ref=ref.iloc[0]
        pnl=round(a.pnl_yen.sum(),2)
        match=len(a)==int(ref.trades) and abs(pnl-float(ref.pnl_yen))<=.02
        checks.append(dict(scope=scope,matched=match,old_trades=int(ref.trades),new_trades=len(a),old_pnl_yen=ref.pnl_yen,new_pnl_yen=pnl))
        if not match:
            print("::warning::Historical baseline differs; current-data per-ticker baseline matched. Check coverage/data changes.")
    for suffix,rows in (("summary",summary),("yearly",yearly),("pre_dc_bands",pre),("mfe_sessions",mfe),
                        ("outcomes",outcome),("coverage",coverage),("baseline",checks)):
        pd.DataFrame(rows).to_csv(OUT/f"dc_short_{suffix}.csv",index=False)
    # Detailed GC-only cohorts at all gap caps; targets are aggregated separately.
    t[t.target_pct=="none"].to_csv(OUT/"dc_short_trades.csv",index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    print(pd.DataFrame(summary)[["universe","gap_cap_pct","target_pct","trades","pnl_yen","mean_return_pct","profit_factor","worst_return_pct"]].to_string(index=False))

if __name__=="__main__":
    main()
