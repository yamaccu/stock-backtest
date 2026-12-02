"""Compare cross-trade exits on the existing daily CSV universe."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data")
OUT = Path("results")
NOTIONAL = 200_000
TARGET = 0.15

def indicators(d):
    c, h, l = d.Close, d.High, d.Low
    d["MA5"] = c.rolling(5).mean()
    d["MA25"] = c.rolling(25).mean()
    d["MA75"] = c.rolling(75).mean()
    up, down = h.diff(), -l.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    plus.iloc[0] = minus.iloc[0] = tr.iloc[0] = np.nan
    denom = tr.rolling(14).sum().replace(0, np.nan)
    p, m = plus.rolling(14).sum()/denom, minus.rolling(14).sum()/denom
    dx = 100*(p-m).abs()/(p+m).replace(0, np.nan)
    dx = dx.mask((p == 0) & (m == 0), 0)
    d["ADX"] = dx.rolling(9).mean()
    d["Turnover20"] = (c*d.Volume).rolling(20).mean()
    d["PriorHigh"] = h.shift().rolling(20).max()
    d["GC"] = (d.MA5 > d.MA25) & (d.MA5.shift() <= d.MA25.shift())
    d["DC"] = (d.MA5 < d.MA25) & (d.MA5.shift() >= d.MA25.shift())
    d["MA75up"] = d.MA75 > d.MA75.shift()
    return d

def simulate(d, ticker, side):
    long = side == "long"
    sign = 1 if long else -1
    watch = pending = pos = None
    records = []
    def finish(i, price, closed):
        raw = sign*(price/pos["entry_price"]-1)
        half = raw if pos["half_price"] is None else (raw + sign*(pos["half_price"]/pos["entry_price"]-1))/2
        records.append(dict(ticker=ticker, side=side, **pos, exit_date=d.iloc[i].Date,
            exit_price=price, status="closed" if closed else "open_marked",
            holding_sessions=i-pos["entry_index"], return_no_half=raw, return_half=half,
            pnl_no_half=NOTIONAL*raw, pnl_half=NOTIONAL*half))
    for i, r in enumerate(d.itertuples(index=False)):
        op, hi, lo, cl = r.Open, r.High, r.Low, r.Close
        # A confirmed reverse cross exits at the following open, before intraday targets.
        if pos is not None and pos["exit_pending"]:
            finish(i, op, True)
            pos = None
        if pending is not None:
            if pos is None:
                if long:
                    line = pending["line"]
                    allowed = line < op <= line*1.03
                else:
                    ma = pending["ma25"]
                    allowed = ma*0.925 <= op < ma
                if allowed:
                    pos = dict(signal_date=pending["date"], entry_date=r.Date, entry_index=i,
                        entry_price=op, half_price=None, half_date=None, exit_pending=False)
                    watch = None
            pending = None
        if pos is not None:
            target = pos["entry_price"]*(1+sign*TARGET)
            if pos["half_price"] is None:
                if (long and hi >= target) or (not long and lo <= target):
                    # Marketable limit at open gets the favorable open; otherwise target.
                    pos["half_price"] = max(op,target) if long else min(op,target)
                    pos["half_date"] = r.Date
            if (r.DC if long else r.GC):
                pos["exit_pending"] = True
            continue
        liquid = r.Turnover20 >= 100_000_000
        if not long:
            if r.DC and r.ADX >= 20 and liquid and r.MA75up and r.MA75 > 0 and r.MA25/r.MA75 >= 1.07:
                pending = dict(date=r.Date, ma25=r.MA25)
            continue
        if r.DC:
            watch = None
        if r.GC:
            watch = None
            if r.ADX >= 15 and liquid and pd.notna(r.PriorHigh):
                watch = dict(start=i, line=r.PriorHigh, gc_low=lo, below_ma=0, below_low=0)
        if watch is not None:
            age = i-watch["start"]
            watch["below_ma"] = watch["below_ma"]+1 if cl < r.MA25 else 0
            watch["below_low"] = watch["below_low"]+1 if cl < watch["gc_low"] else 0
            if age > 20 or watch["below_ma"] >= 3 or watch["below_low"] >= 3:
                watch = None
            else:
                if 1 <= age <= 20 and cl > watch["line"]:
                    pending = dict(date=r.Date, line=watch["line"])
                if age == 20:
                    watch = None
    if pos is not None:
        finish(len(d)-1, d.iloc[-1].Close, False)
    return records

def summarize(t, scenario, side, scope):
    r = t["return_"+scenario]
    pnl = t["pnl_"+scenario]
    won, lost = pnl[pnl>0].sum(), -pnl[pnl<0].sum()
    return dict(scenario=scenario, side=side, scope=scope, trades=len(t),
        closed=int((t.status=="closed").sum()), open=int((t.status=="open_marked").sum()),
        pnl_yen=round(pnl.sum(),2), mean_return_pct=round(r.mean()*100,4),
        win_rate_pct=round((r>0).mean()*100,4),
        profit_factor=round(won/lost,4) if lost else None,
        target_reached=int(t.half_price.notna().sum()),
        mean_holding_sessions=round(t.holding_sessions.mean(),2))

def main():
    OUT.mkdir(exist_ok=True)
    codes = pd.read_csv("tickers.csv", dtype=str)["ticker"].str.strip().str.upper().str.replace(r"\.T$", "", regex=True)
    if codes.duplicated().any():
        raise ValueError("Duplicate ticker")
    trades, coverage = [], []
    for ticker in codes:
        path = DATA/f"{ticker}.csv"
        d = pd.read_csv(path)
        cols = ["Date","Open","High","Low","Close","Volume"]
        d = d[cols].sort_values("Date").reset_index(drop=True)
        if d.empty or d.Date.duplicated().any() or d[cols].isna().any().any():
            raise ValueError(f"Missing or duplicate data: {ticker}")
        if (d[["Open","High","Low","Close"]] <= 0).any().any():
            raise ValueError(f"Nonpositive price: {ticker}")
        coverage.append(dict(ticker=ticker, rows=len(d), first=d.Date.iloc[0], last=d.Date.iloc[-1]))
        d = indicators(d)
        for side in ("long","short"):
            trades.extend(simulate(d,ticker,side))
    t = pd.DataFrame(trades)
    if t.empty:
        raise ValueError("No trades generated")
    t = t.drop(columns=["entry_index","exit_pending"]).sort_values(["entry_date","ticker","side"])
    t.to_csv(OUT/"trades.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/"coverage.csv",index=False)
    rows = []
    for scenario in ("half","no_half"):
        for side in ("long","short","both"):
            x = t if side == "both" else t[t.side==side]
            rows.append(summarize(x,scenario,side,"all_marked"))
            rows.append(summarize(x[x.status=="closed"],scenario,side,"closed_only"))
    s = pd.DataFrame(rows)
    s.to_csv(OUT/"summary.csv",index=False)
    print(f"Tickers: {len(coverage)}; daily rows: {sum(x['rows'] for x in coverage)}")
    print(s.to_string(index=False))

if __name__ == "__main__":
    main()
