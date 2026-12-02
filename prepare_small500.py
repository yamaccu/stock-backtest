"""Prepare a snapshot of JPX TOPIX Small500 (scale category TOPIX Small 1)."""
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
import pandas as pd

URL = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx"
SNAPSHOT = Path("tickers_small500.csv")
TARGET = Path("tickers.csv")
OLD = Path("tickers_topix500.csv")

def main():
    if SNAPSHOT.exists():
        print("Small500 snapshot already exists; keeping tickers.csv unchanged.")
        return
    if not OLD.exists() or TARGET.read_bytes() != OLD.read_bytes():
        raise RuntimeError("tickers.csv no longer matches the archived TOPIX500 list; refusing automatic replacement")
    req = Request(URL, headers={"User-Agent":"Mozilla/5.0"})
    with urlopen(req, timeout=60) as response:
        raw = response.read()
    d = pd.read_excel(BytesIO(raw), engine="openpyxl", dtype=str)
    d.columns = d.columns.astype(str).str.strip()
    if not {"コード","規模区分"}.issubset(d.columns):
        raise ValueError(f"Unexpected JPX columns: {list(d.columns)}")
    scale = d["規模区分"].fillna("").str.strip().str.replace(r"\s+", " ", regex=True)
    subset = d.loc[scale.eq("TOPIX Small 1")].copy()
    codes = subset["コード"].fillna("").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    if not codes.str.fullmatch(r"(?:[0-9]{4}|[0-9]{3}[A-Z])").all():
        raise ValueError("Invalid code in JPX Small 1 rows")
    if codes.duplicated().any() or not 450 <= len(codes) <= 550:
        raise ValueError(f"Unexpected Small500 membership count or duplicates: {len(codes)}")
    old_codes = set(pd.read_csv(OLD,dtype=str)["ticker"].str.strip().str.upper())
    overlap = sorted(set(codes) & old_codes)
    result = pd.DataFrame({"ticker":sorted(codes), "memo":"TOPIX Small500"})
    print(f"JPX source: {URL}")
    if "日付" in subset.columns:
        print("JPX dates:", sorted(subset["日付"].dropna().unique()))
    print(f"Small500: {len(result)}; overlap with archived TOPIX500: {overlap}")
    # Write both files before publishing them together in the workflow.
    for path in (TARGET,SNAPSHOT):
        tmp = path.with_suffix(".csv.tmp")
        result.to_csv(tmp,index=False,encoding="utf-8")
        tmp.replace(path)

if __name__=="__main__":
    main()
