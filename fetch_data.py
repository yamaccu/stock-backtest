from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

import pandas as pd
import yfinance as yf


OUTPUT_DIR = Path("data")
TICKERS_FILE = Path("tickers.csv")
JST = "Asia/Tokyo"

FIXED_ASSETS = {
    "nikkei225": {
        "ticker": "^N225",
        "source_timezone": "Asia/Tokyo",
    },
    "nikkei225_futures": {
        "ticker": "NIY=F",
        "source_timezone": "America/Chicago",
    },
    "gold_futures": {
        "ticker": "GC=F",
        "source_timezone": "America/Chicago",
    },
    "bitcoin": {
        "ticker": "BTC-USD",
        "source_timezone": "UTC",
    },
    "topix_etf": {
        "ticker": "1306.T",
        "source_timezone": JST,
    },
}

PRICE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]


def load_stocks() -> dict[str, dict[str, str]]:
    """tickers.csvから日本株・米国株の監視銘柄を読み込む。"""

    if not TICKERS_FILE.exists():
        raise FileNotFoundError(
            f"{TICKERS_FILE}が見つかりません"
        )

    config = pd.read_csv(
        TICKERS_FILE,
        dtype=str,
    )

    if "ticker" not in config.columns:
        raise ValueError(
            "tickers.csvにはticker列が必要です"
        )

    assets: dict[str, dict[str, str]] = {}

    for raw_ticker in config["ticker"].dropna():
        code = raw_ticker.strip().upper()

        if not code:
            continue

        # 日本株: 7203 / 314A / 7203.T
        # 米国株: AAPL / NVDA / MSTU / BRK.B (Yahoo形式は BRK-B)
        explicit_japan = code.endswith(".T")
        if explicit_japan:
            code = code[:-2]

        if re.fullmatch(r"(?:[0-9]{4}|[0-9]{3}[A-Z])", code):
            file_name = code
            ticker = f"{code}.T"
            source_timezone = JST
        elif not explicit_japan and re.fullmatch(
            r"[A-Z][A-Z0-9]*(?:[.-][A-Z0-9]+)*", code
        ):
            # 米国株のクラス株表記はYahoo Finance形式へ正規化
            file_name = code.replace(".", "-")
            ticker = file_name
            source_timezone = "America/New_York"
        else:
            raise ValueError(
                f"対応していない銘柄コードです: {raw_ticker}"
            )

        if file_name in assets:
            continue

        assets[file_name] = {
            "ticker": ticker,
            "source_timezone": source_timezone,
        }

    return assets


def download_data(
    ticker: str,
    interval: str,
    period: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Yahoo Financeから価格データを取得する。"""

    data = yf.download(
        tickers=ticker,
        period=period,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
        timeout=30,
        prepost=False,
        multi_level_index=False,
    )

    if data is None or data.empty:
        raise RuntimeError(
            f"{ticker}の{interval}データを取得できませんでした"
        )

    # yfinanceのバージョン差に対応
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data


def select_price_columns(data: pd.DataFrame) -> pd.DataFrame:
    """OHLCVの全列が揃ったデータだけを保存する。"""

    missing = set(PRICE_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"必要な価格列がありません: {sorted(missing)}")
    result = data[PRICE_COLUMNS].copy()
    if result.empty:
        raise ValueError("空データのため保存しません")
    missing_counts = result.isna().sum()
    if missing_counts.any() or result.index.has_duplicates:
        details = missing_counts[missing_counts > 0].to_dict()
        duplicate_count = int(result.index.duplicated().sum())
        raise ValueError(
            f"欠損値={details}, 重複日付数={duplicate_count} のため保存しません"
        )
    return result


def round_half_up_1(value: float) -> float:
    """小数点第2位以下を四捨五入し、小数点第1位までのfloatにする。"""

    if pd.isna(value):
        return value

    return float(
        Decimal(str(value)).quantize(
            Decimal("0.1"),
            rounding=ROUND_HALF_UP,
        )
    )


def save_daily_data(
    file_name: str,
    ticker: str,
) -> None:
    """直近5年の日足をCSVへ保存する。"""

    print(f"{ticker}の日足を取得します")

    data = download_data(
        ticker=ticker,
        period="5y",
        interval="1d",
    )

    data = select_price_columns(data)
    # 既存バックテストとの価格精度の互換性を保つ。
    for column in PRICE_COLUMNS:
        data[column] = data[column].map(round_half_up_1)
    data.index.name = "Date"

    output = data.reset_index()

    output["Date"] = pd.to_datetime(
        output["Date"]
    ).dt.strftime("%Y-%m-%d")

    output_path = OUTPUT_DIR / f"{file_name}.csv"

    # 書き込みに失敗しても元のCSVを壊さないよう、一時ファイルを経由。
    temporary_path = output_path.with_suffix(".csv.tmp")
    output.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8",
        float_format="%.1f",
    )
    temporary_path.replace(output_path)

    print(
        f"{ticker} 日足: {len(output)}行を保存しました "
        f"({output_path})"
    )



def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 既存CSVは削除せず、取得に成功した対象銘柄だけを更新する。
    stocks = load_stocks()

    assets = {
        **FIXED_ASSETS,
        **stocks,
    }

    print(
        f"固定{len(FIXED_ASSETS)}資産 + 登録銘柄{len(stocks)}件を取得します"
    )

    errors: list[str] = []

    for file_name, config in assets.items():
        ticker = config["ticker"]

        try:
            save_daily_data(
                file_name=file_name,
                ticker=ticker,
            )


        except Exception as exc:
            message = f"{ticker}: {exc}"
            # 固定資産は既存CSVがあれば保持し、登録銘柄の取得を優先する。
            if file_name in FIXED_ASSETS and (OUTPUT_DIR / f"{file_name}.csv").exists():
                print(f"::warning::{message}（既存CSVを保持・更新なし）")
            else:
                errors.append(message)
                print(f"エラー: {message}")

    if errors:
        raise RuntimeError(
            "一部のデータ取得に失敗しました:\n"
            + "\n".join(errors)
        )

    print("登録銘柄の市場データを正常に保存しました（固定資産の警告はログを確認）")


if __name__ == "__main__":
    main()
