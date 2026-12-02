Github Actionsを実行することで、日経平均、日経平均先物、金先物、ビットコイン、TOPIX連動ETFと、`tickers.csv` に登録した日本株・米国株・米国ETFのローソク足データ（日足5年分）を取得します。  
Pythonのyfinanceを使用しています。  
[yfinance](https://ranaroussi.github.io/yfinance/)

## 固定で取得するデータ

- 日経平均: `^N225`
- 日経平均先物: `NIY=F`（CME・円建て日経225先物）
- 金先物: `GC=F`
- ビットコイン: `BTC-USD`
- TOPIX代理データ: `1306.T`（NF・TOPIX ETF）

`yfinance` ではTOPIX指数そのものを直接取得できないため、TOPIX連動ETFの `1306.T` を代理データとして使用します。

## 日本株・米国株の監視銘柄

`tickers.csv` の `ticker` 列に、日本株の証券コードまたは米国株・米国ETFのティッカーを記載します。これまでの `memo` 列はそのまま使用できます。

```csv
ticker,memo
7186,横浜FG
314A,ゴールドETF
NVDA,NVIDIA
MSTU,米国ETF
MSTZ,米国ETF
```

- 日本株は `7203` や `314A` のような4文字コードから自動的に `.T` を付けて取得します。`7203.T` の指定も可能です。
- 米国株・米国ETFは `NVDA`、`AAPL`、`SPY`、`MSTU`、`MSTZ` のようにティッカーをそのまま記載します。
- 米国クラス株の `BRK.B` はYahoo Finance形式の `BRK-B` として取得・保存します。
- 日本株・米国株ともに日足のみを出力します。
- 例えば `NVDA` は `data/NVDA.csv` に保存します。

米国株の価格は米ドル建て、日本株の価格は円建てです。

## CSV出力

各銘柄について、直近5年の日足を保存します（上場から5年未満の場合は取得可能な期間）。  
列は以下です。

- `Open`
- `High`
- `Low`
- `Close`
- `Volume`
日付列 `Date` と上記OHLCVのみ保存します。テクニカル指標はバックテスト実行時に計算します。

従来のバックテストとの互換性を保つため、数値は小数点第1位に四捨五入して保存します。

`data/` の既存CSVは削除しません。今回取得した銘柄のみ、取得・検証が成功した時点で直近5年分のCSVを一時ファイル経由で置き換えます。登録外銘柄のCSVはそのまま残り、既存のテクニカル列も再取得するまでは保持されます。過去の日付を追加保存する差分更新ではありません。

## TOPIX Small500への切り替え

従来のTOPIX500一覧は `tickers_topix500.csv` に保存しています。次回の `Update market data` 実行時に、JPXの[東証上場銘柄一覧](https://www.jpx.co.jp/markets/statistics-equities/misc/01.html)から規模区分 `TOPIX Small 1` を抽出し、`tickers.csv` と `tickers_small500.csv` に保存します。銘柄一覧の生成は初回のみです。取得件数・重複・コード形式を検査し、異常時にはデータ取得を開始しません。以降は `tickers.csv` を手動変更して取得対象を調整できます。

既存のバックテストは原則 `tickers.csv` を対象とします。旧TOPIX500の結果と比較して基準一致を要求するスイープは、銘柄群を変更したままではエラーになります。追加銘柄の再現性検証には、別の比較処理を使用する必要があります。
