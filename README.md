# Equity Screening Lab

Streamlit stock-screening application using Yahoo Finance data retrieved with `yfinance`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data source and coverage

- Yahoo Finance screener is used to discover US or Canadian ticker symbols in pages of up to 250 results.
- The app then retrieves quote metadata and annual income statement, balance sheet, and cash-flow statement data for each ticker using `yfinance`.
- Default universe size is 500; choose 50–1,000 in the sidebar. You can instead enter your own comma- or line-separated Yahoo ticker symbols (for example, `AAPL, MSFT, SHOP.TO`).
- Data is cached for up to six hours. Use **Refresh Yahoo data** to clear cached screener and company results.
- The app retains aligned annual statement observations (up to four fiscal years) for the line items needed by the original screen and the supplied Piotroski/Beneish model.
- Missing values are not replaced with zero. Companies with missing STA remain visible in the dataset and are shown separately in the Long Strategy because they cannot be ranked in the STA elimination step.
- Yahoo statement availability varies by company, market, and reporting format. A 500-symbol screener result does not guarantee 500 complete financial statements.

## Screening strategies

- **Long Strategy:** screens out the highest-STA portion of companies with calculable STA, then ranks lower P/E, higher Enterprise Yield (EBIT / enterprise value), lower P/B, higher GPA, and higher CFOA.
- **Short Strategy:** retains the original staged accounting-quality / risk screen and BUY/SELL recommendation workflow.

## Important limitations

`yfinance` is an unofficial open-source library and is not affiliated with or endorsed by Yahoo. It is intended for research and educational use; review Yahoo Finance's terms for your intended use. Yahoo may rate-limit requests, change data fields, or omit financial statement values. The app reports data coverage rather than inventing missing figures.

- **Piotroski F-score:** the app implements the nine tests from the supplied `screener.py`; it reports a score only when all nine tests can be calculated.
- **Beneish M-score:** the app implements the eight-variable model from the supplied code; it reports a score only when all eight inputs are available.
- **Quarterly backtest:** uses annual scores only after a configurable reporting lag (90 days by default), calculates enterprise yield using historical price × shares plus debt less cash, and selects companies meeting F-score/M-score thresholds. It exports period results and historical holdings.
- The backtest uses the current Yahoo-discovered universe, not a survivorship-bias-free historical universe. Yahoo generally exposes only a few annual statement periods, so the backtest is short and should be treated as a pipeline test, not evidence that the strategy works.
- Historical adjusted prices are used for holding-period returns; transaction costs are a simple configurable deduction per rebalance. Taxes, market impact, and full portfolio rebalancing mechanics are not modelled.
