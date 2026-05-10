# Quant Portfolio Analytics Dashboard

A hedge-fund-grade portfolio analytics dashboard for the NIFTY 200 universe.
Built with Streamlit, yfinance, scipy, and Plotly.

## Architecture

```
portfolio_dashboard/
├── app.py                       # Main Streamlit app — UI, tabs, orchestration
├── requirements.txt
├── data/
│   ├── __init__.py
│   └── nifty200_tickers.py      # NIFTY 200 universe + sector classifications + benchmark tickers
└── utils/
    ├── __init__.py
    ├── data_loader.py           # yfinance fetch + Streamlit caching (1hr TTL)
    ├── metrics.py               # Sharpe, Sortino, Calmar, VaR, CVaR, β, α, IR, Treynor, Omega...
    ├── optimizer.py             # Monte Carlo + scipy SLSQP (max Sharpe, min vol, efficient frontier)
    └── benchmarks.py            # Multi-benchmark fetcher
```

### Data flow

```
[Sidebar inputs] 
      ↓
[data_loader.fetch_*]  ← yfinance ← Yahoo Finance API
      ↓
[returns_df]
      ↓
   ┌──┴──────────────────┬────────────────┬──────────────────┐
   ↓                     ↓                ↓                  ↓
[metrics.all_metrics] [benchmarks]  [sector aggregation]  [optimizer]
   ↓                     ↓                ↓                  ↓
   └────────────── 6 Streamlit tabs ───────────────────────────┘
```

## Features

**Inputs**
- NIFTY 200 multi-select dropdown
- Date mode: same date for all OR per-stock custom start dates
- Amount mode: same amount for all OR per-stock custom amount
- Multiple benchmarks: NIFTY 50, NIFTY 200, NIFTY 500, NIFTY MIDCAP 100, NIFTY BANK, BSE SENSEX
- Risk-free rate, Monte Carlo simulation count, max-weight cap

**Tab 1 — Overview**
Capital deployed, cumulative return, CAGR, vol, Sharpe, Sortino, Calmar, max DD, VaR, CVaR.
Equity curve, drawdown chart, holdings table.

**Tab 2 — Risk & Return Metrics**
Full breakdown across return, risk, risk-adjusted, distribution, and market-relative metrics.
Daily-return histogram with VaR overlay. 60-day rolling annualised volatility.

**Tab 3 — Sector Concentration**
Sector pie + bar charts. HHI (stock + sector), effective N stocks/sectors, top-3 concentration.

**Tab 4 — Benchmark Comparison**
Cumulative return overlay (rebased to 100), side-by-side metrics matrix,
β / α / Information Ratio / Treynor against each benchmark.

**Tab 5 — Correlation & Diversification**
Full correlation heatmap, average pairwise correlation, rolling correlation
between top-2 holdings.

**Tab 6 — Monte Carlo Optimisation**
- Configurable number of simulations (1k–50k)
- Random portfolio cloud coloured by Sharpe
- Closed-form Max Sharpe + Min Volatility (scipy SLSQP)
- Efficient Frontier line
- Weight reallocation chart (current vs optimised)
- **Before-vs-After comparison table**: 9 key metrics × 3 portfolios
- Overlaid equity curves
- Sharpe uplift and vol reduction summary metrics

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- All metrics annualised on 252 trading days.
- Default risk-free rate 6.5% — ~Indian 10y G-Sec area; configurable.
- yfinance requests cached for 1hr to avoid rate limits.
- Optimisation respects per-asset weight cap (default 40%) to prevent
  pathological concentration in the closed-form solutions.
- For "custom date per stock" mode, NaN returns before purchase date are
  treated as 0 (capital sits in cash until deployed).