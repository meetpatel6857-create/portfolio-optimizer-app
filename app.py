"""
Quant Portfolio Analytics Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

from data.nifty200_tickers import (
    get_tickers,
    get_sector_map,
    BENCHMARKS,
)
from utils.data_loader import (
    fetch_multiple_tickers,
    fetch_with_individual_dates,
    compute_returns,
)
from utils.metrics import (
    all_metrics,
    drawdown_series,
    portfolio_returns,
    beta_alpha,
    information_ratio,
    treynor_ratio,
    TRADING_DAYS,
)
from utils.optimizer import (
    monte_carlo_simulation,
    optimize_max_sharpe,
    optimize_min_volatility,
    efficient_frontier,
)
from utils.benchmarks import fetch_benchmarks


# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="Portfolio Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Uniform sans-serif font everywhere — no monospace numbers
st.markdown(
    """
    <style>
    /* Apply Inter (sans-serif) to everything */
    html, body, [class*="css"], .main, [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"], [data-testid="stDataFrame"] * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI',
                     Roboto, 'Helvetica Neue', Arial, sans-serif !important;
    }

    .main { padding-top: 1rem; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }

    [data-testid="stMetricValue"] {
        font-size: 1.4rem;
        font-weight: 600;
    }
    [data-testid="stMetricLabel"] { font-size: 0.85rem; }
    h1, h2, h3 { color: #1f4e79; }

    /* Color-coded KPI cards */
    .kpi-box {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        padding: 14px 16px 12px 16px;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #555;
        margin-bottom: 4px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    .kpi-positive { color: #1B7F4A; }
    .kpi-negative { color: #B23A48; }
    .kpi-neutral  { color: #1A1A1A; }
    .kpi-tooltip {
        color: #999;
        cursor: help;
        font-size: 0.75rem;
        border: 1px solid #ccc;
        border-radius: 50%;
        width: 16px; height: 16px;
        display: inline-flex;
        align-items: center; justify-content: center;
        margin-left: 4px;
        font-weight: 500;
    }

    /* Constraint sub-panel */
    .constraint-panel {
        background: #f7f9fc;
        border: 1px solid #d8dde5;
        border-radius: 4px;
        padding: 12px 14px;
        margin: 8px 0;
    }
    </style>

    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# METRIC DEFINITIONS — for tooltips
# =====================================================================
DEFINITIONS = {
    "Capital Deployed": "Total invested capital across all portfolio holdings.",
    "Cumulative Return": "Total compounded return over the investment period. Positive = gain, negative = loss.",
    "CAGR": "Compound Annual Growth Rate. The constant annual rate that produces the same total return over the period.",
    "Annualized Return": "Mean daily return scaled to an annual basis (multiplied by 252 trading days).",
    "Annualized Volatility": "Standard deviation of daily returns annualised (multiplied by sqrt(252)). Measures fluctuation.",
    "Downside Deviation": "Volatility of returns below the risk-free rate only. Used in Sortino.",
    "Sharpe Ratio": "Excess return per unit of total risk: (Return - Risk-free) / Volatility. >1 good, >2 very good, >3 exceptional.",
    "Sortino Ratio": "Like Sharpe but uses only downside volatility. Penalises losses, not upside swings. Higher is better.",
    "Calmar Ratio": "CAGR divided by Maximum Drawdown. Return relative to worst-case loss. >1 is strong.",
    "Omega Ratio": "Probability-weighted ratio of gains to losses relative to a threshold. >1 means gains outweigh losses.",
    "Information Ratio": "(Portfolio - Benchmark) return divided by tracking error. Measures consistency of alpha. >0.5 is good.",
    "Treynor Ratio": "Excess return per unit of systematic (market) risk: (Return - Rf) / Beta.",
    "Max Drawdown": "Largest peak-to-trough decline in portfolio value. Always negative; closer to 0 is better.",
    "VaR (95%)": "Value at Risk. Worst expected daily loss with 95% confidence. A 2% VaR means 5% of days will be worse than -2%.",
    "VaR (99%)": "Worst expected daily loss with 99% confidence. A more conservative tail-risk measure.",
    "CVaR (95%)": "Conditional VaR / Expected Shortfall. Average loss in the worst 5% of days.",
    "Skewness": "Asymmetry of return distribution. Positive = more big gains than losses; negative = fat left tail (bad).",
    "Excess Kurtosis": "Tail-fatness vs normal distribution. >0 means more extreme events than normal would predict.",
    "Tail Ratio": "Right-tail (95th pctl) / |Left-tail (5th pctl)|. >1 means upside larger than downside.",
    "Beta": "Sensitivity to market moves. Beta = 1 moves with market; >1 amplifies; <1 dampens.",
    "Alpha (Jensen)": "Annualised return in excess of CAPM prediction given the portfolio's beta. Positive = manager skill.",
    "Effective # Stocks": "1 / HHI. Number of equally-weighted stocks producing the same concentration.",
    "HHI (Stocks)": "Herfindahl-Hirschman Index — sum of squared weights. <0.15 unconcentrated, >0.25 concentrated.",
    "HHI (Sectors)": "HHI applied at sector level. Measures sector concentration.",
    "Top 3 Concentration": "Combined weight of three largest holdings. >50% indicates high single-name risk.",
    "Avg Pairwise Correlation": "Average correlation across all pairs of holdings. Lower = better diversified.",
}


def color_class(value, metric_name):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "kpi-neutral"
    if metric_name in {"Max Drawdown"}:
        return "kpi-negative" if value < 0 else "kpi-neutral"
    if metric_name in {"Annualized Volatility", "Downside Deviation",
                       "VaR (95%)", "VaR (99%)", "CVaR (95%)",
                       "HHI (Stocks)", "HHI (Sectors)", "Top 3 Concentration",
                       "Avg Pairwise Correlation"}:
        return "kpi-neutral"
    if metric_name in {"Cumulative Return", "CAGR", "Annualized Return",
                       "Alpha (Jensen)"}:
        if value > 0: return "kpi-positive"
        if value < 0: return "kpi-negative"
        return "kpi-neutral"
    if metric_name in {"Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
                       "Information Ratio", "Treynor Ratio", "Omega Ratio",
                       "Tail Ratio"}:
        if value > 0: return "kpi-positive"
        if value < 0: return "kpi-negative"
        return "kpi-neutral"
    if metric_name == "Skewness":
        if value > 0: return "kpi-positive"
        if value < 0: return "kpi-negative"
    return "kpi-neutral"


def kpi_card(label, value, metric_name, fmt="value"):
    is_num = isinstance(value, (int, float)) and not isinstance(value, bool)
    css_class = color_class(value if is_num else None, metric_name)

    if value is None or (is_num and np.isnan(value)):
        display = "—"
    elif fmt == "pct":
        display = f"{value*100:.2f}%"
    elif fmt == "ratio":
        display = f"{value:.3f}"
    elif fmt == "ratio4":
        display = f"{value:.4f}"
    elif fmt == "currency":
        display = f"₹{value:,.0f}"
    elif fmt == "int":
        display = f"{value:.1f}"
    else:
        display = str(value)

    tooltip = DEFINITIONS.get(metric_name, "")
    tooltip_attr = f'title="{tooltip}"' if tooltip else ""

    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-label">
                <span>{label}</span>
                <span class="kpi-tooltip" {tooltip_attr}>?</span>
            </div>
            <div class="kpi-value {css_class}">{display}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================================
# SIDEBAR — INPUTS
# =====================================================================
st.sidebar.title("Portfolio Configuration")

st.sidebar.subheader("1. Stock Selection")
all_tickers = get_tickers()
selected_tickers = st.sidebar.multiselect(
    "Select stocks from NIFTY 200",
    options=all_tickers,
    default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"],
    help="Pick 2 or more stocks to build a portfolio.",
)

st.sidebar.subheader("2. Investment Dates")
date_mode = st.sidebar.radio(
    "Date selection mode",
    ["Same date for all stocks", "Custom date per stock"],
    help="Same-date is for a one-shot portfolio. Custom-date is for staggered entries.",
)

today = datetime.today().date()
default_start = today - timedelta(days=365 * 3)

per_stock_dates = {}
common_start = None
common_end = today

if date_mode == "Same date for all stocks":
    col1, col2 = st.sidebar.columns(2)
    common_start = col1.date_input(
        "Start date", value=default_start,
        max_value=today - timedelta(days=30),
    )
    common_end = col2.date_input(
        "End date", value=today,
        min_value=common_start + timedelta(days=30), max_value=today,
    )
else:
    common_end = st.sidebar.date_input(
        "End date (common)", value=today, max_value=today,
    )
    if selected_tickers:
        st.sidebar.markdown("**Per-stock start dates**")
        for t in selected_tickers:
            per_stock_dates[t] = st.sidebar.date_input(
                f"{t}", value=default_start, key=f"date_{t}",
                max_value=common_end - timedelta(days=30),
            )

st.sidebar.subheader("3. Investment Amount")
amount_mode = st.sidebar.radio(
    "Amount mode",
    ["Same amount for all stocks", "Custom amount per stock"],
)

per_stock_amount = {}
common_amount = 100000.0
if amount_mode == "Same amount for all stocks":
    common_amount = st.sidebar.number_input(
        "Amount per stock (INR)", min_value=1000.0, value=100000.0, step=10000.0,
    )
    for t in selected_tickers:
        per_stock_amount[t] = common_amount
else:
    if selected_tickers:
        st.sidebar.markdown("**Per-stock amounts (INR)**")
        for t in selected_tickers:
            per_stock_amount[t] = st.sidebar.number_input(
                f"{t}", min_value=1000.0, value=100000.0, step=10000.0,
                key=f"amt_{t}",
            )

st.sidebar.subheader("4. Benchmarks")
selected_benchmarks = st.sidebar.multiselect(
    "Compare portfolio against",
    options=list(BENCHMARKS.keys()),
    default=["NIFTY 50", "NIFTY 100", "NIFTY 200", "BSE SENSEX"],
)

st.sidebar.subheader("5. Optimisation Constraints")

# Per-stock constraint mode
stock_constraint_mode = st.sidebar.radio(
    "Per-stock weight limits",
    ["Same for all stocks", "Custom per stock"],
    help="Set min/max weight bounds. Lower max + higher min = more diversified portfolio.",
)

per_stock_min = {}
per_stock_max = {}

if stock_constraint_mode == "Same for all stocks":
    col1, col2 = st.sidebar.columns(2)
    common_min = col1.number_input(
        "Min weight per stock (%)", min_value=0.0, max_value=50.0,
        value=2.0, step=1.0,
        help="Setting a non-zero min forces the optimiser to hold every selected stock.",
    ) / 100.0
    common_max = col2.number_input(
        "Max weight per stock (%)", min_value=1.0, max_value=100.0,
        value=15.0, step=1.0,
        help="Lower this to force a more diversified portfolio.",
    ) / 100.0
    for t in selected_tickers:
        per_stock_min[t] = common_min
        per_stock_max[t] = common_max
else:
    if selected_tickers:
        st.sidebar.markdown("**Per-stock weight bounds (%)**")
        for t in selected_tickers:
            col1, col2 = st.sidebar.columns(2)
            per_stock_min[t] = col1.number_input(
                f"{t} min", min_value=0.0, max_value=50.0,
                value=2.0, step=1.0, key=f"min_{t}",
            ) / 100.0
            per_stock_max[t] = col2.number_input(
                f"{t} max", min_value=1.0, max_value=100.0,
                value=20.0, step=1.0, key=f"max_{t}",
            ) / 100.0

# Sector constraint mode
sector_map_global = get_sector_map(selected_tickers) if selected_tickers else {}
unique_sectors = sorted(set(sector_map_global.values())) if sector_map_global else []

sector_constraint_mode = st.sidebar.radio(
    "Per-sector allocation limits",
    ["No sector limits", "Same for all sectors", "Custom per sector"],
    help="Cap how much capital can flow into any one sector.",
)

sector_caps = {}
if sector_constraint_mode == "Same for all sectors" and unique_sectors:
    col1, col2 = st.sidebar.columns(2)
    sector_min_common = col1.number_input(
        "Min per sector (%)", min_value=0.0, max_value=50.0,
        value=0.0, step=1.0,
    ) / 100.0
    sector_max_common = col2.number_input(
        "Max per sector (%)", min_value=5.0, max_value=100.0,
        value=35.0, step=1.0,
    ) / 100.0
    for s in unique_sectors:
        sector_caps[s] = (sector_min_common, sector_max_common)
elif sector_constraint_mode == "Custom per sector" and unique_sectors:
    st.sidebar.markdown("**Per-sector min/max (%)**")
    for s in unique_sectors:
        col1, col2 = st.sidebar.columns(2)
        s_min = col1.number_input(
            f"{s} min", min_value=0.0, max_value=50.0,
            value=0.0, step=1.0, key=f"smin_{s}",
        ) / 100.0
        s_max = col2.number_input(
            f"{s} max", min_value=5.0, max_value=100.0,
            value=35.0, step=1.0, key=f"smax_{s}",
        ) / 100.0
        sector_caps[s] = (s_min, s_max)

st.sidebar.subheader("6. Other Settings")
risk_free_rate = st.sidebar.number_input(
    "Risk-free rate (annual, %)", min_value=0.0, max_value=20.0,
    value=6.5, step=0.1,
) / 100.0

n_simulations = st.sidebar.select_slider(
    "Monte Carlo simulations",
    options=[1000, 5000, 10000, 25000, 50000],
    value=10000,
)

run_button = st.sidebar.button(
    "Run Analysis", type="primary", use_container_width=True,
)


# =====================================================================
# HEADER
# =====================================================================
st.title("Quant Portfolio Analytics Dashboard")
st.caption(
    "Hedge-fund-style risk attribution, multi-benchmark comparison, "
    "sector concentration, and constrained portfolio optimisation."
)


# =====================================================================
# VALIDATION
# =====================================================================
if not run_button and "results" not in st.session_state:
    st.info(
        "Configure your portfolio in the sidebar and click **Run Analysis**.\n\n"
        "The dashboard will compute:\n"
        "- Full risk and return metrics (Sharpe, Sortino, Calmar, VaR, CVaR, Beta, Alpha, IR, Treynor, Omega)\n"
        "- Multi-benchmark comparison\n"
        "- Sector concentration & Herfindahl index\n"
        "- Correlation analysis\n"
        "- Constrained optimisation: Max Sharpe + Min Volatility, with per-stock and per-sector limits\n"
        "- Before vs After comparison on optimised weights"
    )
    st.stop()

if run_button:
    if len(selected_tickers) < 2:
        st.error("Please select at least 2 stocks.")
        st.stop()

    # Validate constraints feasibility
    if selected_tickers:
        total_min = sum(per_stock_min.get(t, 0) for t in selected_tickers)
        total_max = sum(per_stock_max.get(t, 1) for t in selected_tickers)
        if total_min > 1:
            st.error(
                f"Stock minimum weights sum to {total_min*100:.1f}% (>100%). "
                "Reduce per-stock minimums."
            )
            st.stop()
        if total_max < 1:
            st.error(
                f"Stock maximum weights sum to {total_max*100:.1f}% (<100%). "
                "Increase per-stock maximums or add more stocks."
            )
            st.stop()


# =====================================================================
# DATA FETCH
# =====================================================================
with st.spinner("Fetching price data from Yahoo Finance..."):
    if date_mode == "Same date for all stocks":
        prices = fetch_multiple_tickers(
            tuple(selected_tickers),
            str(common_start), str(common_end),
        )
        prices = prices.dropna(axis=1, how="all")
    else:
        holdings = {t: {"start": str(per_stock_dates[t])} for t in selected_tickers}
        prices = fetch_with_individual_dates(holdings, str(common_end))
        prices = prices.dropna(axis=1, how="all")

    if prices.empty or prices.shape[1] < 2:
        st.error(
            "Could not fetch sufficient data. Check tickers and date range."
        )
        st.stop()

    valid_tickers = list(prices.columns)
    dropped = set(selected_tickers) - set(valid_tickers)
    if dropped:
        st.warning(f"Dropped (no data): {', '.join(dropped)}")

    bench_start = (str(common_start) if date_mode == "Same date for all stocks"
                   else str(min(per_stock_dates.values())))
    benchmarks_df = fetch_benchmarks(
        selected_benchmarks, bench_start, str(common_end),
    ) if selected_benchmarks else pd.DataFrame()


# =====================================================================
# WEIGHT CONSTRUCTION
# =====================================================================
amounts = np.array([per_stock_amount[t] for t in valid_tickers], dtype=float)
total_capital = amounts.sum()
weights_current = amounts / total_capital

returns_df = compute_returns(prices).dropna(how="all")
returns_df_filled = returns_df.fillna(0.0)

port_ret_current = portfolio_returns(returns_df_filled, weights_current)
port_ret_current.name = "Current Portfolio"

# Build constraint inputs for optimiser
asset_bounds = [(per_stock_min.get(t, 0.0), per_stock_max.get(t, 1.0))
                for t in valid_tickers]
sector_map = get_sector_map(valid_tickers)


# =====================================================================
# TABS
# =====================================================================
tab_overview, tab_metrics, tab_sector, tab_bench, tab_corr, tab_opt = st.tabs([
    "Overview",
    "Risk & Return Metrics",
    "Sector Concentration",
    "Benchmark Comparison",
    "Correlation & Diversification",
    "Optimised Portfolio",
])


# =====================================================================
# TAB 1 — OVERVIEW
# =====================================================================
with tab_overview:
    st.subheader("Portfolio Snapshot")

    metrics_now = all_metrics(port_ret_current, rf=risk_free_rate)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Capital Deployed", total_capital, "Capital Deployed", "currency")
    with c2: kpi_card("Cumulative Return", metrics_now["Cumulative Return"], "Cumulative Return", "pct")
    with c3: kpi_card("CAGR", metrics_now["CAGR"], "CAGR", "pct")
    with c4: kpi_card("Volatility (ann.)", metrics_now["Annualized Volatility"], "Annualized Volatility", "pct")
    with c5: kpi_card("Sharpe Ratio", metrics_now["Sharpe Ratio"], "Sharpe Ratio", "ratio")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Sortino Ratio", metrics_now["Sortino Ratio"], "Sortino Ratio", "ratio")
    with c2: kpi_card("Calmar Ratio", metrics_now["Calmar Ratio"], "Calmar Ratio", "ratio")
    with c3: kpi_card("Max Drawdown", metrics_now["Max Drawdown"], "Max Drawdown", "pct")
    with c4: kpi_card("VaR (95%, daily)", metrics_now["VaR (95%)"], "VaR (95%)", "pct")
    with c5: kpi_card("CVaR (95%, daily)", metrics_now["CVaR (95%)"], "CVaR (95%)", "pct")

    st.divider()

    st.subheader("Equity Curve")
    equity = (1 + port_ret_current).cumprod() * total_capital
    final_pnl = equity.iloc[-1] - total_capital
    line_color = "#1B7F4A" if final_pnl >= 0 else "#B23A48"
    fill_color = ("rgba(27, 127, 74, 0.10)" if final_pnl >= 0
                  else "rgba(178, 58, 72, 0.10)")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        mode="lines", name="Portfolio Value",
        line=dict(color=line_color, width=2),
        fill="tozeroy", fillcolor=fill_color,
        hovertemplate="<b>%{x|%d %b %Y}</b><br>₹%{y:,.0f}<extra></extra>",
    ))
    fig.add_hline(
        y=total_capital, line_dash="dot", line_color="grey",
        annotation_text=f"Initial Capital: ₹{total_capital:,.0f}",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Portfolio Value Over Time",
        height=400, hovermode="x unified", showlegend=False,
        yaxis_title="Value (INR)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Drawdown")
    dd = drawdown_series(port_ret_current)
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=dd.index, y=dd.values * 100,
        fill="tozeroy", name="Drawdown",
        line=dict(color="#B23A48", width=1.5),
        fillcolor="rgba(178, 58, 72, 0.15)",
    ))
    fig_dd.update_layout(
        height=300, yaxis_title="Drawdown (%)",
        hovermode="x unified", showlegend=False,
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    st.subheader("Current Holdings")
    holdings_table = pd.DataFrame({
        "Ticker": valid_tickers,
        "Sector": [sector_map[t] for t in valid_tickers],
        "Capital (INR)": [f"₹{a:,.0f}" for a in amounts],
        "Weight": [f"{w*100:.2f}%" for w in weights_current],
    })
    st.dataframe(holdings_table, use_container_width=True, hide_index=True)


# =====================================================================
# TAB 2 — RISK & RETURN METRICS
# =====================================================================
with tab_metrics:
    st.subheader("Comprehensive Risk & Return Metrics")
    st.caption("Hover over the ? next to any metric for its definition.")

    bench_for_metrics = None
    if not benchmarks_df.empty:
        bench_returns = benchmarks_df.pct_change().dropna()
        if not bench_returns.empty:
            bench_for_metrics = bench_returns.iloc[:, 0]

    metrics_full = all_metrics(port_ret_current, bench_for_metrics, rf=risk_free_rate)

    st.markdown("##### Return Metrics")
    c1, c2, c3 = st.columns(3)
    with c1: kpi_card("Cumulative Return", metrics_full["Cumulative Return"], "Cumulative Return", "pct")
    with c2: kpi_card("CAGR", metrics_full["CAGR"], "CAGR", "pct")
    with c3: kpi_card("Annualized Return", metrics_full["Annualized Return"], "Annualized Return", "pct")

    st.markdown("##### Risk Metrics")
    c1, c2, c3 = st.columns(3)
    with c1: kpi_card("Annualized Volatility", metrics_full["Annualized Volatility"], "Annualized Volatility", "pct")
    with c2: kpi_card("Downside Deviation", metrics_full["Downside Deviation"], "Downside Deviation", "pct")
    with c3: kpi_card("Maximum Drawdown", metrics_full["Max Drawdown"], "Max Drawdown", "pct")

    c1, c2, c3 = st.columns(3)
    with c1: kpi_card("VaR (95%)", metrics_full["VaR (95%)"], "VaR (95%)", "pct")
    with c2: kpi_card("VaR (99%)", metrics_full["VaR (99%)"], "VaR (99%)", "pct")
    with c3: kpi_card("CVaR (95%)", metrics_full["CVaR (95%)"], "CVaR (95%)", "pct")

    st.markdown("##### Risk-Adjusted Metrics")
    c1, c2, c3 = st.columns(3)
    with c1: kpi_card("Sharpe Ratio", metrics_full["Sharpe Ratio"], "Sharpe Ratio", "ratio")
    with c2: kpi_card("Sortino Ratio", metrics_full["Sortino Ratio"], "Sortino Ratio", "ratio")
    with c3: kpi_card("Calmar Ratio", metrics_full["Calmar Ratio"], "Calmar Ratio", "ratio")

    if "Information Ratio" in metrics_full:
        c1, c2, c3 = st.columns(3)
        with c1: kpi_card("Omega Ratio", metrics_full["Omega Ratio"], "Omega Ratio", "ratio")
        with c2: kpi_card("Information Ratio", metrics_full["Information Ratio"], "Information Ratio", "ratio")
        with c3: kpi_card("Treynor Ratio", metrics_full["Treynor Ratio"], "Treynor Ratio", "ratio4")
    else:
        c1, _, _ = st.columns(3)
        with c1: kpi_card("Omega Ratio", metrics_full["Omega Ratio"], "Omega Ratio", "ratio")

    st.markdown("##### Distribution & Market Sensitivity")
    c1, c2, c3 = st.columns(3)
    with c1: kpi_card("Skewness", metrics_full["Skewness"], "Skewness", "ratio")
    with c2: kpi_card("Excess Kurtosis", metrics_full["Excess Kurtosis"], "Excess Kurtosis", "ratio")
    with c3: kpi_card("Tail Ratio", metrics_full["Tail Ratio"], "Tail Ratio", "ratio")

    if "Beta" in metrics_full:
        c1, c2, _ = st.columns(3)
        with c1: kpi_card("Beta", metrics_full["Beta"], "Beta", "ratio")
        with c2: kpi_card("Alpha (Jensen, ann.)", metrics_full["Alpha (Jensen)"], "Alpha (Jensen)", "pct")

    st.divider()

    st.subheader("Daily Return Distribution")
    var_95 = metrics_full["VaR (95%)"] * 100
    daily_pct = (port_ret_current * 100).dropna()
    bin_size = (daily_pct.max() - daily_pct.min()) / 60 if len(daily_pct) > 0 else 0.1

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=daily_pct[daily_pct < 0],
        xbins=dict(start=daily_pct.min(), end=0, size=bin_size),
        marker_color="#B23A48", opacity=0.75, name="Negative Days",
    ))
    fig_dist.add_trace(go.Histogram(
        x=daily_pct[daily_pct >= 0],
        xbins=dict(start=0, end=daily_pct.max(), size=bin_size),
        marker_color="#1B7F4A", opacity=0.75, name="Positive Days",
    ))
    fig_dist.add_vline(
        x=-var_95, line_dash="dash", line_color="black",
        annotation_text=f"VaR 95%: -{var_95:.2f}%",
    )
    fig_dist.update_layout(
        xaxis_title="Daily Return (%)", yaxis_title="Frequency",
        height=400, bargap=0.02, barmode="overlay",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Rolling 60-Day Annualised Volatility")
    rolling_vol = (port_ret_current.rolling(60).std() * np.sqrt(TRADING_DAYS) * 100)
    fig_rv = go.Figure()
    fig_rv.add_trace(go.Scatter(
        x=rolling_vol.index, y=rolling_vol.values, name="Rolling Vol",
        line=dict(color="darkorange", width=1.8),
    ))
    fig_rv.update_layout(yaxis_title="Annualised Vol (%)", height=350)
    st.plotly_chart(fig_rv, use_container_width=True)


# =====================================================================
# TAB 3 — SECTOR CONCENTRATION
# =====================================================================
with tab_sector:
    st.subheader("Sector Allocation")

    sector_df = pd.DataFrame({
        "Ticker": valid_tickers,
        "Sector": [sector_map[t] for t in valid_tickers],
        "Weight": weights_current,
        "Capital": amounts,
    })
    by_sector = sector_df.groupby("Sector").agg(
        Weight=("Weight", "sum"),
        Capital=("Capital", "sum"),
        Stocks=("Ticker", "count"),
    ).reset_index().sort_values("Weight", ascending=False)

    # Compute optimised allocation for the second pie
    with st.spinner("Computing optimised sector allocation..."):
        mc_returns_sector = returns_df.dropna()
        opt_by_sector = None
        if not mc_returns_sector.empty and mc_returns_sector.shape[0] >= 30:
            try:
                ms_for_sector = optimize_max_sharpe(
                    mc_returns_sector, rf=risk_free_rate,
                    asset_bounds=asset_bounds,
                    sector_map=sector_map,
                    sector_caps=sector_caps if sector_caps else None,
                )
                w_optimised = np.array([ms_for_sector["weights"].get(t, 0)
                                         for t in valid_tickers])
                opt_sector_df = pd.DataFrame({
                    "Sector": [sector_map[t] for t in valid_tickers],
                    "Weight": w_optimised,
                })
                opt_by_sector = opt_sector_df.groupby("Sector").agg(
                    Weight=("Weight", "sum"),
                ).reset_index().sort_values("Weight", ascending=False)
                opt_by_sector = opt_by_sector[opt_by_sector["Weight"] > 0.001]
            except Exception:
                opt_by_sector = None

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Current Allocation")
        fig_pie1 = px.pie(
            by_sector, names="Sector", values="Weight", hole=0.4,
        )
        fig_pie1.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie1.update_layout(height=420, showlegend=False)
        st.plotly_chart(fig_pie1, use_container_width=True)

    with col2:
        st.markdown("##### Optimised Allocation (Max Sharpe)")
        if opt_by_sector is not None and not opt_by_sector.empty:
            fig_pie2 = px.pie(
                opt_by_sector, names="Sector", values="Weight", hole=0.4,
            )
            fig_pie2.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie2.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig_pie2, use_container_width=True)
        else:
            st.info("Optimisation unavailable for this configuration.")

    st.divider()

    st.subheader("Concentration Diagnostics")
    hhi_stocks = float(np.sum(weights_current ** 2))
    hhi_sector = float(np.sum(by_sector["Weight"].values ** 2))
    effective_n_stocks = 1 / hhi_stocks if hhi_stocks > 0 else 0
    top3_weight = float(np.sort(weights_current)[::-1][:min(3, len(weights_current))].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("HHI (Stocks)", hhi_stocks, "HHI (Stocks)", "ratio4")
    with c2: kpi_card("Effective # Stocks", effective_n_stocks, "Effective # Stocks", "int")
    with c3: kpi_card("HHI (Sectors)", hhi_sector, "HHI (Sectors)", "ratio4")
    with c4: kpi_card("Top-3 Concentration", top3_weight, "Top 3 Concentration", "pct")

    sector_table = by_sector.copy()
    sector_table["Weight"] = sector_table["Weight"].apply(lambda x: f"{x*100:.2f}%")
    sector_table["Capital"] = sector_table["Capital"].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(sector_table, hide_index=True, use_container_width=True)


# =====================================================================
# TAB 4 — BENCHMARK COMPARISON
# =====================================================================
with tab_bench:
    st.subheader("Multi-Benchmark Comparison")

    if benchmarks_df.empty:
        st.warning("No benchmarks selected or no data available.")
    else:
        bench_returns = benchmarks_df.pct_change().dropna(how="all")
        common_idx = port_ret_current.index.intersection(bench_returns.index)
        port_aligned = port_ret_current.loc[common_idx]

        fig_cum = go.Figure()
        port_cum = (1 + port_aligned).cumprod() * 100
        fig_cum.add_trace(go.Scatter(
            x=port_cum.index, y=port_cum.values,
            name="Portfolio", line=dict(width=3, color="#1f4e79"),
        ))
        for col in bench_returns.columns:
            b_aligned = bench_returns[col].loc[common_idx].fillna(0)
            b_cum = (1 + b_aligned).cumprod() * 100
            fig_cum.add_trace(go.Scatter(
                x=b_cum.index, y=b_cum.values, name=col,
                line=dict(dash="dash"),
            ))
        fig_cum.update_layout(
            title="Cumulative Performance (rebased to 100)",
            yaxis_title="Index (start=100)", height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig_cum, use_container_width=True)

        st.subheader("Side-by-Side Metrics")
        comparison = {"Portfolio": all_metrics(port_aligned, rf=risk_free_rate)}
        for col in bench_returns.columns:
            b_series = bench_returns[col].loc[common_idx].fillna(0)
            comparison[col] = all_metrics(b_series, rf=risk_free_rate)

        keys_to_show = [
            "Cumulative Return", "CAGR", "Annualized Volatility",
            "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
            "Max Drawdown", "VaR (95%)", "Skewness",
        ]
        comp_df = pd.DataFrame({
            name: {k: m.get(k, np.nan) for k in keys_to_show}
            for name, m in comparison.items()
        })

        pct_rows = {"Cumulative Return", "CAGR", "Annualized Volatility",
                    "Max Drawdown", "VaR (95%)"}
        formatted = comp_df.copy()
        formatted = formatted.astype(object)
        for idx in formatted.index:
            if idx in pct_rows:
                formatted.loc[idx] = formatted.loc[idx].apply(
                    lambda x: f"{x*100:.2f}%" if pd.notna(x) else "—"
                )
            else:
                formatted.loc[idx] = formatted.loc[idx].apply(
                    lambda x: f"{x:.4f}" if pd.notna(x) else "—"
                )
        st.dataframe(formatted, use_container_width=True)

        st.subheader("Beta, Alpha & Information Ratio per Benchmark")
        ba_rows = []
        for col in bench_returns.columns:
            b_series = bench_returns[col].loc[common_idx].fillna(0)
            beta, alpha = beta_alpha(port_aligned, b_series, risk_free_rate)
            ir = information_ratio(port_aligned, b_series)
            tr = treynor_ratio(port_aligned, b_series, risk_free_rate)
            ba_rows.append({
                "Benchmark": col,
                "Beta": f"{beta:.3f}",
                "Alpha (ann.)": f"{alpha*100:+.2f}%",
                "Information Ratio": f"{ir:+.3f}",
                "Treynor Ratio": f"{tr:.4f}",
            })
        ba_df = pd.DataFrame(ba_rows)
        st.dataframe(ba_df, hide_index=True, use_container_width=True)


# =====================================================================
# TAB 5 — CORRELATION & DIVERSIFICATION
# =====================================================================
with tab_corr:
    st.subheader("Correlation Matrix")

    corr = returns_df.corr()
    fig_heat = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title="Daily Return Correlation",
    )
    fig_heat.update_layout(height=600)
    st.plotly_chart(fig_heat, use_container_width=True)

    n = corr.shape[0]
    avg_corr = (corr.values.sum() - n) / (n * (n - 1)) if n > 1 else 0.0

    if avg_corr < 0.3:
        interpretation = "Low correlation — strong diversification."
    elif avg_corr < 0.6:
        interpretation = "Moderate correlation — partial diversification."
    else:
        interpretation = "High correlation — limited diversification benefit."

    c1, c2 = st.columns(2)
    with c1:
        kpi_card("Average Pairwise Correlation", avg_corr,
                 "Avg Pairwise Correlation", "ratio")
    with c2:
        st.markdown(
            f"""
            <div class="kpi-box">
                <div class="kpi-label">Diversification Assessment</div>
                <div style="font-size: 1rem; margin-top: 6px;">{interpretation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =====================================================================
# TAB 6 — OPTIMISED PORTFOLIO
# =====================================================================
with tab_opt:
    st.subheader("Constrained Portfolio Optimisation")

    # Show active constraints summary
    constraint_summary = []
    if stock_constraint_mode == "Same for all stocks":
        constraint_summary.append(
            f"Stock weights: {min(per_stock_min.values())*100:.1f}% to "
            f"{max(per_stock_max.values())*100:.1f}%"
        )
    else:
        constraint_summary.append("Stock weights: custom per stock")
    if sector_caps:
        if sector_constraint_mode == "Same for all sectors":
            sample = list(sector_caps.values())[0]
            constraint_summary.append(
                f"Sector weights: {sample[0]*100:.1f}% to {sample[1]*100:.1f}%"
            )
        else:
            constraint_summary.append("Sector weights: custom per sector")
    else:
        constraint_summary.append("Sector weights: unconstrained")

    st.caption(
        f"Constraints: {' · '.join(constraint_summary)} · "
        f"{n_simulations:,} Monte Carlo simulations + closed-form SLSQP optimisation."
    )

    with st.spinner(f"Running optimisation..."):
        mc_returns = returns_df.dropna()
        if mc_returns.empty or mc_returns.shape[0] < 30:
            st.error("Not enough overlapping data for optimisation.")
            st.stop()

        mc_df = monte_carlo_simulation(
            mc_returns, n_portfolios=n_simulations, rf=risk_free_rate,
            asset_bounds=asset_bounds,
        )
        max_sharpe_port = optimize_max_sharpe(
            mc_returns, rf=risk_free_rate,
            asset_bounds=asset_bounds,
            sector_map=sector_map,
            sector_caps=sector_caps if sector_caps else None,
        )
        min_vol_port = optimize_min_volatility(
            mc_returns,
            asset_bounds=asset_bounds,
            sector_map=sector_map,
            sector_caps=sector_caps if sector_caps else None,
        )
        ef_df = efficient_frontier(
            mc_returns, n_points=40,
            asset_bounds=asset_bounds,
            sector_map=sector_map,
            sector_caps=sector_caps if sector_caps else None,
        )

    # Warn if constraints couldn't be satisfied
    if not max_sharpe_port.get("success", True):
        st.warning(
            f"Max Sharpe optimiser had trouble: {max_sharpe_port.get('message', 'unknown')}. "
            "Try loosening constraints."
        )
    if not min_vol_port.get("success", True):
        st.warning(
            f"Min Volatility optimiser had trouble: {min_vol_port.get('message', 'unknown')}. "
            "Try loosening constraints."
        )

    fig_mc = go.Figure()
    fig_mc.add_trace(go.Scatter(
        x=mc_df["Volatility"] * 100, y=mc_df["Return"] * 100,
        mode="markers",
        marker=dict(
            color=mc_df["Sharpe"], colorscale="Viridis",
            size=4, showscale=True, colorbar=dict(title="Sharpe"),
        ),
        name="Random Portfolios",
        hovertemplate="Vol: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
    ))
    if not ef_df.empty:
        fig_mc.add_trace(go.Scatter(
            x=ef_df["Volatility"] * 100, y=ef_df["Return"] * 100,
            mode="lines", name="Efficient Frontier",
            line=dict(color="red", width=3, dash="dash"),
        ))
    cur_ret_ann = float(port_ret_current.mean() * TRADING_DAYS)
    cur_vol_ann = float(port_ret_current.std() * np.sqrt(TRADING_DAYS))
    fig_mc.add_trace(go.Scatter(
        x=[cur_vol_ann * 100], y=[cur_ret_ann * 100],
        mode="markers+text", name="Current Portfolio",
        marker=dict(color="black", size=18, symbol="x"),
        text=["Current"], textposition="top center",
    ))
    fig_mc.add_trace(go.Scatter(
        x=[max_sharpe_port["volatility"] * 100],
        y=[max_sharpe_port["return"] * 100],
        mode="markers+text", name="Max Sharpe",
        marker=dict(color="gold", size=20, symbol="star",
                    line=dict(color="black", width=1)),
        text=["Max Sharpe"], textposition="top center",
    ))
    fig_mc.add_trace(go.Scatter(
        x=[min_vol_port["volatility"] * 100],
        y=[min_vol_port["return"] * 100],
        mode="markers+text", name="Min Volatility",
        marker=dict(color="cyan", size=18, symbol="diamond",
                    line=dict(color="black", width=1)),
        text=["Min Vol"], textposition="bottom center",
    ))
    fig_mc.update_layout(
        title="Risk-Return Map: Monte Carlo Cloud + Efficient Frontier",
        xaxis_title="Annualised Volatility (%)",
        yaxis_title="Annualised Return (%)",
        height=600, hovermode="closest",
    )
    st.plotly_chart(fig_mc, use_container_width=True)

    st.subheader("Optimised Weights")
    weights_df = pd.DataFrame({
        "Ticker": valid_tickers,
        "Sector": [sector_map[t] for t in valid_tickers],
        "Current Weight": [f"{w*100:.2f}%" for w in weights_current],
        "Max Sharpe Weight": [f"{max_sharpe_port['weights'].get(t, 0)*100:.2f}%"
                              for t in valid_tickers],
        "Min Vol Weight": [f"{min_vol_port['weights'].get(t, 0)*100:.2f}%"
                           for t in valid_tickers],
    })
    st.dataframe(weights_df, hide_index=True, use_container_width=True)

    st.subheader("Weight Reallocation: Current to Max Sharpe")
    fig_re = go.Figure()
    fig_re.add_trace(go.Bar(
        name="Current", x=valid_tickers, y=weights_current * 100,
        marker_color="#1f4e79",
    ))
    fig_re.add_trace(go.Bar(
        name="Max Sharpe", x=valid_tickers,
        y=[max_sharpe_port["weights"].get(t, 0) * 100 for t in valid_tickers],
        marker_color="gold",
    ))
    fig_re.update_layout(barmode="group", yaxis_title="Weight (%)", height=400)
    st.plotly_chart(fig_re, use_container_width=True)

    st.divider()

    st.subheader("Before vs After: Current vs Optimised Portfolios")

    w_max_sharpe = np.array([max_sharpe_port["weights"].get(t, 0)
                              for t in valid_tickers])
    w_min_vol = np.array([min_vol_port["weights"].get(t, 0)
                           for t in valid_tickers])

    port_ret_max_sharpe = portfolio_returns(returns_df_filled, w_max_sharpe)
    port_ret_min_vol = portfolio_returns(returns_df_filled, w_min_vol)

    m_current = all_metrics(port_ret_current, rf=risk_free_rate)
    m_max_sharpe = all_metrics(port_ret_max_sharpe, rf=risk_free_rate)
    m_min_vol = all_metrics(port_ret_min_vol, rf=risk_free_rate)

    keys_show = [
        "Cumulative Return", "CAGR", "Annualized Volatility",
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Max Drawdown", "VaR (95%)", "CVaR (95%)",
    ]
    pct_keys = {"Cumulative Return", "CAGR", "Annualized Volatility",
                "Max Drawdown", "VaR (95%)", "CVaR (95%)"}

    rows = []
    for k in keys_show:
        row = {"Metric": k}
        for name, m in [("Current", m_current),
                         ("Max Sharpe", m_max_sharpe),
                         ("Min Volatility", m_min_vol)]:
            v = m.get(k, np.nan)
            row[name] = (f"{v*100:.2f}%" if k in pct_keys else f"{v:.4f}")
        rows.append(row)
    cmp_df = pd.DataFrame(rows)
    st.dataframe(cmp_df, hide_index=True, use_container_width=True)

    st.subheader("Equity Curves: Current vs Optimised")
    fig_eq = go.Figure()
    for series, name, color in [
        (port_ret_current, "Current", "#1f4e79"),
        (port_ret_max_sharpe, "Max Sharpe Optimised", "gold"),
        (port_ret_min_vol, "Min Volatility Optimised", "cyan"),
    ]:
        eq = (1 + series).cumprod() * 100
        fig_eq.add_trace(go.Scatter(
            x=eq.index, y=eq.values, name=name,
            line=dict(color=color, width=2),
        ))
    fig_eq.update_layout(
        yaxis_title="Index (start=100)", height=450,
        hovermode="x unified", title="Cumulative Performance Comparison",
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    sharpe_uplift = m_max_sharpe["Sharpe Ratio"] - m_current["Sharpe Ratio"]
    vol_reduction = m_current["Annualized Volatility"] - m_min_vol["Annualized Volatility"]

    c1, c2 = st.columns(2)
    with c1:
        kpi_card("Sharpe Uplift (Max Sharpe vs Current)",
                 sharpe_uplift, "Sharpe Ratio", "ratio")
    with c2:
        kpi_card("Volatility Reduction (Min Vol vs Current)",
                 vol_reduction, "Annualized Return", "pct")


# =====================================================================
# FOOTER
# =====================================================================
st.sidebar.divider()
st.sidebar.caption(
    "For research and educational use only. Not investment advice. "
    "Past performance does not guarantee future returns."
)