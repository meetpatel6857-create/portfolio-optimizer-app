"""
Quant metrics for portfolio analysis.
All metrics annualised assuming 252 trading days unless noted.
"""

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


# ---------- Return metrics ----------

def cumulative_return(returns: pd.Series) -> float:
    """Total compounded return over the period."""
    return float((1 + returns).prod() - 1)


def cagr(returns: pd.Series) -> float:
    """Compound Annual Growth Rate."""
    n_days = len(returns)
    if n_days == 0:
        return 0.0
    total = (1 + returns).prod()
    years = n_days / TRADING_DAYS
    if years <= 0 or total <= 0:
        return 0.0
    return float(total ** (1 / years) - 1)


def annualized_return(returns: pd.Series) -> float:
    """Mean daily return annualised."""
    return float(returns.mean() * TRADING_DAYS)


# ---------- Risk metrics ----------

def annualized_volatility(returns: pd.Series) -> float:
    """Annualised standard deviation of returns."""
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def downside_deviation(returns: pd.Series, mar: float = 0.0) -> float:
    """Annualised standard deviation of returns below MAR (target)."""
    daily_mar = mar / TRADING_DAYS
    downside = returns[returns < daily_mar] - daily_mar
    if len(downside) == 0:
        return 0.0
    return float(np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    return float(dd.min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Full drawdown series for plotting."""
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    return (cum - running_max) / running_max


def value_at_risk(returns: pd.Series, alpha: float = 0.05, method: str = "historical") -> float:
    """
    Value at Risk at confidence level (1-alpha).
    Returns a positive number representing the loss.
    method: 'historical' or 'parametric' (Gaussian).
    """
    if len(returns) == 0:
        return 0.0
    if method == "historical":
        var_daily = -np.percentile(returns, alpha * 100)
    else:
        mu, sigma = returns.mean(), returns.std()
        var_daily = -(mu + sigma * stats.norm.ppf(alpha))
    return float(var_daily)


def conditional_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """Expected Shortfall / CVaR — average loss in the worst alpha tail."""
    if len(returns) == 0:
        return 0.0
    cutoff = np.percentile(returns, alpha * 100)
    tail = returns[returns <= cutoff]
    if len(tail) == 0:
        return 0.0
    return float(-tail.mean())


# ---------- Risk-adjusted metrics ----------

def sharpe_ratio(returns: pd.Series, rf: float = 0.065) -> float:
    """
    Sharpe ratio. rf is annualised risk-free rate.
    Default 6.5% — current Indian 10y G-Sec area.
    """
    excess = returns - rf / TRADING_DAYS
    vol = returns.std()
    if vol == 0 or np.isnan(vol):
        return 0.0
    return float(excess.mean() / vol * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, rf: float = 0.065) -> float:
    """Sortino: like Sharpe but uses downside deviation only."""
    excess_ann = annualized_return(returns) - rf
    dd = downside_deviation(returns, mar=rf)
    if dd == 0:
        return 0.0
    return float(excess_ann / dd)


def calmar_ratio(returns: pd.Series) -> float:
    """CAGR / |Max Drawdown|."""
    mdd = max_drawdown(returns)
    if mdd == 0:
        return 0.0
    return float(cagr(returns) / abs(mdd))


def information_ratio(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """(Portfolio - Benchmark) / tracking error, annualised."""
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return 0.0
    active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    te = active.std()
    if te == 0:
        return 0.0
    return float(active.mean() / te * np.sqrt(TRADING_DAYS))


def beta_alpha(returns: pd.Series, benchmark_returns: pd.Series, rf: float = 0.065) -> tuple:
    """CAPM beta and Jensen's alpha (annualised)."""
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return 0.0, 0.0
    p, b = aligned.iloc[:, 0], aligned.iloc[:, 1]
    cov = np.cov(p, b)[0, 1]
    var_b = np.var(b)
    if var_b == 0:
        return 0.0, 0.0
    beta = cov / var_b
    rf_daily = rf / TRADING_DAYS
    alpha_daily = p.mean() - (rf_daily + beta * (b.mean() - rf_daily))
    return float(beta), float(alpha_daily * TRADING_DAYS)


def treynor_ratio(returns: pd.Series, benchmark_returns: pd.Series, rf: float = 0.065) -> float:
    """(Portfolio return - rf) / beta."""
    beta, _ = beta_alpha(returns, benchmark_returns, rf)
    if beta == 0:
        return 0.0
    return float((annualized_return(returns) - rf) / beta)


def omega_ratio(returns: pd.Series, mar: float = 0.0) -> float:
    """Omega: probability-weighted gains over losses relative to threshold."""
    daily_mar = mar / TRADING_DAYS
    gains = (returns - daily_mar).clip(lower=0).sum()
    losses = (daily_mar - returns).clip(lower=0).sum()
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def tail_ratio(returns: pd.Series) -> float:
    """Right tail (95th percentile) / |Left tail (5th percentile)|."""
    if len(returns) == 0:
        return 0.0
    right = np.percentile(returns, 95)
    left = abs(np.percentile(returns, 5))
    if left == 0:
        return 0.0
    return float(right / left)


def skewness(returns: pd.Series) -> float:
    return float(stats.skew(returns.dropna()))


def kurtosis(returns: pd.Series) -> float:
    """Excess kurtosis."""
    return float(stats.kurtosis(returns.dropna()))


# ---------- Portfolio aggregate ----------

def portfolio_returns(returns_df: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Weighted daily portfolio returns."""
    aligned = returns_df.dropna()
    return aligned @ weights


def all_metrics(returns: pd.Series, benchmark_returns: pd.Series = None,
                rf: float = 0.065) -> dict:
    """One-shot metrics dictionary for display."""
    out = {
        "Cumulative Return": cumulative_return(returns),
        "CAGR": cagr(returns),
        "Annualized Return": annualized_return(returns),
        "Annualized Volatility": annualized_volatility(returns),
        "Downside Deviation": downside_deviation(returns, mar=rf),
        "Max Drawdown": max_drawdown(returns),
        "Sharpe Ratio": sharpe_ratio(returns, rf),
        "Sortino Ratio": sortino_ratio(returns, rf),
        "Calmar Ratio": calmar_ratio(returns),
        "Omega Ratio": omega_ratio(returns, mar=rf),
        "VaR (95%)": value_at_risk(returns, 0.05, "historical"),
        "VaR (99%)": value_at_risk(returns, 0.01, "historical"),
        "CVaR (95%)": conditional_var(returns, 0.05),
        "Skewness": skewness(returns),
        "Excess Kurtosis": kurtosis(returns),
        "Tail Ratio": tail_ratio(returns),
    }
    if benchmark_returns is not None and len(benchmark_returns) > 0:
        beta, alpha = beta_alpha(returns, benchmark_returns, rf)
        out["Beta"] = beta
        out["Alpha (Jensen)"] = alpha
        out["Information Ratio"] = information_ratio(returns, benchmark_returns)
        out["Treynor Ratio"] = treynor_ratio(returns, benchmark_returns, rf)
    return out