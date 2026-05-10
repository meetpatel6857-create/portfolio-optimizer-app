"""
Portfolio optimisation: Monte Carlo + scipy SLSQP.
Supports per-asset bounds and sector-level min/max constraints.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from utils.metrics import TRADING_DAYS


def _portfolio_stats(weights, mean_returns, cov_matrix, rf=0.065):
    ret = float(np.dot(weights, mean_returns) * TRADING_DAYS)
    vol = float(np.sqrt(weights @ cov_matrix @ weights) * np.sqrt(TRADING_DAYS))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def _build_sector_constraints(tickers, sector_map, sector_caps):
    """
    sector_caps: {sector_name: (min_weight, max_weight)}
    Returns a list of scipy constraint dicts that enforce the caps.
    """
    constraints = []
    if not sector_caps:
        return constraints

    # For each sector with a cap, build linear constraints
    for sector, (s_min, s_max) in sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if sector_map.get(t) == sector]
        if not idx:
            continue
        # max constraint: s_max - sum(w[i] for i in idx) >= 0
        constraints.append({
            "type": "ineq",
            "fun": (lambda w, idx=idx, s_max=s_max:
                    s_max - sum(w[i] for i in idx)),
        })
        # min constraint: sum(w[i] for i in idx) - s_min >= 0
        if s_min > 0:
            constraints.append({
                "type": "ineq",
                "fun": (lambda w, idx=idx, s_min=s_min:
                        sum(w[i] for i in idx) - s_min),
            })
    return constraints


def monte_carlo_simulation(
    returns_df: pd.DataFrame,
    n_portfolios: int = 10000,
    rf: float = 0.065,
    seed: int = 42,
    asset_bounds=None,
) -> pd.DataFrame:
    """
    Generate random weight vectors. asset_bounds is a list of (lo, hi) per asset.
    If provided, we sample within those bounds and renormalise so weights sum to 1.
    Note: pure rejection-sampling is impractical with sector constraints — the
    Monte Carlo cloud here is for visualisation only; the SLSQP solver handles
    the real constraints.
    """
    rng = np.random.default_rng(seed)
    n_assets = returns_df.shape[1]
    mean_ret = returns_df.mean().values
    cov = returns_df.cov().values

    if asset_bounds is None:
        asset_bounds = [(0.0, 1.0)] * n_assets

    los = np.array([b[0] for b in asset_bounds])
    his = np.array([b[1] for b in asset_bounds])

    results = np.zeros((n_portfolios, 3 + n_assets))
    for i in range(n_portfolios):
        # sample from [lo, hi] then normalise. This biases the cloud but is
        # acceptable for visualisation.
        w = rng.uniform(los, his)
        s = w.sum()
        if s <= 0:
            w = np.array([1 / n_assets] * n_assets)
        else:
            w = w / s
        # If normalisation pushed any weight above hi, clamp + renormalise once
        w = np.clip(w, los, his)
        s = w.sum()
        if s > 0:
            w = w / s

        r, v, sh = _portfolio_stats(w, mean_ret, cov, rf)
        results[i, 0] = r
        results[i, 1] = v
        results[i, 2] = sh
        results[i, 3:] = w

    cols = ["Return", "Volatility", "Sharpe"] + list(returns_df.columns)
    return pd.DataFrame(results, columns=cols)


def optimize_max_sharpe(
    returns_df: pd.DataFrame,
    rf: float = 0.065,
    asset_bounds=None,
    sector_map=None,
    sector_caps=None,
) -> dict:
    """
    Closed-form max-Sharpe via SLSQP with per-asset bounds and sector constraints.

    asset_bounds: list of (lo, hi) tuples, length = n_assets
    sector_map: dict ticker -> sector
    sector_caps: dict sector -> (min_weight, max_weight)
    """
    n = returns_df.shape[1]
    tickers = list(returns_df.columns)
    mean_ret = returns_df.mean().values
    cov = returns_df.cov().values

    if asset_bounds is None:
        asset_bounds = [(0.0, 1.0)] * n

    def neg_sharpe(w):
        _, _, s = _portfolio_stats(w, mean_ret, cov, rf)
        return -s

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    if sector_map and sector_caps:
        constraints.extend(_build_sector_constraints(tickers, sector_map, sector_caps))

    # Feasible starting point — use lower bounds + uniform fill
    los = np.array([b[0] for b in asset_bounds])
    if los.sum() <= 1:
        x0 = los + (1 - los.sum()) / n
    else:
        x0 = los / los.sum()

    res = minimize(
        neg_sharpe, x0, method="SLSQP",
        bounds=asset_bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    weights = res.x
    r, v, s = _portfolio_stats(weights, mean_ret, cov, rf)
    return {
        "weights": dict(zip(tickers, weights)),
        "return": r, "volatility": v, "sharpe": s,
        "success": bool(res.success),
        "message": str(res.message),
    }


def optimize_min_volatility(
    returns_df: pd.DataFrame,
    asset_bounds=None,
    sector_map=None,
    sector_caps=None,
) -> dict:
    """Minimum variance with per-asset bounds and sector constraints."""
    n = returns_df.shape[1]
    tickers = list(returns_df.columns)
    cov = returns_df.cov().values
    mean_ret = returns_df.mean().values

    if asset_bounds is None:
        asset_bounds = [(0.0, 1.0)] * n

    def vol(w):
        return np.sqrt(w @ cov @ w)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    if sector_map and sector_caps:
        constraints.extend(_build_sector_constraints(tickers, sector_map, sector_caps))

    los = np.array([b[0] for b in asset_bounds])
    if los.sum() <= 1:
        x0 = los + (1 - los.sum()) / n
    else:
        x0 = los / los.sum()

    res = minimize(
        vol, x0, method="SLSQP",
        bounds=asset_bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    weights = res.x
    r, v, s = _portfolio_stats(weights, mean_ret, cov)
    return {
        "weights": dict(zip(tickers, weights)),
        "return": r, "volatility": v, "sharpe": s,
        "success": bool(res.success),
        "message": str(res.message),
    }


def efficient_frontier(
    returns_df: pd.DataFrame,
    n_points: int = 40,
    asset_bounds=None,
    sector_map=None,
    sector_caps=None,
) -> pd.DataFrame:
    """Efficient frontier with the same constraint set."""
    n = returns_df.shape[1]
    tickers = list(returns_df.columns)
    mean_ret_ann = returns_df.mean().values * TRADING_DAYS
    cov = returns_df.cov().values

    if asset_bounds is None:
        asset_bounds = [(0.0, 1.0)] * n

    target_returns = np.linspace(mean_ret_ann.min(), mean_ret_ann.max(), n_points)
    frontier = []

    los = np.array([b[0] for b in asset_bounds])
    if los.sum() <= 1:
        x0 = los + (1 - los.sum()) / n
    else:
        x0 = los / los.sum()

    base_constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    if sector_map and sector_caps:
        base_constraints.extend(
            _build_sector_constraints(tickers, sector_map, sector_caps)
        )

    for tr in target_returns:
        constraints = list(base_constraints) + [
            {"type": "eq", "fun": lambda w, tr=tr: np.dot(w, mean_ret_ann) - tr},
        ]
        try:
            res = minimize(
                lambda w: np.sqrt(w @ cov @ w),
                x0, method="SLSQP",
                bounds=asset_bounds, constraints=constraints,
                options={"maxiter": 300, "ftol": 1e-8},
            )
            if res.success:
                vol_ann = float(res.fun * np.sqrt(TRADING_DAYS))
                frontier.append({"Return": tr, "Volatility": vol_ann})
        except Exception:
            continue

    return pd.DataFrame(frontier)