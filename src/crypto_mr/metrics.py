from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from crypto_mr.types import BacktestResult


HOURS_PER_YEAR = 8760
BANKRUPTCY_SHARPE = -float(np.sqrt(HOURS_PER_YEAR))
METRIC_KEYS = (
    "annual_return",
    "annual_volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "turnover",
    "average_holding_hours",
    "win_rate",
    "net_profit_per_trade",
    "long_pnl",
    "short_pnl",
    "fees",
    "slippage",
    "funding",
)


@dataclass(frozen=True)
class PositionEpisode:
    symbol: str
    side: str
    start: pd.Timestamp
    end: pd.Timestamp | None
    holding_hours: float | None
    net_pnl: float

    @property
    def completed(self) -> bool:
        return self.end is not None


def max_drawdown(equity: pd.Series) -> float:
    clean = _finite_series(equity)
    if clean.empty:
        return 0.0
    running_peak = clean.cummax()
    valid_peak = running_peak.where(running_peak > 0.0)
    drawdown = clean.div(valid_peak).sub(1.0)
    value = drawdown.min(skipna=True)
    return _finite_metric(value)


def sharpe_ratio(returns: pd.Series) -> float:
    clean = _finite_series(returns)
    if len(clean) < 2:
        return 0.0
    standard_deviation = clean.std(ddof=1)
    if not np.isfinite(standard_deviation) or standard_deviation <= 0.0:
        return 0.0
    return _finite_metric(clean.mean() / standard_deviation * np.sqrt(HOURS_PER_YEAR))


def sortino_ratio(returns: pd.Series) -> float:
    clean = _finite_series(returns)
    if clean.empty:
        return 0.0
    downside = np.minimum(clean.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    if not np.isfinite(downside_deviation) or downside_deviation <= 0.0:
        return 0.0
    return _finite_metric(clean.mean() / downside_deviation * np.sqrt(HOURS_PER_YEAR))


def annualized_volatility(returns: pd.Series) -> float:
    clean = _finite_series(returns)
    if len(clean) < 2:
        return 0.0
    return _finite_metric(clean.std(ddof=1) * np.sqrt(HOURS_PER_YEAR))


def annualized_return(
    equity: pd.Series,
    *,
    initial_equity: float,
) -> float:
    clean = _finite_series(equity)
    if clean.empty or not np.isfinite(initial_equity) or initial_equity <= 0.0:
        return 0.0
    ending_equity = float(clean.iloc[-1])
    if ending_equity <= 0.0:
        return -1.0
    periods = max(len(clean), 1)
    annualized_log_return = np.log(ending_equity / initial_equity) * HOURS_PER_YEAR / periods
    maximum_log = np.log(np.finfo(float).max)
    return _finite_metric(np.expm1(np.clip(annualized_log_return, -maximum_log, maximum_log)))


def hourly_returns(result: BacktestResult) -> pd.Series:
    equity = pd.to_numeric(result.equity, errors="coerce")
    if equity.empty:
        return pd.Series(dtype=float, name="returns")
    initial_equity = _initial_equity(result)
    returns = equity.pct_change(fill_method=None)
    returns.iloc[0] = (
        equity.iloc[0] / initial_equity - 1.0
        if np.isfinite(initial_equity) and initial_equity > 0.0
        else 0.0
    )
    previous = equity.shift(1)
    returns = returns.mask(previous <= 0.0, 0.0)
    return returns.replace([np.inf, -np.inf], np.nan).fillna(0.0).rename("returns")


def compute_metrics(result: BacktestResult) -> dict[str, object]:
    """Return a finite JSON-ready performance summary.

    Round-trip statistics include completed same-direction position episodes only.
    Positions still open at the report boundary contribute to PnL but are excluded
    from win rate, average holding time, and per-trade profit.
    """
    returns = hourly_returns(result)
    initial_equity = _initial_equity(result)
    annual_return = annualized_return(result.equity, initial_equity=initial_equity)
    drawdown = max_drawdown(result.equity)
    bankrupt = bool(result.bankrupt)
    if bankrupt:
        annual_return = -1.0
        drawdown = -1.0
    episodes = position_episodes(result)
    completed = [episode for episode in episodes if episode.completed]
    open_episodes = len(episodes) - len(completed)
    pnl = result.pnl if isinstance(result.pnl, pd.DataFrame) else pd.DataFrame()
    side_pnl = (
        pd.to_numeric(pnl.get("net_pnl"), errors="coerce").groupby(pnl.get("side")).sum()
        if not pnl.empty and {"side", "net_pnl"}.issubset(pnl.columns)
        else pd.Series(dtype=float)
    )
    symbol_contributions = {
        str(symbol): _finite_metric(value)
        for symbol, value in result.symbol_pnl.sum(axis=0).items()
    }
    positive_profit = sum(max(value, 0.0) for value in symbol_contributions.values())
    concentration_warning = positive_profit > 0.0 and any(
        value > 0.35 * positive_profit for value in symbol_contributions.values()
    )
    fees = _column_sum(result.trades, "fee")
    slippage = _column_sum(result.trades, "slippage")
    funding = _column_sum(result.funding, "cashflow")
    average_equity = _finite_series(result.equity)
    average_positive_equity = average_equity[average_equity > 0.0].mean()
    traded_notional = (
        (
            pd.to_numeric(result.trades["quantity"], errors="coerce").abs()
            * pd.to_numeric(result.trades["execution_price"], errors="coerce").abs()
        ).sum()
        if {"quantity", "execution_price"}.issubset(result.trades.columns)
        else 0.0
    )
    turnover = (
        float(traded_notional / average_positive_equity)
        if np.isfinite(average_positive_equity) and average_positive_equity > 0.0
        else 0.0
    )
    completed_pnl = np.array([episode.net_pnl for episode in completed], dtype=float)
    completed_hours = np.array(
        [episode.holding_hours for episode in completed if episode.holding_hours is not None],
        dtype=float,
    )
    volatility = annualized_volatility(returns)
    calmar = (
        _finite_metric(annual_return / abs(drawdown))
        if drawdown < 0.0 and np.isfinite(drawdown)
        else 0.0
    )
    strategy_returns = returns.reindex(result.market_returns.index)
    metrics: dict[str, object] = {
        "annual_return": annual_return,
        "annual_volatility": volatility,
        "sharpe": BANKRUPTCY_SHARPE if bankrupt else sharpe_ratio(returns),
        "sortino": BANKRUPTCY_SHARPE if bankrupt else sortino_ratio(returns),
        "max_drawdown": drawdown,
        "calmar": calmar,
        "turnover": _finite_metric(turnover),
        "average_holding_hours": _finite_metric(
            completed_hours.mean() if completed_hours.size else 0.0
        ),
        "win_rate": _finite_metric(np.mean(completed_pnl > 0.0) if completed_pnl.size else 0.0),
        "net_profit_per_trade": _finite_metric(completed_pnl.mean() if completed_pnl.size else 0.0),
        "long_pnl": _finite_metric(side_pnl.get("long", 0.0)),
        "short_pnl": _finite_metric(side_pnl.get("short", 0.0)),
        "fees": _finite_metric(fees),
        "slippage": _finite_metric(slippage),
        "funding": _finite_metric(funding),
        "symbol_pnl": symbol_contributions,
        "btc_beta": _market_beta(strategy_returns, result.market_returns, "BTCUSDT"),
        "eth_beta": _market_beta(strategy_returns, result.market_returns, "ETHUSDT"),
        "concentration_warning": bool(concentration_warning),
        "closed_trades": int(len(completed)),
        "open_episodes": int(open_episodes),
        "pnl_reconciled": _pnl_reconciles(result, initial_equity),
        "bankrupt": bankrupt,
    }
    return _json_ready(metrics)


def position_episodes(result: BacktestResult) -> tuple[PositionEpisode, ...]:
    if result.quantities.empty:
        return ()
    pnl_lookup = _side_pnl_lookup(result.pnl)
    episodes: list[PositionEpisode] = []
    for symbol in result.quantities.columns:
        active_side = "flat"
        active_start: pd.Timestamp | None = None
        active_pnl = 0.0
        for timestamp, raw_quantity in result.quantities[symbol].items():
            timestamp = pd.Timestamp(timestamp)
            side = _quantity_side(raw_quantity)
            if active_side != "flat":
                active_pnl += pnl_lookup.get((timestamp, str(symbol), active_side), 0.0)
                if side != active_side:
                    episodes.append(
                        PositionEpisode(
                            symbol=str(symbol),
                            side=active_side,
                            start=active_start,
                            end=timestamp,
                            holding_hours=_hours_between(active_start, timestamp),
                            net_pnl=_finite_metric(active_pnl),
                        )
                    )
                    active_side = "flat"
                    active_start = None
                    active_pnl = 0.0
            if side != "flat" and side != active_side:
                active_side = side
                active_start = timestamp
                active_pnl = pnl_lookup.get((timestamp, str(symbol), side), 0.0)
        if active_side != "flat" and active_start is not None:
            episodes.append(
                PositionEpisode(
                    symbol=str(symbol),
                    side=active_side,
                    start=active_start,
                    end=None,
                    holding_hours=None,
                    net_pnl=_finite_metric(active_pnl),
                )
            )
    return tuple(episodes)


def slice_backtest_result(
    result: BacktestResult,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> BacktestResult:
    start = _utc_timestamp(start)
    end = _utc_timestamp(end)
    index = result.equity.index
    termination = (
        _utc_timestamp(pd.Timestamp(result.termination_timestamp))
        if result.termination_timestamp is not None
        else None
    )
    mask = (index >= start) & (index <= end)
    selected = index[mask]
    before = result.equity.loc[index < start]
    initial_equity = (
        float(before.iloc[-1])
        if not before.empty
        else float(result.metadata.get("initial_equity", 0.0))
    )
    timestamp_fields = (
        "trades",
        "funding",
        "universe",
        "rejected_orders",
        "model_actions",
        "model_audit",
        "event_audit",
        "account_events",
        "pnl",
    )
    original_initial_equity = result.metadata.get(
        "original_initial_equity",
        result.metadata.get("initial_equity", 0.0),
    )
    pre_window_bankruptcy = termination is not None and termination < start
    terminated_in_slice = termination is not None and termination <= end
    updates: dict[str, object] = {
        "equity": result.equity.reindex(selected),
        "weights": result.weights.reindex(selected),
        "cash": result.cash.reindex(selected),
        "quantities": result.quantities.reindex(selected),
        "target_weights": result.target_weights.reindex(selected),
        "symbol_pnl": result.symbol_pnl.reindex(selected),
        "market_returns": result.market_returns.reindex(selected),
        "metadata": {
            **result.metadata,
            "initial_equity": initial_equity,
            "original_initial_equity": original_initial_equity,
            "pre_window_bankruptcy": pre_window_bankruptcy,
            "bankruptcy_before_or_in_window": terminated_in_slice,
        },
    }
    for field in timestamp_fields:
        updates[field] = _slice_timestamp_frame(getattr(result, field), start, end)
    updates.update(
        {
            "status": "bankrupt" if terminated_in_slice else "completed",
            "bankrupt": terminated_in_slice,
            "termination_reason": result.termination_reason if terminated_in_slice else None,
            "termination_timestamp": (
                result.termination_timestamp if terminated_in_slice else None
            ),
        }
    )
    return replace(result, **updates)


def _side_pnl_lookup(pnl: pd.DataFrame) -> dict[tuple[pd.Timestamp, str, str], float]:
    if pnl.empty or not {"timestamp", "symbol", "side", "net_pnl"}.issubset(pnl.columns):
        return {}
    normalized = pnl.copy()
    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
    grouped = normalized.groupby(["timestamp", "symbol", "side"])["net_pnl"].sum()
    return {
        (pd.Timestamp(timestamp), str(symbol), str(side)): _finite_metric(value)
        for (timestamp, symbol, side), value in grouped.items()
    }


def _pnl_reconciles(result: BacktestResult, initial_equity: float) -> bool:
    if result.equity.empty:
        return True
    expected = result.equity.diff()
    expected.iloc[0] = float(result.equity.iloc[0]) - initial_equity
    actual = result.symbol_pnl.reindex(result.equity.index).sum(axis=1)
    return bool(
        np.allclose(
            pd.to_numeric(actual, errors="coerce"),
            pd.to_numeric(expected, errors="coerce"),
            rtol=1e-8,
            atol=1e-8,
            equal_nan=False,
        )
    )


def _market_beta(
    strategy_returns: pd.Series,
    market_returns: pd.DataFrame,
    symbol: str,
) -> float:
    if symbol not in market_returns:
        return 0.0
    aligned = pd.concat(
        [
            pd.to_numeric(strategy_returns, errors="coerce").rename("strategy"),
            pd.to_numeric(market_returns[symbol], errors="coerce").rename("market"),
        ],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan)
    aligned = aligned.dropna()
    if len(aligned) < 2:
        return 0.0
    variance = aligned["market"].var(ddof=1)
    if not np.isfinite(variance) or variance <= 0.0:
        return 0.0
    return _finite_metric(aligned["strategy"].cov(aligned["market"]) / variance)


def _initial_equity(result: BacktestResult) -> float:
    value = result.metadata.get("initial_equity", 0.0)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if np.isfinite(number) else 0.0


def _column_sum(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame:
        return 0.0
    return float(
        pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan).sum()
    )


def _finite_series(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan).dropna()


def _finite_metric(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(number):
        return 0.0
    if np.isposinf(number):
        return float(np.finfo(float).max)
    if np.isneginf(number):
        return float(-np.finfo(float).max)
    return number


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _finite_metric(value)
    return value


def _quantity_side(value: object) -> str:
    try:
        quantity = float(value)
    except (TypeError, ValueError):
        return "flat"
    return "long" if quantity > 1e-12 else "short" if quantity < -1e-12 else "flat"


def _hours_between(start: pd.Timestamp | None, end: pd.Timestamp) -> float:
    if start is None:
        return 0.0
    return _finite_metric((end - start).total_seconds() / 3600.0)


def _slice_timestamp_frame(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    if frame.empty or "timestamp" not in frame:
        return frame.iloc[0:0].copy()
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    return frame.loc[(timestamps >= start) & (timestamps <= end)].reset_index(drop=True)


def _utc_timestamp(timestamp: pd.Timestamp) -> pd.Timestamp:
    return (
        timestamp.tz_convert("UTC")
        if timestamp.tzinfo is not None
        else timestamp.tz_localize("UTC")
    )
