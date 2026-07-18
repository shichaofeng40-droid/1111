from collections.abc import Mapping

import numpy as np
import pandas as pd

from crypto_mr.config import AppConfig
from crypto_mr.execution import (
    FUNDING_COLUMNS,
    REJECTED_ORDER_COLUMNS,
    TRADE_COLUMNS,
    process_account_bar,
    trade_rows,
)
from crypto_mr.result_audit import PNL_COLUMNS, attach_result_audit
from crypto_mr.signals import residual_zscore
from crypto_mr.types import BacktestResult, MarketData


BASELINES = (
    "equal_weight_buy_hold",
    "btc_eth_buy_hold",
    "random_long_short_same_turnover",
    "mean_reversion_without_trend_filter",
    "trend_filter_without_mean_reversion",
)
RANDOM_BASELINE_SEED = 20260717
_ACCOUNT_EVENT_COLUMNS = ("timestamp", "stage", "symbol", "event", "reason")


def run_weight_plan(
    market_data: MarketData,
    cfg: AppConfig,
    target_weights: pd.DataFrame,
    *,
    initial_equity: float = 10_000.0,
    metadata: Mapping[str, object] | None = None,
) -> BacktestResult:
    """Execute a causal close-target plan at the next hourly open."""
    data, index, symbols = _aligned_market_data(market_data)
    if not np.isfinite(initial_equity) or initial_equity <= 0.0:
        raise ValueError("initial_equity must be finite and positive")
    targets = target_weights.copy()
    if not isinstance(targets.index, pd.DatetimeIndex) or targets.index.tz is None:
        raise ValueError("target_weights must use a timezone-aware DatetimeIndex")
    targets.index = targets.index.tz_convert("UTC")
    targets = targets.reindex(index=index, columns=symbols)

    zero = pd.Series(0.0, index=symbols, dtype=float)
    nan_target = pd.Series(np.nan, index=symbols, dtype=float)
    cash = float(initial_equity)
    quantities = zero.copy()
    pending_target: pd.Series | None = None
    equity_values: list[float] = []
    cash_values: list[float] = []
    weight_rows: list[pd.Series] = []
    quantity_rows: list[pd.Series] = []
    target_rows: list[pd.Series] = []
    trades_ledger: list[dict[str, object]] = []
    funding_ledger: list[dict[str, object]] = []
    rejected_orders: list[dict[str, object]] = []
    account_events: list[dict[str, object]] = []
    bankrupt = False
    termination_reason: str | None = None
    termination_timestamp = None

    for offset, timestamp in enumerate(index):
        if bankrupt:
            equity_values.append(0.0)
            cash_values.append(0.0)
            weight_rows.append(zero.rename(timestamp))
            quantity_rows.append(zero.rename(timestamp))
            target_rows.append(nan_target.rename(timestamp))
            continue

        accounting = process_account_bar(
            timestamp=timestamp,
            cash=cash,
            current_quantities=quantities,
            pending_target=pending_target,
            open_prices=data.open.iloc[offset],
            high_prices=data.high.iloc[offset],
            low_prices=data.low.iloc[offset],
            close_prices=data.close.iloc[offset],
            funding_rates=data.funding_rate.iloc[offset],
            costs=cfg.costs,
            symbols=symbols,
        )
        pending_target = None
        trades_ledger.extend(trade_rows(accounting.trades))
        funding_ledger.extend(accounting.funding_rows)
        rejected_orders.extend(accounting.rejected_orders)
        if accounting.termination is not None:
            bankrupt = True
            termination_reason = accounting.termination.reason
            termination_timestamp = timestamp.to_pydatetime()
            cash = 0.0
            quantities = zero.copy()
            for symbol in accounting.termination.affected_symbols or ("",):
                account_events.append(
                    {
                        "timestamp": timestamp,
                        "stage": accounting.termination.stage,
                        "symbol": symbol,
                        "event": "conservative_write_off",
                        "reason": accounting.termination.reason,
                    }
                )
            equity = 0.0
            weights = zero.copy()
        else:
            cash = accounting.cash
            quantities = accounting.quantities
            equity = accounting.equity
            weights = accounting.weights

        scheduled = _scheduled_target(targets.iloc[offset], symbols)
        if not bankrupt and scheduled is not None:
            pending_target = scheduled
        equity_values.append(float(equity))
        cash_values.append(float(cash))
        weight_rows.append(weights.rename(timestamp))
        quantity_rows.append(quantities.rename(timestamp))
        target_rows.append((scheduled if scheduled is not None else nan_target).rename(timestamp))

    result = BacktestResult(
        equity=pd.Series(equity_values, index=index, name="equity", dtype=float),
        weights=pd.DataFrame(weight_rows, index=index, columns=symbols, dtype=float),
        trades=pd.DataFrame(trades_ledger, columns=TRADE_COLUMNS),
        funding=pd.DataFrame(funding_ledger, columns=FUNDING_COLUMNS),
        universe=pd.DataFrame(),
        cash=pd.Series(cash_values, index=index, name="cash", dtype=float),
        quantities=pd.DataFrame(quantity_rows, index=index, columns=symbols, dtype=float),
        target_weights=pd.DataFrame(target_rows, index=index, columns=symbols, dtype=float),
        rejected_orders=pd.DataFrame(rejected_orders, columns=REJECTED_ORDER_COLUMNS),
        model_actions=pd.DataFrame(),
        model_audit=pd.DataFrame(),
        event_audit=pd.DataFrame(),
        account_events=pd.DataFrame(account_events, columns=_ACCOUNT_EVENT_COLUMNS),
        status="bankrupt" if bankrupt else "completed",
        bankrupt=bankrupt,
        termination_reason=termination_reason,
        termination_timestamp=termination_timestamp,
        pnl=pd.DataFrame(columns=PNL_COLUMNS),
        symbol_pnl=pd.DataFrame(0.0, index=index, columns=symbols),
        market_returns=pd.DataFrame(index=index, columns=symbols, dtype=float),
        metadata={"initial_equity": float(initial_equity), **dict(metadata or {})},
    )
    return attach_result_audit(
        result,
        data,
        initial_equity=initial_equity,
    )


def run_baselines(
    market_data: MarketData,
    cfg: AppConfig,
    *,
    primary_result: BacktestResult | None,
    initial_equity: float = 10_000.0,
) -> dict[str, BacktestResult]:
    if primary_result is None:
        raise ValueError("primary_result is required to match random baseline turnover")
    _, index, symbols = _aligned_market_data(market_data)
    plans = {
        "equal_weight_buy_hold": _equal_weight_plan(index, symbols),
        "btc_eth_buy_hold": _btc_eth_plan(index, symbols),
        "mean_reversion_without_trend_filter": _mean_reversion_plan(
            market_data.close.reindex(index=index, columns=symbols),
            cfg,
        ),
        "trend_filter_without_mean_reversion": _trend_only_plan(
            market_data.close.reindex(index=index, columns=symbols),
            cfg,
        ),
    }
    results: dict[str, BacktestResult] = {}
    for name in BASELINES:
        if name == "random_long_short_same_turnover":
            results[name] = run_random_baseline(
                market_data,
                cfg,
                primary_result=primary_result,
                initial_equity=initial_equity,
            )
            continue
        baseline_metadata: dict[str, object] = {"baseline": name}
        results[name] = run_weight_plan(
            market_data,
            cfg,
            plans[name],
            initial_equity=initial_equity,
            metadata=baseline_metadata,
        )
    return results


def run_random_baseline(
    market_data: MarketData,
    cfg: AppConfig,
    *,
    primary_result: BacktestResult,
    initial_equity: float = 10_000.0,
) -> BacktestResult:
    _, index, symbols = _aligned_market_data(market_data)
    plan = _random_turnover_plan(index, symbols, primary_result, cfg)
    return run_weight_plan(
        market_data,
        cfg,
        plan,
        initial_equity=initial_equity,
        metadata={
            "baseline": "random_long_short_same_turnover",
            "seed": RANDOM_BASELINE_SEED,
        },
    )


def _equal_weight_plan(index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    plan = _empty_plan(index, symbols)
    if len(index) and len(symbols):
        plan.loc[index[0]] = 1.0 / len(symbols)
    return plan


def _btc_eth_plan(index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    plan = _empty_plan(index, symbols)
    selected = [symbol for symbol in ("BTCUSDT", "ETHUSDT") if symbol in symbols]
    if len(index) and selected:
        plan.loc[index[0]] = 0.0
        plan.loc[index[0], selected] = 1.0 / len(selected)
    return plan


def _random_turnover_plan(
    index: pd.DatetimeIndex,
    symbols: pd.Index,
    primary_result: BacktestResult,
    cfg: AppConfig,
) -> pd.DataFrame:
    plan = _empty_plan(index, symbols)
    if primary_result.trades.empty or len(symbols) < 2:
        return plan
    rng = np.random.default_rng(RANDOM_BASELINE_SEED)
    timestamps = pd.to_datetime(primary_result.trades["timestamp"], utc=True)
    for execution_time in sorted(timestamps.unique()):
        location = index.searchsorted(pd.Timestamp(execution_time))
        if location <= 0 or location >= len(index):
            continue
        signal_time = index[location - 1]
        primary_target = primary_result.target_weights.reindex(index=[signal_time])
        if not primary_target.empty:
            values = pd.to_numeric(primary_target.iloc[0], errors="coerce").fillna(0.0)
            primary_gross = float(values.abs().sum())
        else:
            primary_gross = 0.0
        if primary_gross <= 0.0:
            primary_gross = float(
                primary_result.weights.reindex(index=[execution_time])
                .fillna(0.0)
                .abs()
                .sum(axis=1)
                .iloc[0]
            )
        if primary_gross <= 0.0:
            continue
        positions_per_side = min(cfg.risk.max_positions_per_side, len(symbols) // 2)
        if positions_per_side < 1:
            continue
        permutation = rng.permutation(symbols.to_numpy())
        longs = tuple(str(value) for value in permutation[:positions_per_side])
        shorts = tuple(
            str(value) for value in permutation[positions_per_side : positions_per_side * 2]
        )
        gross = min(
            primary_gross,
            cfg.risk.max_gross_exposure,
            2.0 * positions_per_side * cfg.risk.max_symbol_weight,
        )
        plan.loc[signal_time] = _balanced_weights(
            symbols,
            longs,
            shorts,
            gross,
        )
    return plan


def _mean_reversion_plan(close: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    plan = _empty_plan(close.index, close.columns)
    zscore = residual_zscore(close, tuple(str(symbol) for symbol in close.columns), cfg.signal)
    for timestamp, row in zscore.iterrows():
        clean = pd.to_numeric(row, errors="coerce").dropna()
        longs = tuple(
            str(symbol)
            for symbol in clean[clean <= -cfg.signal.entry_z]
            .sort_values()
            .head(cfg.risk.max_positions_per_side)
            .index
        )
        shorts = tuple(
            str(symbol)
            for symbol in clean[clean >= cfg.signal.entry_z]
            .sort_values(ascending=False)
            .head(cfg.risk.max_positions_per_side)
            .index
        )
        if (
            len(longs) >= cfg.risk.min_positions_per_side
            and len(shorts) >= cfg.risk.min_positions_per_side
        ):
            plan.loc[timestamp] = _balanced_weights(
                close.columns,
                longs,
                shorts,
                _baseline_gross(longs, shorts, cfg),
            )
        elif clean.notna().any():
            plan.loc[timestamp] = 0.0
    return plan


def _trend_only_plan(close: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    plan = _empty_plan(close.index, close.columns)
    valid = close.where(np.isfinite(close) & (close > 0.0))
    fast = valid.rolling(
        cfg.signal.fast_ma_hours,
        min_periods=cfg.signal.fast_ma_hours,
    ).mean()
    slow = valid.rolling(
        cfg.signal.slow_ma_hours,
        min_periods=cfg.signal.slow_ma_hours,
    ).mean()
    score = fast.div(slow).sub(1.0)
    for timestamp, row in score.iterrows():
        clean = pd.to_numeric(row, errors="coerce").dropna()
        longs = tuple(
            str(symbol)
            for symbol in clean[clean > 0.0]
            .sort_values(ascending=False)
            .head(cfg.risk.max_positions_per_side)
            .index
        )
        shorts = tuple(
            str(symbol)
            for symbol in clean[clean < 0.0]
            .sort_values()
            .head(cfg.risk.max_positions_per_side)
            .index
        )
        if (
            len(longs) >= cfg.risk.min_positions_per_side
            and len(shorts) >= cfg.risk.min_positions_per_side
        ):
            plan.loc[timestamp] = _balanced_weights(
                close.columns,
                longs,
                shorts,
                _baseline_gross(longs, shorts, cfg),
            )
        elif clean.notna().any():
            plan.loc[timestamp] = 0.0
    return plan


def _baseline_gross(
    longs: tuple[str, ...],
    shorts: tuple[str, ...],
    cfg: AppConfig,
) -> float:
    side_capacity = min(len(longs), len(shorts)) * cfg.risk.max_symbol_weight
    return min(cfg.risk.max_gross_exposure, 2.0 * side_capacity)


def _balanced_weights(
    symbols: pd.Index,
    longs: tuple[str, ...],
    shorts: tuple[str, ...],
    gross: float,
) -> pd.Series:
    weights = pd.Series(0.0, index=symbols, dtype=float)
    if not longs or not shorts or gross <= 0.0:
        return weights
    weights.loc[list(longs)] = gross / (2.0 * len(longs))
    weights.loc[list(shorts)] = -gross / (2.0 * len(shorts))
    return weights


def _empty_plan(index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=symbols, dtype=float)


def _scheduled_target(row: pd.Series, symbols: pd.Index) -> pd.Series | None:
    if row.isna().all():
        return None
    if row.isna().any():
        raise ValueError("scheduled target rows must specify every symbol")
    numeric = pd.to_numeric(row, errors="coerce")
    if not np.isfinite(numeric).all():
        raise ValueError("scheduled target weights must be finite")
    return numeric.reindex(symbols).astype(float)


def _aligned_market_data(
    market_data: MarketData,
) -> tuple[MarketData, pd.DatetimeIndex, pd.Index]:
    close = market_data.close
    if (
        not isinstance(close, pd.DataFrame)
        or close.empty
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.tz is None
        or close.index.has_duplicates
        or not close.index.is_monotonic_increasing
    ):
        raise ValueError("market data must use a non-empty ordered timezone-aware index")
    index = close.index.tz_convert("UTC")
    symbols = pd.Index(close.columns.astype(str), dtype="object")
    frames = {}
    for name in ("open", "high", "low", "close", "quote_volume", "funding_rate"):
        frame = getattr(market_data, name).copy()
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{name} must use a timezone-aware DatetimeIndex")
        frame.index = frame.index.tz_convert("UTC")
        frame = frame.reindex(index=index, columns=close.columns)
        frame.columns = symbols
        frames[name] = frame
    return MarketData(**frames), index, symbols
