from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from crypto_mr.backtest_universe import (
    UNIVERSE_COLUMNS,
    bar_is_healthy,
    empty_snapshot,
    is_weekly_rebuild,
    rebuild_universe,
    universe_row,
    validate_initial_snapshot,
)
from crypto_mr.config import AppConfig
from crypto_mr.decision import (
    DecisionOutcome,
    PrecomputedSignals,
    precompute_signals,
    target_at_close,
)
from crypto_mr.event_schedule import EVENT_AUDIT_COLUMNS, prepare_event_schedule
from crypto_mr.execution import (
    FUNDING_COLUMNS,
    REJECTED_ORDER_COLUMNS,
    TRADE_COLUMNS,
    ExecutionConstraints,
    advance_holding_hours,
    execute_rebalance,
    funding_cashflow,
    position_sides,
    process_account_bar,
    trade_rows,
)
from crypto_mr.model_audit import (
    MODEL_ACTION_COLUMNS,
    MODEL_AUDIT_COLUMNS,
    ModelService,
)
from crypto_mr.portfolio import (
    apply_event_actions,
    build_target_weights,
    update_position_intents,
    update_trend_intents,
)
from crypto_mr.result_audit import PNL_COLUMNS, attach_result_audit
from crypto_mr.signals import (
    market_stress,
    residual_zscore,
    trend_direction_score,
    trend_scale,
)
from crypto_mr.types import BacktestResult, MarketData, UniverseSnapshot
from crypto_mr.universe import (
    compute_candidate_diagnostics,
    select_reference_universe,
    select_trade_universe,
)


__all__ = (
    "BacktestOptions",
    "StrategyVariant",
    "execute_rebalance",
    "funding_cashflow",
    "run_backtest",
)

ACCOUNT_EVENT_COLUMNS = ("timestamp", "stage", "symbol", "event", "reason")


class StrategyVariant(str, Enum):
    MAIN = "main"
    MEAN_REVERSION_WITHOUT_TREND_FILTER = "mean_reversion_without_trend_filter"
    TREND_FILTER_WITHOUT_MEAN_REVERSION = "trend_filter_without_mean_reversion"


@dataclass(frozen=True)
class BacktestOptions:
    variant: StrategyVariant = StrategyVariant.MAIN
    model_filter_enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.variant, StrategyVariant):
            raise TypeError("variant must be a StrategyVariant")
        if not isinstance(self.model_filter_enabled, bool):
            raise TypeError("model_filter_enabled must be bool")


def run_backtest(
    market_data: MarketData,
    cfg: AppConfig,
    initial_equity: float = 10_000.0,
    *,
    events: Mapping[object, object] | list[dict[str, object]] | None = None,
    model_service: ModelService | None = None,
    universe_snapshot: UniverseSnapshot | None = None,
    options: BacktestOptions | None = None,
) -> BacktestResult:
    """Run a causal hourly backtest with deterministic conservative termination."""
    frames, index, symbols = _normalized_market_data(market_data)
    resolved_options = options or BacktestOptions()
    if not np.isfinite(initial_equity) or initial_equity <= 0.0:
        raise ValueError("initial_equity must be finite and positive")

    zero = pd.Series(0.0, index=symbols, dtype=float)
    cash = float(initial_equity)
    quantities = zero.copy()
    pending_target: pd.Series | None = None
    pending_constraints: ExecutionConstraints | None = None
    snapshot = (
        validate_initial_snapshot(universe_snapshot, index[0])
        if universe_snapshot is not None
        else empty_snapshot(index[0])
    )
    holding_hours = zero.copy()
    previous_sides = {str(symbol): "flat" for symbol in symbols}
    precomputed = _precompute_signals(
        frames["close"],
        frames["funding_rate"],
        cfg,
        resolved_options,
    )
    model_filter_enabled = resolved_options.model_filter_enabled and cfg.model.mode != "off"
    event_schedule = prepare_event_schedule(
        events if model_filter_enabled else None,
        index,
    )
    z_cache: dict[tuple[str, ...], pd.DataFrame] = {}
    trend_table = (
        trend_direction_score(frames["close"], cfg.signal)
        if resolved_options.variant is StrategyVariant.TREND_FILTER_WITHOUT_MEAN_REVERSION
        else None
    )

    equity_values: list[float] = []
    cash_values: list[float] = []
    weight_rows: list[pd.Series] = []
    quantity_rows: list[pd.Series] = []
    target_rows: list[pd.Series] = []
    trades_ledger: list[dict[str, object]] = []
    funding_ledger: list[dict[str, object]] = []
    universe_ledger: list[dict[str, object]] = []
    rejected_orders: list[dict[str, object]] = []
    model_actions: list[dict[str, object]] = []
    model_audit: list[dict[str, object]] = []
    event_audit: list[dict[str, object]] = []
    account_events: list[dict[str, object]] = []

    bankrupt = False
    status = "completed"
    termination_reason: str | None = None
    termination_timestamp = None

    def terminate(
        timestamp: pd.Timestamp,
        stage: str,
        reason: str,
        affected: tuple[str, ...] = (),
    ) -> None:
        nonlocal bankrupt, cash, pending_constraints, pending_target, quantities
        nonlocal status, termination_reason, termination_timestamp
        bankrupt = True
        status = "bankrupt"
        termination_reason = reason
        termination_timestamp = timestamp.to_pydatetime()
        cash = 0.0
        quantities = zero.copy()
        pending_target = None
        pending_constraints = None
        for symbol in affected or ("",):
            account_events.append(
                {
                    "timestamp": timestamp,
                    "stage": stage,
                    "symbol": symbol,
                    "event": "conservative_write_off",
                    "reason": reason,
                }
            )

    def append_state(
        timestamp: pd.Timestamp,
        equity: float,
        actual_weights: pd.Series,
        target_weights: pd.Series,
    ) -> None:
        equity_values.append(float(equity))
        cash_values.append(float(cash))
        weight_rows.append(actual_weights.rename(timestamp))
        quantity_rows.append(quantities.rename(timestamp))
        target_rows.append(target_weights.rename(timestamp))

    for offset, timestamp in enumerate(index):
        if bankrupt:
            universe_ledger.append(universe_row(timestamp, snapshot, healthy=False, rebuilt=False))
            append_state(timestamp, 0.0, zero, zero)
            continue

        accounting = process_account_bar(
            timestamp=timestamp,
            cash=cash,
            current_quantities=quantities,
            pending_target=pending_target,
            open_prices=frames["open"].iloc[offset],
            high_prices=frames["high"].iloc[offset],
            low_prices=frames["low"].iloc[offset],
            close_prices=frames["close"].iloc[offset],
            funding_rates=frames["funding_rate"].iloc[offset],
            costs=cfg.costs,
            symbols=symbols,
            pending_constraints=pending_constraints,
        )
        pending_target = None
        pending_constraints = None
        cash = accounting.cash
        quantities = accounting.quantities
        trades_ledger.extend(trade_rows(accounting.trades))
        funding_ledger.extend(accounting.funding_rows)
        rejected_orders.extend(accounting.rejected_orders)
        if accounting.termination is not None:
            terminate(
                timestamp,
                accounting.termination.stage,
                accounting.termination.reason,
                accounting.termination.affected_symbols,
            )
            universe_ledger.append(universe_row(timestamp, snapshot, healthy=False, rebuilt=False))
            append_state(timestamp, 0.0, zero, zero)
            continue

        equity = accounting.equity
        actual_weights = accounting.weights
        current_sides = position_sides(quantities)
        holding_hours = advance_holding_hours(
            holding_hours,
            previous_sides,
            current_sides,
        )
        previous_sides = current_sides

        rebuilt = is_weekly_rebuild(timestamp) and (universe_snapshot is None or offset > 0)
        if rebuilt:
            snapshot = _rebuild_universe(
                timestamp,
                frames["close"].iloc[:offset],
                frames["quote_volume"].iloc[:offset],
                symbols,
                cfg,
            )
        healthy = bar_is_healthy(
            frames["open"].iloc[offset],
            frames["close"].iloc[offset],
            frames["quote_volume"].iloc[offset],
            snapshot,
        )
        effective_snapshot = UniverseSnapshot(
            timestamp=snapshot.timestamp,
            reference=snapshot.reference,
            active=snapshot.active,
            allow_new_entries=snapshot.allow_new_entries and healthy,
        )
        universe_ledger.append(
            universe_row(
                timestamp,
                effective_snapshot,
                healthy=healthy,
                rebuilt=rebuilt,
            )
        )

        event_audit.extend(event_schedule.audit.get(timestamp, ()))
        event_batch = list(event_schedule.batches.get(timestamp, ()))
        if effective_snapshot.active and healthy:
            if trend_table is not None:
                signal_table = trend_table
                intent_builder = update_trend_intents
            else:
                reference = effective_snapshot.reference
                if reference not in z_cache:
                    z_cache[reference] = residual_zscore(
                        frames["close"],
                        reference,
                        cfg.signal,
                    )
                signal_table = z_cache[reference]
                intent_builder = update_position_intents
            decision = _target_at_close(
                timestamp=timestamp,
                offset=offset,
                symbols=symbols,
                z_table=signal_table,
                precomputed=precomputed,
                actual_weights=actual_weights,
                current_sides=current_sides,
                holding_hours=holding_hours,
                universe=effective_snapshot,
                cfg=cfg,
                event_batch=event_batch,
                model_service=model_service if model_filter_enabled else None,
                intent_builder=intent_builder,
            )
            pending_target = decision.target_weights
            pending_constraints = decision.execution_constraints
            model_actions.extend(decision.model_actions)
            model_audit.extend(decision.model_audit)
        else:
            pending_target = zero.copy()
            pending_constraints = ExecutionConstraints()

        append_state(timestamp, equity, actual_weights, pending_target)

    result = BacktestResult(
        equity=pd.Series(equity_values, index=index, name="equity", dtype=float),
        weights=pd.DataFrame(weight_rows, index=index, columns=symbols, dtype=float),
        trades=pd.DataFrame(trades_ledger, columns=TRADE_COLUMNS),
        funding=pd.DataFrame(funding_ledger, columns=FUNDING_COLUMNS),
        universe=pd.DataFrame(universe_ledger, columns=UNIVERSE_COLUMNS),
        cash=pd.Series(cash_values, index=index, name="cash", dtype=float),
        quantities=pd.DataFrame(quantity_rows, index=index, columns=symbols, dtype=float),
        target_weights=pd.DataFrame(target_rows, index=index, columns=symbols, dtype=float),
        rejected_orders=pd.DataFrame(rejected_orders, columns=REJECTED_ORDER_COLUMNS),
        model_actions=pd.DataFrame(model_actions, columns=MODEL_ACTION_COLUMNS),
        model_audit=pd.DataFrame(model_audit, columns=MODEL_AUDIT_COLUMNS),
        event_audit=pd.DataFrame(event_audit, columns=EVENT_AUDIT_COLUMNS),
        account_events=pd.DataFrame(account_events, columns=ACCOUNT_EVENT_COLUMNS),
        status=status,
        bankrupt=bankrupt,
        termination_reason=termination_reason,
        termination_timestamp=termination_timestamp,
        pnl=pd.DataFrame(columns=PNL_COLUMNS),
        symbol_pnl=pd.DataFrame(0.0, index=index, columns=symbols),
        market_returns=pd.DataFrame(index=index, columns=symbols, dtype=float),
        metadata={
            "initial_equity": float(initial_equity),
            "strategy": "mean_reversion_momentum",
            "strategy_variant": resolved_options.variant.value,
            "model_filter_enabled": model_filter_enabled,
        },
    )
    aligned_market_data = MarketData(
        open=frames["open"],
        high=frames["high"],
        low=frames["low"],
        close=frames["close"],
        quote_volume=frames["quote_volume"],
        funding_rate=frames["funding_rate"],
    )
    return attach_result_audit(
        result,
        aligned_market_data,
        initial_equity=initial_equity,
    )


def _normalized_market_data(
    market_data: MarketData,
) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex, pd.Index]:
    close = market_data.close
    if (
        not isinstance(close, pd.DataFrame)
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.tz is None
        or close.index.has_duplicates
        or not close.index.is_monotonic_increasing
        or close.columns.has_duplicates
        or close.empty
    ):
        raise ValueError("close must have a non-empty, ordered UTC-aware rectangular index")

    index = close.index.tz_convert("UTC")
    symbols = pd.Index(close.columns.astype(str), dtype="object")
    raw_frames = {
        "open": market_data.open,
        "high": market_data.high,
        "low": market_data.low,
        "close": market_data.close,
        "quote_volume": market_data.quote_volume,
        "funding_rate": market_data.funding_rate,
    }
    frames: dict[str, pd.DataFrame] = {}
    for name, frame in raw_frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{name} must be a DataFrame")
        normalized = frame.copy()
        if not isinstance(normalized.index, pd.DatetimeIndex) or normalized.index.tz is None:
            raise ValueError(f"{name} must use a timezone-aware DatetimeIndex")
        normalized.index = normalized.index.tz_convert("UTC")
        frames[name] = normalized.reindex(index=index, columns=close.columns)
        frames[name].columns = symbols
    return frames, index, symbols


def _rebuild_universe(
    timestamp: pd.Timestamp,
    visible_close: pd.DataFrame,
    visible_volume: pd.DataFrame,
    symbols: pd.Index,
    cfg: AppConfig,
) -> UniverseSnapshot:
    return rebuild_universe(
        timestamp,
        visible_close,
        visible_volume,
        symbols,
        cfg,
        reference_selector=select_reference_universe,
        diagnostics_builder=compute_candidate_diagnostics,
        trade_selector=select_trade_universe,
    )


def _precompute_signals(
    close: pd.DataFrame,
    funding_rate: pd.DataFrame,
    cfg: AppConfig,
    options: BacktestOptions,
) -> PrecomputedSignals:
    trend_builder = trend_scale if options.variant is StrategyVariant.MAIN else _unity_trend_scale
    stress_builder = (
        _unity_market_stress
        if options.variant is StrategyVariant.MEAN_REVERSION_WITHOUT_TREND_FILTER
        else market_stress
    )
    return precompute_signals(
        close,
        funding_rate,
        cfg,
        trend_builder=trend_builder,
        stress_builder=stress_builder,
    )


def _target_at_close(
    *,
    intent_builder: object | None = None,
    **kwargs: object,
) -> DecisionOutcome:
    return target_at_close(
        **kwargs,
        intent_builder=(update_position_intents if intent_builder is None else intent_builder),
        weight_builder=build_target_weights,
        action_applier=apply_event_actions,
    )


def _unity_trend_scale(close: pd.DataFrame, cfg: object) -> pd.DataFrame:
    del cfg
    return pd.DataFrame(
        {f"{symbol}_{side}": 1.0 for symbol in close.columns for side in ("long", "short")},
        index=close.index,
    )


def _unity_market_stress(close: pd.DataFrame, cfg: object) -> pd.Series:
    del cfg
    return pd.Series(1.0, index=close.index, name="market_stress")
