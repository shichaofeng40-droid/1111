from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd

from crypto_mr.config import AppConfig, CostConfig
from crypto_mr.portfolio import (
    apply_event_actions,
    build_target_weights,
    update_position_intents,
)
from crypto_mr.signals import market_stress, residual_zscore, trend_scale
from crypto_mr.types import BacktestResult, MarketData, Trade, UniverseSnapshot
from crypto_mr.universe import (
    compute_candidate_diagnostics,
    select_reference_universe,
    select_trade_universe,
)


TRADING_HOURS_PER_YEAR = 24 * 365
TRADE_COLUMNS = (
    "timestamp",
    "symbol",
    "quantity",
    "execution_price",
    "fee",
    "slippage",
)
FUNDING_COLUMNS = ("timestamp", "symbol", "rate", "weight", "cashflow")
UNIVERSE_COLUMNS = (
    "timestamp",
    "snapshot_timestamp",
    "reference",
    "active",
    "allow_new_entries",
    "data_healthy",
    "rebuilt",
)


class ModelService(Protocol):
    def evaluate(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> Sequence[Any]: ...


@dataclass(frozen=True)
class _PrecomputedSignals:
    annualized_vol: pd.DataFrame
    long_scale: pd.DataFrame
    short_scale: pd.DataFrame
    funding_bps: pd.DataFrame
    jump_blocked: pd.DataFrame
    stress: pd.Series


def execute_rebalance(
    timestamp: pd.Timestamp,
    current_quantities: pd.Series,
    target_weights: pd.Series,
    equity: float,
    next_open: pd.Series,
    costs: CostConfig,
) -> tuple[pd.Series, list[Trade]]:
    """Execute target weights at the supplied open with adverse slippage."""
    symbols = target_weights.index
    quantities = current_quantities.reindex(symbols, fill_value=0.0).astype(float).copy()
    trades: list[Trade] = []
    slip = costs.slippage_bps / 10_000.0
    fee_rate = costs.taker_bps / 10_000.0

    for symbol, target_weight in target_weights.items():
        raw_price = float(next_open.get(symbol, np.nan))
        target = float(target_weight)
        if (
            not np.isfinite(raw_price)
            or raw_price <= 0.0
            or not np.isfinite(target)
            or not np.isfinite(equity)
            or equity <= 0.0
        ):
            continue
        current_notional = quantities[symbol] * raw_price
        target_notional = target * equity
        delta_notional = target_notional - current_notional
        if abs(delta_notional) < 1e-10:
            continue
        execution_price = raw_price * (1.0 + slip if delta_notional > 0.0 else 1.0 - slip)
        quantity_delta = -quantities[symbol] if target == 0.0 else delta_notional / execution_price
        executed_notional = abs(quantity_delta * execution_price)
        trades.append(
            Trade(
                timestamp=timestamp.to_pydatetime(),
                symbol=str(symbol),
                quantity=quantity_delta,
                execution_price=execution_price,
                fee=executed_notional * fee_rate,
                slippage=abs(quantity_delta) * abs(execution_price - raw_price),
            )
        )
        quantities[symbol] += quantity_delta
    return quantities, trades


def funding_cashflow(weights: pd.Series, equity: float, rates: pd.Series) -> float:
    """Return settlement cashflow; positive rates are paid by longs."""
    aligned = pd.to_numeric(rates.reindex(weights.index), errors="coerce").fillna(0.0)
    numeric_weights = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    return float(-(numeric_weights * aligned).sum() * equity)


def run_backtest(
    market_data: MarketData,
    cfg: AppConfig,
    initial_equity: float = 10_000.0,
    *,
    events: Mapping[object, list[dict[str, object]]] | list[dict[str, object]] | None = None,
    model_service: ModelService | None = None,
    universe_snapshot: UniverseSnapshot | None = None,
) -> BacktestResult:
    """Run the hourly, next-open backtest without using future observations."""
    frames, index, symbols = _normalized_market_data(market_data)
    if not np.isfinite(initial_equity) or initial_equity <= 0.0:
        raise ValueError("initial_equity must be finite and positive")

    cash = float(initial_equity)
    quantities = pd.Series(0.0, index=symbols, dtype=float)
    pending_target: pd.Series | None = None
    snapshot = universe_snapshot or _empty_snapshot(index[0])
    holding_hours = pd.Series(0.0, index=symbols, dtype=float)
    previous_sides = {symbol: "flat" for symbol in symbols}
    last_marks = pd.Series(np.nan, index=symbols, dtype=float)
    precomputed = _precompute_signals(
        frames["close"],
        frames["funding_rate"],
        cfg,
    )
    z_cache: dict[tuple[str, ...], pd.DataFrame] = {}

    equity_values: list[float] = []
    weight_rows: list[pd.Series] = []
    trade_rows: list[dict[str, object]] = []
    funding_rows: list[dict[str, object]] = []
    universe_rows: list[dict[str, object]] = []

    for offset, timestamp in enumerate(index):
        open_prices = _valid_prices(frames["open"].iloc[offset])
        open_marks = open_prices.fillna(last_marks)
        open_equity = _marked_equity(cash, quantities, open_marks)

        if pending_target is not None and np.isfinite(open_equity) and open_equity > 0.0:
            quantities, trades = execute_rebalance(
                timestamp=timestamp,
                current_quantities=quantities,
                target_weights=pending_target,
                equity=open_equity,
                next_open=open_prices,
                costs=cfg.costs,
            )
            for trade in trades:
                cash -= trade.quantity * trade.execution_price + trade.fee
                trade_rows.append(
                    {
                        "timestamp": pd.Timestamp(trade.timestamp),
                        "symbol": trade.symbol,
                        "quantity": trade.quantity,
                        "execution_price": trade.execution_price,
                        "fee": trade.fee,
                        "slippage": trade.slippage,
                    }
                )

        close_prices = _valid_prices(frames["close"].iloc[offset])
        close_marks = close_prices.fillna(open_marks).fillna(last_marks)
        position_values = quantities * close_marks.fillna(0.0)
        equity_before_funding = float(cash + position_values.sum())
        settlement_rates = pd.to_numeric(
            frames["funding_rate"].iloc[offset],
            errors="coerce",
        )
        actual_rates = settlement_rates[settlement_rates.notna() & np.isfinite(settlement_rates)]
        funding_total = _book_funding(
            timestamp,
            position_values,
            equity_before_funding,
            actual_rates,
            funding_rows,
        )
        cash += funding_total
        equity = equity_before_funding + funding_total
        actual_weights = _weights_from_values(position_values, equity, symbols)

        current_sides = _position_sides(quantities)
        holding_hours = _advance_holding_hours(
            holding_hours,
            previous_sides,
            current_sides,
        )
        previous_sides = current_sides

        rebuilt = universe_snapshot is None and _is_weekly_rebuild(timestamp)
        visible_close = frames["close"].iloc[: offset + 1]
        visible_volume = frames["quote_volume"].iloc[: offset + 1]
        if rebuilt:
            snapshot = _rebuild_universe(
                timestamp,
                visible_close,
                visible_volume,
                symbols,
                cfg,
            )
        healthy = _bar_is_healthy(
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
        universe_rows.append(
            {
                "timestamp": timestamp,
                "snapshot_timestamp": pd.Timestamp(effective_snapshot.timestamp),
                "reference": effective_snapshot.reference,
                "active": effective_snapshot.active,
                "allow_new_entries": effective_snapshot.allow_new_entries,
                "data_healthy": healthy,
                "rebuilt": rebuilt,
            }
        )

        if effective_snapshot.active and healthy and np.isfinite(equity) and equity > 0.0:
            reference = effective_snapshot.reference
            if reference not in z_cache:
                z_cache[reference] = residual_zscore(
                    frames["close"],
                    reference,
                    cfg.signal,
                )
            pending_target = _target_at_close(
                timestamp=timestamp,
                offset=offset,
                symbols=symbols,
                z_table=z_cache[reference],
                precomputed=precomputed,
                actual_weights=actual_weights,
                current_sides=current_sides,
                holding_hours=holding_hours,
                universe=effective_snapshot,
                cfg=cfg,
                event_batch=_events_at(events, timestamp),
                model_service=model_service,
            )
        else:
            pending_target = pd.Series(0.0, index=symbols, dtype=float)

        equity_values.append(equity)
        weight_rows.append(actual_weights.rename(timestamp))
        last_marks = close_marks

    return BacktestResult(
        equity=pd.Series(equity_values, index=index, name="equity", dtype=float),
        weights=pd.DataFrame(weight_rows, index=index, columns=symbols, dtype=float),
        trades=pd.DataFrame(trade_rows, columns=TRADE_COLUMNS),
        funding=pd.DataFrame(funding_rows, columns=FUNDING_COLUMNS),
        universe=pd.DataFrame(universe_rows, columns=UNIVERSE_COLUMNS),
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


def _empty_snapshot(timestamp: pd.Timestamp) -> UniverseSnapshot:
    return UniverseSnapshot(
        timestamp=timestamp.to_pydatetime(),
        reference=(),
        active=(),
        allow_new_entries=False,
    )


def _valid_prices(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(np.isfinite(numeric) & (numeric > 0.0))


def _marked_equity(cash: float, quantities: pd.Series, marks: pd.Series) -> float:
    if quantities.ne(0.0).any() and marks[quantities.ne(0.0)].isna().any():
        return float("nan")
    return float(cash + (quantities * marks.fillna(0.0)).sum())


def _book_funding(
    timestamp: pd.Timestamp,
    position_values: pd.Series,
    equity: float,
    rates: pd.Series,
    ledger: list[dict[str, object]],
) -> float:
    if rates.empty:
        return 0.0
    cashflows = -(position_values.reindex(rates.index).fillna(0.0) * rates)
    weights = (
        position_values.reindex(rates.index).fillna(0.0) / equity
        if np.isfinite(equity) and equity != 0.0
        else pd.Series(0.0, index=rates.index)
    )
    for symbol in rates.index:
        ledger.append(
            {
                "timestamp": timestamp,
                "symbol": str(symbol),
                "rate": float(rates[symbol]),
                "weight": float(weights[symbol]),
                "cashflow": float(cashflows[symbol]),
            }
        )
    if np.isfinite(equity) and equity != 0.0:
        return funding_cashflow(weights, equity, rates)
    return float(cashflows.sum())


def _weights_from_values(
    position_values: pd.Series,
    equity: float,
    symbols: pd.Index,
) -> pd.Series:
    if not np.isfinite(equity) or equity <= 0.0:
        return pd.Series(0.0, index=symbols, dtype=float)
    return position_values.reindex(symbols, fill_value=0.0).div(equity).astype(float)


def _position_sides(quantities: pd.Series) -> dict[str, str]:
    return {
        str(symbol): "long" if value > 1e-12 else "short" if value < -1e-12 else "flat"
        for symbol, value in quantities.items()
    }


def _advance_holding_hours(
    holding_hours: pd.Series,
    previous_sides: Mapping[str, str],
    current_sides: Mapping[str, str],
) -> pd.Series:
    advanced = pd.Series(0.0, index=holding_hours.index, dtype=float)
    for symbol in advanced.index:
        side = current_sides.get(str(symbol), "flat")
        if side == "flat":
            continue
        advanced[symbol] = (
            holding_hours[symbol] + 1.0 if previous_sides.get(str(symbol), "flat") == side else 1.0
        )
    return advanced


def _is_weekly_rebuild(timestamp: pd.Timestamp) -> bool:
    return timestamp.weekday() == 0 and timestamp.hour == 0


def _liquidity_stats(close: pd.DataFrame, quote_volume: pd.DataFrame) -> pd.DataFrame:
    rows: dict[str, dict[str, float]] = {}
    for symbol in close.columns:
        valid_close = _valid_prices(close[symbol]).notna()
        observed = close.index[valid_close]
        listing_days = (
            float((observed[-1].normalize() - observed[0].normalize()).days + 1)
            if len(observed)
            else float("nan")
        )
        volume = pd.to_numeric(quote_volume[symbol], errors="coerce").where(
            lambda values: np.isfinite(values) & (values >= 0.0)
        )
        daily_volume = volume.resample("1D").sum(min_count=1).dropna()
        rows[str(symbol)] = {
            "listing_days": listing_days,
            "median_quote_volume": float(daily_volume.median()),
            "p10_quote_volume": float(daily_volume.quantile(0.10)),
            "missing_rate": float(1.0 - valid_close.mean()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _rebuild_universe(
    timestamp: pd.Timestamp,
    visible_close: pd.DataFrame,
    visible_volume: pd.DataFrame,
    symbols: pd.Index,
    cfg: AppConfig,
) -> UniverseSnapshot:
    try:
        stats = _liquidity_stats(visible_close, visible_volume)
        reference = select_reference_universe(stats, cfg.universe)
        configured = (*cfg.universe.core, *cfg.universe.conditional, *cfg.universe.experimental)
        candidates = tuple(symbol for symbol in configured if symbol in symbols)
        valid_close = visible_close.where(np.isfinite(visible_close) & (visible_close > 0.0))
        returns = np.log(valid_close).diff()
        diagnostics = compute_candidate_diagnostics(
            returns=returns,
            reference=reference,
            candidates=candidates,
            as_of=timestamp.to_pydatetime(),
            liquidity_stats=stats,
            cfg=cfg.universe,
        )
        return select_trade_universe(timestamp.to_pydatetime(), diagnostics, cfg.universe)
    except (KeyError, TypeError, ValueError, FloatingPointError):
        return _empty_snapshot(timestamp)


def _bar_is_healthy(
    open_prices: pd.Series,
    close_prices: pd.Series,
    quote_volume: pd.Series,
    universe: UniverseSnapshot,
) -> bool:
    required = tuple(dict.fromkeys((*universe.reference, *universe.active)))
    if not required:
        return False
    open_numeric = pd.to_numeric(open_prices.reindex(required), errors="coerce")
    close_numeric = pd.to_numeric(close_prices.reindex(required), errors="coerce")
    volume_numeric = pd.to_numeric(quote_volume.reindex(required), errors="coerce")
    return bool(
        np.isfinite(open_numeric).all()
        and np.isfinite(close_numeric).all()
        and np.isfinite(volume_numeric).all()
        and (open_numeric > 0.0).all()
        and (close_numeric > 0.0).all()
        and (volume_numeric >= 0.0).all()
    )


def _precompute_signals(
    close: pd.DataFrame,
    funding_rate: pd.DataFrame,
    cfg: AppConfig,
) -> _PrecomputedSignals:
    symbols = close.columns
    valid_close = close.where(np.isfinite(close) & (close > 0.0))
    returns = np.log(valid_close).diff()
    annualized_vol = returns.rolling(
        cfg.signal.scale_hours, min_periods=cfg.signal.scale_hours
    ).std(ddof=1) * np.sqrt(TRADING_HOURS_PER_YEAR)
    trend = trend_scale(close, cfg.signal)
    long_scale = pd.DataFrame(
        {
            symbol: trend.get(f"{symbol}_long", pd.Series(np.nan, index=close.index))
            for symbol in symbols
        },
        index=close.index,
    )
    short_scale = pd.DataFrame(
        {
            symbol: trend.get(f"{symbol}_short", pd.Series(np.nan, index=close.index))
            for symbol in symbols
        },
        index=close.index,
    )
    funding_bps = funding_rate.apply(pd.to_numeric, errors="coerce").ffill() * 10_000.0
    trailing_vol = (
        returns.rolling(
            cfg.signal.scale_hours,
            min_periods=cfg.signal.scale_hours,
        )
        .std(ddof=1)
        .shift(1)
    )
    jumps = returns.abs().gt(cfg.risk.jump_sigma * trailing_vol)
    jump_blocked = (
        jumps.rolling(cfg.risk.jump_block_hours, min_periods=1).max().fillna(False).astype(bool)
    )
    return _PrecomputedSignals(
        annualized_vol=annualized_vol,
        long_scale=long_scale,
        short_scale=short_scale,
        funding_bps=funding_bps,
        jump_blocked=jump_blocked,
        stress=market_stress(close, cfg.signal),
    )


def _target_at_close(
    *,
    timestamp: pd.Timestamp,
    offset: int,
    symbols: pd.Index,
    z_table: pd.DataFrame,
    precomputed: _PrecomputedSignals,
    actual_weights: pd.Series,
    current_sides: Mapping[str, str],
    holding_hours: pd.Series,
    universe: UniverseSnapshot,
    cfg: AppConfig,
    event_batch: list[dict[str, object]],
    model_service: ModelService | None,
) -> pd.Series:
    z = z_table.iloc[offset].reindex(symbols)
    long_scale = precomputed.long_scale.iloc[offset].reindex(symbols)
    short_scale = precomputed.short_scale.iloc[offset].reindex(symbols)
    stress = float(precomputed.stress.iloc[offset])
    annualized_vol = precomputed.annualized_vol.iloc[offset].reindex(symbols)
    funding_bps = precomputed.funding_bps.iloc[offset].reindex(symbols)
    jump_blocked = precomputed.jump_blocked.iloc[offset].reindex(symbols)

    intents = update_position_intents(
        z,
        current_sides,
        holding_hours,
        cfg,
        universe=universe,
    )
    intent_z = pd.Series(0.0, index=symbols, dtype=float, name=timestamp)
    for symbol, side in intents.items():
        signal = pd.to_numeric(pd.Series([z.get(symbol, np.nan)]), errors="coerce").iloc[0]
        if not np.isfinite(signal):
            continue
        if side == "long":
            intent_z[symbol] = min(float(signal), -cfg.signal.entry_z)
        elif side == "short":
            intent_z[symbol] = max(float(signal), cfg.signal.entry_z)

    if universe.allow_new_entries:
        targets = build_target_weights(
            z=intent_z,
            annualized_vol=annualized_vol,
            long_scale=long_scale,
            short_scale=short_scale,
            funding_bps=funding_bps,
            jump_blocked=jump_blocked,
            universe=universe,
            cfg=cfg,
        )
    else:
        targets = actual_weights.reindex(symbols, fill_value=0.0).copy()

    for symbol in symbols:
        side = intents.get(str(symbol), "flat")
        if (
            side == "flat"
            or (side == "long" and targets[symbol] < 0.0)
            or (side == "short" and targets[symbol] > 0.0)
        ):
            targets[symbol] = 0.0

    if not np.isfinite(stress):
        targets.loc[:] = 0.0
    else:
        targets *= min(max(stress, 0.0), 1.0)

    actions = _model_actions(event_batch, intents, timestamp, model_service)
    if actions:
        targets = apply_event_actions(
            targets,
            actions,
            max_net_exposure=cfg.risk.max_net_exposure,
        )
    numeric = pd.to_numeric(targets.reindex(symbols), errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric).all():
        return pd.Series(0.0, index=symbols, dtype=float)
    return numeric.astype(float)


def _events_at(
    events: Mapping[object, list[dict[str, object]]] | list[dict[str, object]] | None,
    timestamp: pd.Timestamp,
) -> list[dict[str, object]]:
    if not events:
        return []
    if isinstance(events, Mapping):
        for key in (timestamp, timestamp.to_pydatetime(), timestamp.isoformat()):
            batch = events.get(key)
            if batch:
                return list(batch)
        return []

    batch: list[dict[str, object]] = []
    for event in events:
        if not isinstance(event, dict) or "published_at" not in event:
            continue
        published = pd.to_datetime(event["published_at"], utc=True, errors="coerce")
        if pd.notna(published) and pd.Timestamp(published).floor("h") == timestamp:
            batch.append(event)
    return batch


def _model_actions(
    events: list[dict[str, object]],
    intents: Mapping[str, str],
    timestamp: pd.Timestamp,
    model_service: ModelService | None,
) -> dict[str, str]:
    if not events or model_service is None:
        return {}
    candidates = {symbol: side for symbol, side in intents.items() if side != "flat"}
    try:
        actions = model_service.evaluate(events, candidates, timestamp.to_pydatetime())
    except (TypeError, ValueError, RuntimeError, TimeoutError):
        return {}
    return {
        str(action.symbol): str(action.action)
        for action in actions
        if hasattr(action, "symbol") and hasattr(action, "action")
    }
