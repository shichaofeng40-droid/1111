from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd

from crypto_mr.config import AppConfig
from crypto_mr.portfolio import (
    apply_event_actions,
    build_target_weights,
    update_position_intents,
)
from crypto_mr.signals import market_stress, trend_scale
from crypto_mr.types import UniverseSnapshot


TRADING_HOURS_PER_YEAR = 24 * 365
MODEL_ACTION_COLUMNS = (
    "timestamp",
    "symbol",
    "action",
    "event_type",
    "severity",
    "confidence",
    "valid_until",
    "reason",
)
EVENT_AUDIT_COLUMNS = ("timestamp", "published_at", "status", "reason")


class ModelService(Protocol):
    def evaluate(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> Sequence[Any]: ...


@dataclass(frozen=True)
class PrecomputedSignals:
    annualized_vol: pd.DataFrame
    long_scale: pd.DataFrame
    short_scale: pd.DataFrame
    funding_bps: pd.DataFrame
    jump_blocked: pd.DataFrame
    stress: pd.Series


@dataclass(frozen=True)
class DecisionOutcome:
    target_weights: pd.Series
    model_actions: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class EventSchedule:
    batches: dict[pd.Timestamp, tuple[dict[str, object], ...]]
    audit: dict[pd.Timestamp, tuple[dict[str, object], ...]]


def precompute_signals(
    close: pd.DataFrame,
    funding_rate: pd.DataFrame,
    cfg: AppConfig,
    *,
    trend_builder: Callable[..., pd.DataFrame] = trend_scale,
    stress_builder: Callable[..., pd.Series] = market_stress,
) -> PrecomputedSignals:
    symbols = close.columns
    valid_close = close.where(np.isfinite(close) & (close > 0.0))
    returns = np.log(valid_close).diff()
    annualized_vol = returns.rolling(
        cfg.signal.scale_hours,
        min_periods=cfg.signal.scale_hours,
    ).std(ddof=1) * np.sqrt(TRADING_HOURS_PER_YEAR)
    trend = trend_builder(close, cfg.signal)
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
    return PrecomputedSignals(
        annualized_vol=annualized_vol,
        long_scale=long_scale,
        short_scale=short_scale,
        funding_bps=funding_bps,
        jump_blocked=jump_blocked,
        stress=stress_builder(close, cfg.signal),
    )


def target_at_close(
    *,
    timestamp: pd.Timestamp,
    offset: int,
    symbols: pd.Index,
    z_table: pd.DataFrame,
    precomputed: PrecomputedSignals,
    actual_weights: pd.Series,
    current_sides: Mapping[str, str],
    holding_hours: pd.Series,
    universe: UniverseSnapshot,
    cfg: AppConfig,
    event_batch: list[dict[str, object]],
    model_service: ModelService | None,
    intent_builder: Callable[..., dict[str, str]] = update_position_intents,
    weight_builder: Callable[..., pd.Series] = build_target_weights,
    action_applier: Callable[..., pd.Series] = apply_event_actions,
) -> DecisionOutcome:
    z = z_table.iloc[offset].reindex(symbols)
    long_scale = precomputed.long_scale.iloc[offset].reindex(symbols)
    short_scale = precomputed.short_scale.iloc[offset].reindex(symbols)
    stress = float(precomputed.stress.iloc[offset])
    annualized_vol = precomputed.annualized_vol.iloc[offset].reindex(symbols)
    funding_bps = precomputed.funding_bps.iloc[offset].reindex(symbols)
    jump_blocked = precomputed.jump_blocked.iloc[offset].reindex(symbols)

    intents = intent_builder(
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
        targets = weight_builder(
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

    actions, action_rows = model_actions(event_batch, intents, timestamp, model_service)
    if actions:
        targets = action_applier(
            targets,
            actions,
            max_net_exposure=cfg.risk.max_net_exposure,
        )
    numeric = pd.to_numeric(targets.reindex(symbols), errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric).all():
        numeric = pd.Series(0.0, index=symbols, dtype=float)
    return DecisionOutcome(
        target_weights=numeric.astype(float),
        model_actions=tuple(action_rows),
    )


def prepare_event_schedule(
    events: Mapping[object, list[dict[str, object]]] | list[dict[str, object]] | None,
    index: pd.DatetimeIndex,
) -> EventSchedule:
    batches: dict[pd.Timestamp, list[dict[str, object]]] = {}
    audit: dict[pd.Timestamp, list[dict[str, object]]] = {}
    if not events:
        return EventSchedule(batches={}, audit={})

    if isinstance(events, Mapping):
        for key, raw_batch in events.items():
            timestamp = _aware_utc_timestamp(key)
            if timestamp is None or timestamp not in index or not isinstance(raw_batch, list):
                continue
            for event in raw_batch:
                accepted, row = _validate_event(event, timestamp)
                audit.setdefault(timestamp, []).append(row)
                if accepted is not None:
                    batches.setdefault(timestamp, []).append(accepted)
    else:
        first = pd.Timestamp(index[0])
        last = pd.Timestamp(index[-1])
        for event in events:
            published, reason = _event_published_at(event)
            if reason is not None:
                audit.setdefault(first, []).append(_event_row(first, published, "rejected", reason))
                continue
            assert published is not None
            timestamp = max(first, published.ceil("h"))
            if timestamp > last:
                audit.setdefault(last, []).append(
                    _event_row(last, published, "rejected", "published_after_as_of")
                )
                continue
            accepted, row = _validate_event(event, timestamp)
            audit.setdefault(timestamp, []).append(row)
            if accepted is not None:
                batches.setdefault(timestamp, []).append(accepted)

    return EventSchedule(
        batches={key: tuple(value) for key, value in batches.items()},
        audit={key: tuple(value) for key, value in audit.items()},
    )


def model_actions(
    events: list[dict[str, object]],
    intents: Mapping[str, str],
    timestamp: pd.Timestamp,
    model_service: ModelService | None,
) -> tuple[dict[str, str], list[dict[str, object]]]:
    if not events or model_service is None:
        return {}, []
    candidates = {symbol: side for symbol, side in intents.items() if side != "flat"}
    try:
        evaluated = model_service.evaluate(events, candidates, timestamp.to_pydatetime())
    except (TypeError, ValueError, RuntimeError, TimeoutError):
        return {}, []

    actions: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    valid_actions = {"neutral", "reduce_long", "reduce_short", "block_new"}
    for item in evaluated:
        symbol = getattr(item, "symbol", None)
        action = getattr(item, "action", None)
        if not isinstance(symbol, str) or action not in valid_actions:
            continue
        actions[symbol] = str(action)
        rows.append(
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "action": str(action),
                "event_type": getattr(item, "event_type", None),
                "severity": getattr(item, "severity", None),
                "confidence": getattr(item, "confidence", None),
                "valid_until": getattr(item, "valid_until", None),
                "reason": getattr(item, "reason", None),
            }
        )
    return actions, rows


def _validate_event(
    event: object,
    timestamp: pd.Timestamp,
) -> tuple[dict[str, object] | None, dict[str, object]]:
    published, reason = _event_published_at(event)
    if reason is None and published is not None and published > timestamp:
        reason = "published_after_as_of"
    if reason is not None:
        return None, _event_row(timestamp, published, "rejected", reason)
    assert isinstance(event, dict)
    return event, _event_row(timestamp, published, "accepted", "")


def _event_published_at(event: object) -> tuple[pd.Timestamp | None, str | None]:
    if not isinstance(event, dict):
        return None, "invalid_event"
    if "published_at" not in event:
        return None, "missing_published_at"
    try:
        published = pd.Timestamp(event["published_at"])
    except (TypeError, ValueError):
        return None, "invalid_published_at"
    if pd.isna(published):
        return None, "invalid_published_at"
    if published.tzinfo is None:
        return published, "naive_published_at"
    return published.tz_convert("UTC"), None


def _aware_utc_timestamp(value: object) -> pd.Timestamp | None:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        return None
    return timestamp.tz_convert("UTC")


def _event_row(
    timestamp: pd.Timestamp,
    published: pd.Timestamp | None,
    status: str,
    reason: str,
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "published_at": published if published is not None else pd.NaT,
        "status": status,
        "reason": reason,
    }
