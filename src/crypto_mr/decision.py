from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_mr.config import AppConfig
from crypto_mr.execution import ExecutionConstraints
from crypto_mr.funding import MAX_FUNDING_OBSERVATION_GAP_HOURS
from crypto_mr.model_audit import ModelService, model_actions
from crypto_mr.portfolio import (
    apply_event_actions,
    build_target_weights,
    update_position_intents,
)
from crypto_mr.signals import market_stress, trend_scale
from crypto_mr.types import UniverseSnapshot


TRADING_HOURS_PER_YEAR = 24 * 365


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
    execution_constraints: ExecutionConstraints
    model_actions: tuple[dict[str, object], ...]
    model_audit: tuple[dict[str, object], ...]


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
    funding_bps = (
        funding_rate.apply(pd.to_numeric, errors="coerce")
        .ffill(limit=MAX_FUNDING_OBSERVATION_GAP_HOURS)
        .mul(10_000.0)
    )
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

    actions, action_rows, audit_rows = model_actions(
        event_batch,
        intents,
        timestamp,
        model_service,
    )
    if actions:
        targets = apply_model_risk_actions(
            targets,
            actions,
            actual_weights,
            max_net_exposure=cfg.risk.max_net_exposure,
            action_applier=action_applier,
        )
    numeric = pd.to_numeric(targets.reindex(symbols), errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric).all():
        numeric = pd.Series(0.0, index=symbols, dtype=float)
    return DecisionOutcome(
        target_weights=numeric.astype(float),
        execution_constraints=ExecutionConstraints(
            no_increase_symbols=frozenset(
                symbol for symbol, action in actions.items() if action == "block_new"
            )
        ),
        model_actions=tuple(action_rows),
        model_audit=tuple(audit_rows),
    )


def apply_model_risk_actions(
    targets: pd.Series,
    actions: Mapping[str, str],
    actual_weights: pd.Series,
    *,
    max_net_exposure: float,
    action_applier: Callable[..., pd.Series] = apply_event_actions,
) -> pd.Series:
    non_blocking = {symbol: action for symbol, action in actions.items() if action != "block_new"}
    adjusted = action_applier(
        targets,
        non_blocking,
        max_net_exposure=max_net_exposure,
    )
    current = pd.to_numeric(
        actual_weights.reindex(adjusted.index, fill_value=0.0),
        errors="coerce",
    ).fillna(0.0)
    for symbol, action in actions.items():
        if action != "block_new" or symbol not in adjusted.index:
            continue
        target = float(adjusted[symbol])
        existing = float(current[symbol])
        if existing > 1e-12 and target > 0.0:
            adjusted.loc[symbol] = min(target, existing)
        elif existing < -1e-12 and target < 0.0:
            adjusted.loc[symbol] = max(target, existing)
        else:
            adjusted.loc[symbol] = 0.0
    return action_applier(
        adjusted,
        {},
        max_net_exposure=max_net_exposure,
    )
