from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from crypto_mr.config import AppConfig
from crypto_mr.types import UniverseSnapshot


MEME_CLUSTER = frozenset({"DOGEUSDT", "PEPEUSDT", "1000PEPEUSDT"})
VALID_SIDES = frozenset({"flat", "long", "short"})


def _finite_float(value: object) -> float | None:
    if isinstance(value, (bool, np.bool_, pd.Series, np.ndarray, list, tuple)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _series_value(series: pd.Series, symbol: str) -> object:
    if not isinstance(series, pd.Series) or series.index.has_duplicates:
        return None
    return series.get(symbol)


def _zero_weights(z: pd.Series) -> pd.Series:
    if not isinstance(z, pd.Series):
        return pd.Series(dtype=float)
    return pd.Series(0.0, index=z.index, dtype=float)


def _candidate_modifier(
    symbol: str,
    direction: str,
    annualized_vol: pd.Series,
    long_scale: pd.Series,
    short_scale: pd.Series,
    funding_bps: pd.Series,
    jump_blocked: pd.Series,
    cfg: AppConfig,
) -> tuple[float, float] | None:
    vol = _finite_float(_series_value(annualized_vol, symbol))
    funding = _finite_float(_series_value(funding_bps, symbol))
    scale_series = long_scale if direction == "long" else short_scale
    scale = _finite_float(_series_value(scale_series, symbol))
    jump = _series_value(jump_blocked, symbol)
    if (
        vol is None
        or vol <= 0.0
        or funding is None
        or scale is None
        or not 0.0 < scale <= 1.0
        or not isinstance(jump, (bool, np.bool_))
        or bool(jump)
    ):
        return None

    paying_funding = funding if direction == "long" else -funding
    if paying_funding > cfg.costs.funding_block_bps:
        return None
    funding_scale = 0.5 if paying_funding > cfg.costs.funding_reduce_bps else 1.0
    inverse_vol = 1.0 / vol
    if not np.isfinite(inverse_vol):
        return None
    return inverse_vol, scale * funding_scale


def _select_side(
    z: pd.Series,
    direction: str,
    annualized_vol: pd.Series,
    long_scale: pd.Series,
    short_scale: pd.Series,
    funding_bps: pd.Series,
    jump_blocked: pd.Series,
    cfg: AppConfig,
) -> tuple[pd.Series, pd.Series]:
    threshold = cfg.signal.entry_z
    if direction == "long":
        ordered = z[z <= -threshold].sort_values().head(cfg.risk.max_positions_per_side)
    else:
        ordered = (
            z[z >= threshold].sort_values(ascending=False).head(cfg.risk.max_positions_per_side)
        )

    raw: dict[str, float] = {}
    modifiers: dict[str, float] = {}
    for symbol in ordered.index:
        candidate = _candidate_modifier(
            symbol,
            direction,
            annualized_vol,
            long_scale,
            short_scale,
            funding_bps,
            jump_blocked,
            cfg,
        )
        if candidate is None:
            continue
        raw[symbol], modifiers[symbol] = candidate
    return pd.Series(raw, dtype=float), pd.Series(modifiers, dtype=float)


def _side_weights(
    raw: pd.Series,
    modifiers: pd.Series,
    cfg: AppConfig,
) -> pd.Series:
    raw_total = float(raw.sum())
    if raw.empty or not np.isfinite(raw_total) or raw_total <= 0.0:
        return pd.Series(dtype=float)
    side_capacity = min(
        cfg.risk.max_gross_exposure / 2.0,
        cfg.risk.max_positions_per_side * cfg.risk.max_symbol_weight,
    )
    normalized = side_capacity * raw / raw_total
    return (normalized * modifiers).clip(upper=cfg.risk.max_symbol_weight)


def _cap_meme_cluster(weights: pd.Series, cluster_limit: float) -> pd.Series:
    capped = weights.copy()
    for direction in (1.0, -1.0):
        symbols = [
            symbol
            for symbol in MEME_CLUSTER.intersection(capped.index)
            if direction * capped[symbol] > 0.0
        ]
        if len(symbols) < 2:
            continue
        total = float(capped[symbols].abs().sum())
        if total > cluster_limit:
            capped.loc[symbols] *= cluster_limit / total
    return capped


def rebalance_neutral(weights: pd.Series, max_net_exposure: float) -> pd.Series:
    """Shrink the heavier side until the book is dollar neutral."""
    balanced = _finite_weights(weights)
    long_total = float(balanced[balanced > 0.0].sum())
    short_total = float(-balanced[balanced < 0.0].sum())
    if long_total > short_total and long_total > 0.0:
        balanced.loc[balanced > 0.0] *= short_total / long_total
    elif short_total > long_total and short_total > 0.0:
        balanced.loc[balanced < 0.0] *= long_total / short_total
    return balanced


def build_target_weights(
    z: pd.Series,
    annualized_vol: pd.Series,
    long_scale: pd.Series,
    short_scale: pd.Series,
    funding_bps: pd.Series,
    jump_blocked: pd.Series,
    universe: UniverseSnapshot,
    cfg: AppConfig,
) -> pd.Series:
    weights = _zero_weights(z)
    if (
        weights.empty
        or weights.index.has_duplicates
        or not universe.allow_new_entries
        or len(set(universe.active)) != len(universe.active)
    ):
        return weights

    active = z.reindex(universe.active)
    active = pd.to_numeric(active, errors="coerce").where(lambda values: np.isfinite(values))
    longs, long_modifiers = _select_side(
        active,
        "long",
        annualized_vol,
        long_scale,
        short_scale,
        funding_bps,
        jump_blocked,
        cfg,
    )
    shorts, short_modifiers = _select_side(
        active,
        "short",
        annualized_vol,
        long_scale,
        short_scale,
        funding_bps,
        jump_blocked,
        cfg,
    )
    if (
        len(longs) < cfg.risk.min_positions_per_side
        or len(shorts) < cfg.risk.min_positions_per_side
    ):
        return weights

    long_weights = _side_weights(longs, long_modifiers, cfg)
    short_weights = _side_weights(shorts, short_modifiers, cfg)
    if (long_weights > 0.0).sum() < cfg.risk.min_positions_per_side or (
        short_weights > 0.0
    ).sum() < cfg.risk.min_positions_per_side:
        return weights

    weights.loc[long_weights.index] = long_weights
    weights.loc[short_weights.index] = -short_weights
    weights = _cap_meme_cluster(weights, cfg.risk.meme_cluster_weight)
    return rebalance_neutral(weights, cfg.risk.max_net_exposure)


def update_position_intents(
    z: pd.Series,
    current_sides: Mapping[str, str],
    holding_hours: pd.Series,
    cfg: AppConfig,
    universe: UniverseSnapshot | None = None,
) -> dict[str, str]:
    """Return desired sides, processing exits before any fresh entry."""
    known_sides = current_sides if isinstance(current_sides, Mapping) else {}
    active = set(universe.active) if universe is not None else set(z.index)
    symbols = set(known_sides).union(active)
    intents: dict[str, str] = {}
    for symbol in symbols:
        current = known_sides.get(symbol, "flat")
        if current not in VALID_SIDES:
            intents[symbol] = "flat"
            continue
        side = current
        signal = _finite_float(_series_value(z, symbol))
        if side in {"long", "short"}:
            hours = _finite_float(_series_value(holding_hours, symbol))
            should_exit = (
                symbol not in active
                or signal is None
                or hours is None
                or hours < 0.0
                or hours >= cfg.signal.max_holding_hours
                or (side == "long" and signal >= -cfg.signal.exit_z)
                or (side == "short" and signal <= cfg.signal.exit_z)
            )
            intents[symbol] = "flat" if should_exit else side
            continue

        if universe is None or not universe.allow_new_entries or symbol not in active:
            intents[symbol] = "flat"
        elif signal is not None and signal <= -cfg.signal.entry_z:
            intents[symbol] = "long"
        elif signal is not None and signal >= cfg.signal.entry_z:
            intents[symbol] = "short"
        else:
            intents[symbol] = "flat"
    return intents


def update_trend_intents(
    score: pd.Series,
    current_sides: Mapping[str, str],
    holding_hours: pd.Series,
    cfg: AppConfig,
    universe: UniverseSnapshot | None = None,
) -> dict[str, str]:
    """Trade the fast/slow direction and exit when it crosses zero."""
    known_sides = current_sides if isinstance(current_sides, Mapping) else {}
    active = set(universe.active) if universe is not None else set(score.index)
    symbols = set(known_sides).union(active)
    intents: dict[str, str] = {}
    for symbol in symbols:
        current = known_sides.get(symbol, "flat")
        signal = _finite_float(_series_value(score, symbol))
        if current not in VALID_SIDES:
            intents[symbol] = "flat"
            continue
        if current in {"long", "short"}:
            hours = _finite_float(_series_value(holding_hours, symbol))
            should_exit = (
                symbol not in active
                or signal is None
                or hours is None
                or hours < 0.0
                or hours >= cfg.signal.max_holding_hours
                or (current == "long" and signal >= 0.0)
                or (current == "short" and signal <= 0.0)
            )
            intents[symbol] = "flat" if should_exit else current
            continue

        if universe is None or not universe.allow_new_entries or symbol not in active:
            intents[symbol] = "flat"
        elif signal is not None and signal < 0.0:
            intents[symbol] = "long"
        elif signal is not None and signal > 0.0:
            intents[symbol] = "short"
        else:
            intents[symbol] = "flat"
    return intents


def _finite_weights(weights: pd.Series) -> pd.Series:
    if not isinstance(weights, pd.Series):
        return pd.Series(dtype=float)
    zeroed = pd.Series(0.0, index=weights.index, dtype=float)
    if weights.index.has_duplicates:
        return zeroed
    numeric = pd.to_numeric(weights, errors="coerce")
    try:
        values = numeric.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return zeroed
    if not np.isfinite(values).all():
        return zeroed
    return numeric.astype(float)


def _limit_net_exposure(weights: pd.Series, max_net_exposure: float) -> pd.Series:
    """Reduce only the heavier side until the absolute net exposure is capped."""
    limited = _finite_weights(weights)
    exposure_limit = _finite_float(max_net_exposure)
    if exposure_limit is None or exposure_limit < 0.0:
        return pd.Series(0.0, index=limited.index, dtype=float)

    long_total = float(limited[limited > 0.0].sum())
    short_total = float(-limited[limited < 0.0].sum())
    if long_total - short_total > exposure_limit and long_total > 0.0:
        limited.loc[limited > 0.0] *= (short_total + exposure_limit) / long_total
    elif short_total - long_total > exposure_limit and short_total > 0.0:
        limited.loc[limited < 0.0] *= (long_total + exposure_limit) / short_total
    return limited


def apply_event_actions(
    weights: pd.Series,
    actions: Mapping[str, Any],
    max_net_exposure: float = 0.10,
) -> pd.Series:
    """Apply validated risk reductions without changing direction or increasing risk."""
    if isinstance(weights, pd.Series) and weights.index.has_duplicates:
        unique_index = weights.index[~weights.index.duplicated(keep="first")]
        return pd.Series(0.0, index=unique_index, dtype=float)

    adjusted = _finite_weights(weights)
    if not isinstance(actions, Mapping):
        return _limit_net_exposure(adjusted, max_net_exposure)
    for symbol, action in actions.items():
        if not isinstance(symbol, str) or not symbol or symbol not in adjusted.index:
            continue
        if not isinstance(action, str):
            continue
        if action == "reduce_long" and adjusted[symbol] > 0.0:
            adjusted.loc[symbol] *= 0.5
        elif action == "reduce_short" and adjusted[symbol] < 0.0:
            adjusted.loc[symbol] *= 0.5
        elif action == "block_new":
            adjusted.loc[symbol] = 0.0
    return _limit_net_exposure(adjusted, max_net_exposure)
