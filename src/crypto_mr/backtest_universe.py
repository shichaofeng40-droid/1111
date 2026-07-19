from collections.abc import Callable
from datetime import timedelta

import numpy as np
import pandas as pd

from crypto_mr.config import AppConfig, UniverseConfig
from crypto_mr.types import UniverseSnapshot
from crypto_mr.universe import (
    compute_candidate_diagnostics,
    select_reference_universe,
    select_trade_universe,
)


UNIVERSE_COLUMNS = (
    "timestamp",
    "snapshot_timestamp",
    "reference",
    "active",
    "allow_new_entries",
    "data_healthy",
    "rebuilt",
)
LIQUIDITY_LOOKBACK_DAYS = 30

ReferenceSelector = Callable[[pd.DataFrame, UniverseConfig], tuple[str, ...]]
DiagnosticsBuilder = Callable[..., pd.DataFrame]
TradeUniverseSelector = Callable[
    [object, pd.DataFrame, UniverseConfig],
    UniverseSnapshot,
]


def empty_snapshot(timestamp: pd.Timestamp) -> UniverseSnapshot:
    return UniverseSnapshot(
        timestamp=timestamp.to_pydatetime(),
        reference=(),
        active=(),
        allow_new_entries=False,
    )


def validate_initial_snapshot(
    snapshot: UniverseSnapshot,
    first_timestamp: pd.Timestamp,
) -> UniverseSnapshot:
    try:
        timestamp = pd.Timestamp(snapshot.timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError("universe_snapshot timestamp is invalid") from exc
    if timestamp.tzinfo is None:
        raise ValueError("universe_snapshot timestamp must be timezone-aware")
    timestamp = timestamp.tz_convert("UTC")
    if timestamp > first_timestamp:
        raise ValueError("universe_snapshot timestamp cannot be after the backtest start")
    return UniverseSnapshot(
        timestamp=timestamp.to_pydatetime(),
        reference=snapshot.reference,
        active=snapshot.active,
        allow_new_entries=snapshot.allow_new_entries,
    )


def is_weekly_rebuild(timestamp: pd.Timestamp) -> bool:
    return timestamp.weekday() == 0 and timestamp.hour == 0


def liquidity_stats(
    close: pd.DataFrame,
    quote_volume: pd.DataFrame,
    *,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    timestamp = _aware_utc_timestamp(as_of)
    normalized_close = _utc_frame(close, "close")
    normalized_volume = _utc_frame(quote_volume, "quote_volume").reindex(
        columns=normalized_close.columns
    )
    visible_close = normalized_close.loc[normalized_close.index < timestamp]
    window_end = timestamp.normalize()
    window_start = window_end - timedelta(days=LIQUIDITY_LOOKBACK_DAYS)
    expected_hours = pd.date_range(
        window_start,
        window_end,
        freq="h",
        inclusive="left",
    )
    window_close = normalized_close.reindex(
        index=expected_hours,
        columns=normalized_close.columns,
    )
    window_volume = normalized_volume.reindex(
        index=expected_hours,
        columns=normalized_close.columns,
    )

    rows: dict[str, dict[str, float]] = {}
    for symbol in normalized_close.columns:
        all_valid_close = _valid_prices(visible_close[symbol]).notna()
        observed = visible_close.index[all_valid_close]
        listing_days = (
            float((observed[-1].normalize() - observed[0].normalize()).days + 1)
            if len(observed)
            else float("nan")
        )
        recent_valid_close = _valid_prices(window_close[symbol]).notna()
        volume = pd.to_numeric(window_volume[symbol], errors="coerce").where(
            lambda values: np.isfinite(values) & (values >= 0.0)
        )
        daily_volume = volume.resample("1D").sum(min_count=24)
        complete_volume = (
            len(daily_volume) == LIQUIDITY_LOOKBACK_DAYS and daily_volume.notna().all()
        )
        rows[str(symbol)] = {
            "listing_days": listing_days,
            "median_quote_volume": (
                float(daily_volume.median()) if complete_volume else float("nan")
            ),
            "p10_quote_volume": (
                float(daily_volume.quantile(0.10)) if complete_volume else float("nan")
            ),
            "missing_rate": float(1.0 - recent_valid_close.mean()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def rebuild_universe(
    timestamp: pd.Timestamp,
    visible_close: pd.DataFrame,
    visible_volume: pd.DataFrame,
    symbols: pd.Index,
    cfg: AppConfig,
    *,
    reference_selector: ReferenceSelector = select_reference_universe,
    diagnostics_builder: DiagnosticsBuilder = compute_candidate_diagnostics,
    trade_selector: TradeUniverseSelector = select_trade_universe,
) -> UniverseSnapshot:
    try:
        stats = liquidity_stats(visible_close, visible_volume, as_of=timestamp)
        reference_stats = stats.reindex(cfg.universe.reference_candidates)
        reference = reference_selector(reference_stats, cfg.universe)
        configured = (*cfg.universe.core, *cfg.universe.conditional, *cfg.universe.experimental)
        candidates = tuple(symbol for symbol in configured if symbol in symbols)
        valid_close = visible_close.where(np.isfinite(visible_close) & (visible_close > 0.0))
        returns = np.log(valid_close).diff()
        diagnostics = diagnostics_builder(
            returns=returns,
            reference=reference,
            candidates=candidates,
            as_of=timestamp.to_pydatetime(),
            liquidity_stats=stats,
            cfg=cfg.universe,
        )
        return trade_selector(timestamp.to_pydatetime(), diagnostics, cfg.universe)
    except (KeyError, TypeError, ValueError, FloatingPointError):
        return empty_snapshot(timestamp)


def bar_is_healthy(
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


def universe_row(
    timestamp: pd.Timestamp,
    snapshot: UniverseSnapshot,
    *,
    healthy: bool,
    rebuilt: bool,
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "snapshot_timestamp": pd.Timestamp(snapshot.timestamp),
        "reference": snapshot.reference,
        "active": snapshot.active,
        "allow_new_entries": snapshot.allow_new_entries and healthy,
        "data_healthy": healthy,
        "rebuilt": rebuilt,
    }


def _valid_prices(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(np.isfinite(numeric) & (numeric > 0.0))


def _aware_utc_timestamp(value: object) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("as_of must be a valid timezone-aware timestamp") from exc
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("as_of must be a valid timezone-aware timestamp")
    return timestamp.tz_convert("UTC")


def _utc_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must use a timezone-aware DatetimeIndex")
    if (
        frame.index.tz is None
        or frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError(f"{name} must use an ordered timezone-aware DatetimeIndex")
    normalized = frame.copy()
    normalized.index = normalized.index.tz_convert("UTC")
    return normalized
