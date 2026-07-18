from collections.abc import Callable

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


def is_weekly_rebuild(timestamp: pd.Timestamp) -> bool:
    return timestamp.weekday() == 0 and timestamp.hour == 0


def liquidity_stats(close: pd.DataFrame, quote_volume: pd.DataFrame) -> pd.DataFrame:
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
            "missing_rate": float(1.0 - valid_close.mean()) if len(valid_close) else float("nan"),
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
        stats = liquidity_stats(visible_close, visible_volume)
        reference = reference_selector(stats, cfg.universe)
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
