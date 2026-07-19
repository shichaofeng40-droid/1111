from datetime import datetime

import numpy as np
import pandas as pd

from crypto_mr.config import UniverseConfig
from crypto_mr.types import UniverseSnapshot


HOURS_PER_DAY = 24
CORRELATION_HOURS = 30 * HOURS_PER_DAY
DIAGNOSTIC_HOURS = 60 * HOURS_PER_DAY
REVERSION_WINDOW_HOURS = 14 * HOURS_PER_DAY
VR_PERIODS = 24


def select_reference_universe(stats: pd.DataFrame, cfg: UniverseConfig) -> tuple[str, ...]:
    """Select the most liquid symbols with sufficient observable trading history."""
    required = {
        "listing_days",
        "median_quote_volume",
        "p10_quote_volume",
        "missing_rate",
    }
    if not required.issubset(stats.columns):
        return ()

    numeric = stats.loc[:, sorted(required)].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric).all(axis=1)
    eligible = stats.loc[
        valid
        & (numeric["listing_days"] >= cfg.listing_days)
        & (numeric["median_quote_volume"] >= cfg.median_daily_quote_volume)
        & (numeric["p10_quote_volume"] >= cfg.p10_daily_quote_volume)
        & (numeric["missing_rate"] <= cfg.max_missing_rate)
    ].copy()
    return tuple(
        eligible.assign(_symbol=eligible.index.astype(str))
        .sort_values(["median_quote_volume", "_symbol"], ascending=[False, True], kind="stable")
        .index[: cfg.reference_limit]
    )


def variance_ratio(values: pd.Series, q: int = VR_PERIODS) -> float:
    """Return the q-period variance ratio, or NaN when it cannot be estimated safely."""
    numeric = pd.to_numeric(values, errors="coerce")
    if q < 2 or len(numeric) < q + 1 or numeric.isna().any() or not np.isfinite(numeric).all():
        return float("nan")
    one_period_variance = numeric.var(ddof=1)
    if not np.isfinite(one_period_variance) or one_period_variance <= 0.0:
        return float("nan")
    aggregated = numeric.rolling(q).sum().dropna()
    q_period_variance = aggregated.var(ddof=1)
    if not np.isfinite(q_period_variance):
        return float("nan")
    return float(q_period_variance / (q * one_period_variance))


def compute_candidate_diagnostics(
    returns: pd.DataFrame,
    reference: tuple[str, ...],
    candidates: tuple[str, ...],
    as_of: datetime,
    liquidity_stats: pd.DataFrame,
    cfg: UniverseConfig,
) -> pd.DataFrame:
    """Compute candidate diagnostics from information observable at ``as_of``."""
    diagnostics = pd.DataFrame(
        index=pd.Index(candidates, dtype="object"),
        columns=[
            "market_correlation",
            "vr24",
            "reverting_window_share",
            "median_quote_volume",
            "liquid",
            "data_ok",
            "eligible",
        ],
        dtype="float64",
    )
    diagnostics["liquid"] = False
    diagnostics["data_ok"] = False
    diagnostics["eligible"] = False
    diagnostics.attrs["reference"] = tuple(reference)
    liquidity_required = {
        "listing_days",
        "median_quote_volume",
        "p10_quote_volume",
        "missing_rate",
    }
    if not liquidity_required.issubset(liquidity_stats.columns):
        return diagnostics

    stats = liquidity_stats.reindex(candidates).loc[:, sorted(liquidity_required)]
    numeric_stats = stats.apply(pd.to_numeric, errors="coerce")
    finite_stats = numeric_stats.apply(np.isfinite).all(axis=1)
    diagnostics["median_quote_volume"] = numeric_stats["median_quote_volume"]
    diagnostics["liquid"] = (
        finite_stats
        & (numeric_stats["listing_days"] >= cfg.listing_days)
        & (numeric_stats["median_quote_volume"] >= cfg.median_daily_quote_volume)
        & (numeric_stats["p10_quote_volume"] >= cfg.p10_daily_quote_volume)
    )
    quality_ok = finite_stats & (numeric_stats["missing_rate"] <= cfg.max_missing_rate)

    if not reference or not _has_required_return_columns(returns, reference, candidates):
        return diagnostics

    as_of_utc = pd.Timestamp(as_of)
    if as_of_utc.tzinfo is None or not isinstance(returns.index, pd.DatetimeIndex):
        return diagnostics
    as_of_utc = as_of_utc.tz_convert("UTC")
    if returns.index.tz is None:
        return diagnostics
    visible = returns.copy()
    visible.index = visible.index.tz_convert("UTC")
    visible = visible.sort_index()
    history = visible.loc[
        visible.index <= as_of_utc,
        list(dict.fromkeys((*reference, *candidates))),
    ].tail(DIAGNOSTIC_HOURS)
    if len(history) < DIAGNOSTIC_HOURS:
        return diagnostics

    market = history.loc[:, list(reference)].median(axis=1, skipna=False)
    if not _is_finite_nonconstant(market):
        return diagnostics

    for candidate in candidates:
        candidate_returns = history[candidate]
        if not _is_finite_nonconstant(candidate_returns):
            continue
        correlation_period = pd.concat(
            [market.tail(CORRELATION_HOURS), candidate_returns.tail(CORRELATION_HOURS)], axis=1
        )
        if correlation_period.isna().any().any():
            continue
        correlation = correlation_period.iloc[:, 0].corr(correlation_period.iloc[:, 1])
        residuals = _residuals(candidate_returns, market)
        if residuals is None:
            continue
        window_share = _reverting_window_share(residuals, cfg.max_vr24)
        vr24 = variance_ratio(residuals)
        if not all(np.isfinite(value) for value in (correlation, vr24, window_share)):
            continue
        diagnostics.loc[candidate, "market_correlation"] = correlation
        diagnostics.loc[candidate, "vr24"] = vr24
        diagnostics.loc[candidate, "reverting_window_share"] = window_share
        diagnostics.loc[candidate, "data_ok"] = bool(quality_ok.loc[candidate])
    diagnostics["eligible"] = eligible_mask(diagnostics, cfg)
    return diagnostics


def eligible_mask(diagnostics: pd.DataFrame, cfg: UniverseConfig) -> pd.Series:
    """Apply one conservative admission rule to every candidate symbol."""
    required = {
        "market_correlation",
        "vr24",
        "reverting_window_share",
        "liquid",
        "data_ok",
    }
    if not required.issubset(diagnostics.columns):
        return pd.Series(False, index=diagnostics.index, dtype=bool)

    metrics = diagnostics.loc[:, ["market_correlation", "vr24", "reverting_window_share"]].apply(
        pd.to_numeric, errors="coerce"
    )
    finite = metrics.apply(np.isfinite).all(axis=1)
    return (
        finite
        & (metrics["market_correlation"] >= cfg.min_market_correlation)
        & (metrics["vr24"] <= cfg.max_vr24)
        & (metrics["reverting_window_share"] >= cfg.min_reverting_window_share)
        & diagnostics["liquid"].eq(True)
        & diagnostics["data_ok"].eq(True)
    )


def select_trade_universe(
    timestamp: datetime,
    diagnostics: pd.DataFrame,
    cfg: UniverseConfig,
) -> UniverseSnapshot:
    """Select core symbols first, then eligible conditional and experimental symbols."""
    passed = set(diagnostics.index[eligible_mask(diagnostics, cfg)])
    reference = tuple(diagnostics.attrs.get("reference", tuple(diagnostics.index)))
    active = [symbol for symbol in cfg.core if symbol in passed]
    conditional = sorted(
        (symbol for symbol in cfg.conditional if symbol in passed),
        key=lambda symbol: _liquidity_sort_key(diagnostics, symbol),
        reverse=True,
    )
    for symbol in conditional:
        if len(active) >= cfg.max_active:
            break
        active.append(symbol)
    if cfg.experimental_enabled:
        for symbol in cfg.experimental:
            if symbol in passed and len(active) < cfg.max_active:
                active.append(symbol)
    active = active[: cfg.max_active]
    return UniverseSnapshot(
        timestamp=timestamp,
        reference=reference,
        active=tuple(active),
        allow_new_entries=(
            len(active) >= cfg.min_active and len(reference) >= cfg.reference_minimum
        ),
    )


def _has_required_return_columns(
    returns: pd.DataFrame, reference: tuple[str, ...], candidates: tuple[str, ...]
) -> bool:
    return isinstance(returns, pd.DataFrame) and set((*reference, *candidates)).issubset(
        returns.columns
    )


def _is_finite_nonconstant(values: pd.Series) -> bool:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.notna().all() and np.isfinite(numeric).all() and numeric.var(ddof=1) > 0.0


def _residuals(candidate: pd.Series, market: pd.Series) -> pd.Series | None:
    market_variance = market.var(ddof=1)
    if not np.isfinite(market_variance) or market_variance <= 0.0:
        return None
    beta = candidate.cov(market) / market_variance
    residuals = candidate - beta * market
    if not _is_finite_nonconstant(residuals):
        return None
    return residuals


def _reverting_window_share(residuals: pd.Series, threshold: float) -> float:
    if len(residuals) < REVERSION_WINDOW_HOURS:
        return float("nan")
    ratios = [
        variance_ratio(residuals.iloc[start : start + REVERSION_WINDOW_HOURS])
        for start in range(len(residuals) - REVERSION_WINDOW_HOURS + 1)
    ]
    valid = [ratio for ratio in ratios if np.isfinite(ratio)]
    if not valid:
        return float("nan")
    return float(np.mean(np.asarray(valid) <= threshold))


def _liquidity_sort_key(diagnostics: pd.DataFrame, symbol: str) -> float:
    value = pd.to_numeric(diagnostics.loc[symbol, "median_quote_volume"], errors="coerce")
    return float(value) if np.isfinite(value) else float("-inf")
