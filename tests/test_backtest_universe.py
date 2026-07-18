from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from crypto_mr.backtest_universe import liquidity_stats


def test_liquidity_uses_only_the_latest_thirty_complete_utc_days() -> None:
    as_of = pd.Timestamp("2026-03-02T00:00:00Z")
    index = pd.date_range(
        as_of - timedelta(days=60),
        as_of + timedelta(hours=12),
        freq="h",
        inclusive="left",
    )
    close = pd.DataFrame({"BTCUSDT": 100.0}, index=index)
    volume = pd.DataFrame({"BTCUSDT": 1_000_000_000.0}, index=index)
    recent_start = as_of.normalize() - timedelta(days=30)
    volume.loc[recent_start : as_of - timedelta(hours=1), "BTCUSDT"] = 1_000.0
    volume.loc[as_of:, "BTCUSDT"] = 9_000_000_000_000.0

    stats = liquidity_stats(close, volume, as_of=as_of)

    assert stats.loc["BTCUSDT", "listing_days"] == 60.0
    assert stats.loc["BTCUSDT", "median_quote_volume"] == pytest.approx(24_000.0)
    assert stats.loc["BTCUSDT", "p10_quote_volume"] == pytest.approx(24_000.0)
    assert stats.loc["BTCUSDT", "missing_rate"] == 0.0


def test_liquidity_is_conservative_when_thirty_complete_days_are_unavailable() -> None:
    as_of = pd.Timestamp("2026-03-02T00:00:00Z")
    index = pd.date_range(
        as_of - timedelta(days=29),
        as_of,
        freq="h",
        inclusive="left",
    )
    close = pd.DataFrame({"BTCUSDT": 100.0}, index=index)
    volume = pd.DataFrame({"BTCUSDT": 1_000_000_000.0}, index=index)

    stats = liquidity_stats(close, volume, as_of=as_of)

    assert stats.loc["BTCUSDT", "listing_days"] == 29.0
    assert np.isnan(stats.loc["BTCUSDT", "median_quote_volume"])
    assert np.isnan(stats.loc["BTCUSDT", "p10_quote_volume"])
    assert stats.loc["BTCUSDT", "missing_rate"] == pytest.approx(1.0 / 30.0)
