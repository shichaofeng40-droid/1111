import numpy as np
import pandas as pd

from crypto_mr.config import SignalConfig
from crypto_mr.signals import market_factor, market_stress, residual_zscore, trend_scale


def price_frame(hours: int = 900) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    market = np.exp(np.arange(hours) * 0.0002)
    frame = pd.DataFrame(
        {
            "BTCUSDT": 100 * market,
            "ETHUSDT": 50 * market,
            "XRPUSDT": 2 * market,
            "DOGEUSDT": 1 * market,
            "LINKUSDT": 10 * market,
            "SUIUSDT": 3 * market,
        },
        index=index,
    )
    frame.loc[frame.index[-24]:, "DOGEUSDT"] *= np.linspace(1.0, 0.75, 24)
    return frame


def test_market_factor_is_cross_sectional_median_return() -> None:
    close = price_frame()
    factor = market_factor(close, tuple(close.columns))
    expected = np.log(close).diff().median(axis=1)
    pd.testing.assert_series_equal(factor, expected, check_names=False)


def test_negative_residual_produces_negative_zscore() -> None:
    close = price_frame()
    z = residual_zscore(close, tuple(close.columns), SignalConfig())
    assert z.iloc[-1]["DOGEUSDT"] < -1.5


def test_uptrend_reduces_short_scale() -> None:
    close = price_frame()
    close["BTCUSDT"] *= np.exp(np.arange(len(close)) * 0.001)
    scale = trend_scale(close, SignalConfig())
    assert scale.iloc[-1]["BTCUSDT_short"] in {0.0, 0.5}
    assert scale.iloc[-1]["BTCUSDT_long"] == 1.0


def test_market_stress_reduces_exposure_for_aligned_btc_eth_extremes() -> None:
    close = price_frame()
    trend = np.exp(np.arange(len(close)) * 0.001)
    close[["BTCUSDT", "ETHUSDT"]] = close[["BTCUSDT", "ETHUSDT"]].mul(
        trend, axis=0
    )

    stress = market_stress(close, SignalConfig())

    assert stress.iloc[-1] == 0.5


def test_invalid_reference_prices_produce_nan_factor_and_signal() -> None:
    close = price_frame()
    close.loc[close.index[-1], "ETHUSDT"] = 0.0

    factor = market_factor(close, ("BTCUSDT", "ETHUSDT"))
    z = residual_zscore(close, ("BTCUSDT", "ETHUSDT"), SignalConfig())

    assert pd.isna(factor.iloc[-1])
    assert z.iloc[-1].isna().all()


def test_zero_market_variance_produces_nan_zscores() -> None:
    close = pd.DataFrame(
        {"BTCUSDT": 100.0, "ETHUSDT": 50.0, "DOGEUSDT": 1.0},
        index=pd.date_range("2026-01-01", periods=900, freq="h", tz="UTC"),
    )

    z = residual_zscore(close, ("BTCUSDT", "ETHUSDT"), SignalConfig())

    assert z.isna().all().all()
