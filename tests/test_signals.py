import numpy as np
import pandas as pd

from crypto_mr.config import SignalConfig
from crypto_mr.signals import (
    market_factor,
    market_stress,
    residual_returns,
    residual_zscore,
    trend_direction_score,
    trend_scale,
)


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
    frame.loc[frame.index[-24] :, "DOGEUSDT"] *= np.linspace(1.0, 0.75, 24)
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


def test_trend_direction_score_maps_up_to_long_and_down_to_short() -> None:
    cfg = SignalConfig(fast_ma_hours=2, slow_ma_hours=4)
    index = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    close = pd.DataFrame(
        {
            "UPUSDT": np.arange(100.0, 108.0),
            "DOWNUSDT": np.arange(108.0, 100.0, -1.0),
            "INVALIDUSDT": [100.0] * 7 + [np.nan],
        },
        index=index,
    )

    score = trend_direction_score(close, cfg)

    assert score.loc[index[-1], "UPUSDT"] < 0.0
    assert score.loc[index[-1], "DOWNUSDT"] > 0.0
    assert pd.isna(score.loc[index[-1], "INVALIDUSDT"])
    assert score.iloc[:3].isna().all().all()


def test_market_stress_reduces_exposure_for_aligned_btc_eth_extremes() -> None:
    close = price_frame()
    trend = np.exp(np.arange(len(close)) * 0.001)
    close[["BTCUSDT", "ETHUSDT"]] = close[["BTCUSDT", "ETHUSDT"]].mul(trend, axis=0)

    stress = market_stress(close, SignalConfig())

    assert stress.iloc[-1] == 0.5


def test_invalid_reference_prices_produce_nan_factor_and_signal() -> None:
    close = price_frame()
    close.loc[close.index[-1], "ETHUSDT"] = 0.0

    factor = market_factor(close, ("BTCUSDT", "ETHUSDT"))
    z = residual_zscore(close, ("BTCUSDT", "ETHUSDT"), SignalConfig())

    assert pd.isna(factor.iloc[-1])
    assert z.iloc[-1].isna().all()


def test_infinite_close_produces_conservative_nan_signals() -> None:
    close = price_frame()
    close.loc[close.index[-1], "ETHUSDT"] = np.inf

    factor = market_factor(close, ("BTCUSDT", "ETHUSDT"))
    z = residual_zscore(close, ("BTCUSDT", "ETHUSDT"), SignalConfig())
    scale = trend_scale(close, SignalConfig())
    stress = market_stress(close, SignalConfig())

    assert pd.isna(factor.iloc[-1])
    assert z.iloc[-1].isna().all()
    assert scale.iloc[-1][["ETHUSDT_long", "ETHUSDT_short"]].isna().all()
    assert pd.isna(stress.iloc[-1])


def test_zero_market_variance_produces_nan_zscores() -> None:
    close = pd.DataFrame(
        {"BTCUSDT": 100.0, "ETHUSDT": 50.0, "DOGEUSDT": 1.0},
        index=pd.date_range("2026-01-01", periods=900, freq="h", tz="UTC"),
    )

    z = residual_zscore(close, ("BTCUSDT", "ETHUSDT"), SignalConfig())

    assert z.isna().all().all()


def test_residual_returns_use_known_beta_with_nonconstant_market_factor() -> None:
    factor_returns = np.array([-0.03, -0.01, 0.01, 0.03])
    idiosyncratic_returns = np.array([0.02, -0.02, -0.02, 0.02])
    index = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    close = pd.DataFrame(
        {
            "BTCUSDT": np.exp(np.r_[0.0, factor_returns].cumsum()),
            "ETHUSDT": np.exp(np.r_[0.0, factor_returns].cumsum()),
            "ALTUSDT": np.exp(np.r_[0.0, 2.0 * factor_returns + idiosyncratic_returns].cumsum()),
        },
        index=index,
    )

    residual = residual_returns(close, ("BTCUSDT", "ETHUSDT"), beta_hours=4)
    observed_beta = (np.log(close).diff().iloc[-1, 2] - residual.iloc[-1, 2]) / (factor_returns[-1])

    np.testing.assert_allclose(observed_beta, 2.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(residual.iloc[-1, 2], 0.02, rtol=0.0, atol=1e-12)


def test_trend_scale_propagates_invalid_current_and_required_history() -> None:
    cfg = SignalConfig(
        beta_hours=4,
        residual_hours=3,
        scale_hours=5,
        fast_ma_hours=4,
        slow_ma_hours=8,
    )
    close = price_frame(hours=30)[["BTCUSDT", "ETHUSDT"]]

    assert trend_scale(close.iloc[:7], cfg).iloc[-1].isna().all()

    for row, value in ((-1, np.nan), (-1, 0.0), (-5, np.nan)):
        invalid_close = close.copy()
        invalid_close.iloc[row, 0] = value
        scale = trend_scale(invalid_close, cfg)

        assert scale.iloc[-1][["BTCUSDT_long", "BTCUSDT_short"]].isna().all()


def test_market_stress_propagates_missing_and_invalid_required_data() -> None:
    cfg = SignalConfig(
        beta_hours=4,
        residual_hours=3,
        scale_hours=5,
        fast_ma_hours=4,
        slow_ma_hours=8,
    )
    close = price_frame(hours=30)[["BTCUSDT", "ETHUSDT"]]

    assert pd.isna(market_stress(close.iloc[:7], cfg).iloc[-1])
    assert market_stress(close.drop(columns="ETHUSDT"), cfg).isna().all()

    for row, value in ((-1, np.nan), (-1, 0.0), (-5, np.nan)):
        invalid_close = close.copy()
        invalid_close.iloc[row, 0] = value

        assert pd.isna(market_stress(invalid_close, cfg).iloc[-1])


def test_market_stress_is_one_for_complete_non_extreme_market() -> None:
    cfg = SignalConfig(
        beta_hours=4,
        residual_hours=3,
        scale_hours=5,
        fast_ma_hours=4,
        slow_ma_hours=8,
    )
    close = pd.DataFrame(
        {"BTCUSDT": 100.0, "ETHUSDT": 50.0},
        index=pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC"),
    )

    assert market_stress(close, cfg).iloc[-1] == 1.0


def test_signal_values_do_not_change_when_future_close_changes() -> None:
    cfg = SignalConfig(
        beta_hours=8,
        residual_hours=3,
        scale_hours=5,
        fast_ma_hours=4,
        slow_ma_hours=8,
    )
    hours = 30
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    factor_returns = np.resize(np.array([-0.02, -0.01, 0.01, 0.02]), hours - 1)
    alt_residuals = np.resize(np.array([0.01, -0.01, -0.01, 0.01]), hours - 1)
    factor_close = np.exp(np.r_[0.0, factor_returns].cumsum())
    close = pd.DataFrame(
        {
            "BTCUSDT": factor_close,
            "ETHUSDT": 2.0 * factor_close,
            "ALTUSDT": np.exp(np.r_[0.0, 1.5 * factor_returns + alt_residuals].cumsum()),
        },
        index=index,
    )
    cutoff = index[20]
    original = (
        market_factor(close, ("BTCUSDT", "ETHUSDT")),
        residual_zscore(close, ("BTCUSDT", "ETHUSDT"), cfg),
        trend_scale(close, cfg),
        market_stress(close, cfg),
    )
    changed = close.copy()
    changed.loc[index[21] :, :] *= np.exp(np.linspace(0.1, 0.9, hours - 21))[:, None]
    mutated = (
        market_factor(changed, ("BTCUSDT", "ETHUSDT")),
        residual_zscore(changed, ("BTCUSDT", "ETHUSDT"), cfg),
        trend_scale(changed, cfg),
        market_stress(changed, cfg),
    )

    pd.testing.assert_series_equal(original[0].loc[:cutoff], mutated[0].loc[:cutoff])
    pd.testing.assert_frame_equal(original[1].loc[:cutoff], mutated[1].loc[:cutoff])
    pd.testing.assert_frame_equal(original[2].loc[:cutoff], mutated[2].loc[:cutoff])
    pd.testing.assert_series_equal(original[3].loc[:cutoff], mutated[3].loc[:cutoff])
