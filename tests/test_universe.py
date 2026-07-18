from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mr.config import load_config
from crypto_mr.universe import (
    compute_candidate_diagnostics,
    eligible_mask,
    select_reference_universe,
    select_trade_universe,
    variance_ratio,
)


def _config():
    return load_config(Path("configs/research.yaml")).universe


def _liquidity_stats(symbols: tuple[str, ...], **overrides: float) -> pd.DataFrame:
    values = {
        "listing_days": 300,
        "median_quote_volume": 90e6,
        "p10_quote_volume": 30e6,
        "missing_rate": 0.0,
    }
    values.update(overrides)
    return pd.DataFrame(
        {key: [value] * len(symbols) for key, value in values.items()}, index=symbols
    )


def _passing_diagnostics(symbols: tuple[str, ...]) -> pd.DataFrame:
    diagnostics = pd.DataFrame(
        {
            "market_correlation": [0.9] * len(symbols),
            "vr24": [0.5] * len(symbols),
            "reverting_window_share": [0.9] * len(symbols),
            "median_quote_volume": list(range(len(symbols), 0, -1)),
            "liquid": [True] * len(symbols),
            "data_ok": [True] * len(symbols),
        },
        index=symbols,
    )
    diagnostics.attrs["reference"] = tuple(f"REF{index}" for index in range(8))
    return diagnostics


def test_reference_pool_uses_visible_listing_liquidity_and_quality() -> None:
    cfg = _config()
    stats = pd.DataFrame(
        {
            "listing_days": [300, 300, 300, 300, 300, 300],
            "median_quote_volume": [90e6, 80e6, 70e6, 70e6, 70e6, np.nan],
            "p10_quote_volume": [40e6, 30e6, 30e6, 10e6, 30e6, 30e6],
            "missing_rate": [0.0, 0.0, 0.0, 0.0, 0.01, 0.0],
        },
        index=["BTCUSDT", "ETHUSDT", "LOWUSDT", "THINUSDT", "GAPPYUSDT", "NANUSDT"],
    )

    assert select_reference_universe(stats, cfg) == ("BTCUSDT", "ETHUSDT", "LOWUSDT")


def test_reference_pool_is_limited_by_descending_liquidity() -> None:
    cfg = _config()
    stats = pd.DataFrame(
        {
            "listing_days": [cfg.listing_days] * 16,
            "median_quote_volume": [50e6 + value for value in range(16)],
            "p10_quote_volume": [20e6] * 16,
            "missing_rate": [0.0] * 16,
        },
        index=[f"ASSET{value:02}USDT" for value in range(16)],
    )
    assert select_reference_universe(stats, cfg) == tuple(
        f"ASSET{value:02}USDT" for value in range(15, 0, -1)
    )


def test_variance_ratio_rejects_nan_and_zero_variance() -> None:
    assert np.isnan(variance_ratio(pd.Series([1.0, 1.0, 1.0]), q=2))
    assert np.isnan(variance_ratio(pd.Series([1.0, np.nan, 2.0, 3.0]), q=2))


def test_conditionals_fill_failed_core_up_to_seven() -> None:
    cfg = _config()
    symbols = (*cfg.core, *cfg.conditional)
    diagnostics = _passing_diagnostics(symbols)
    diagnostics.loc[["SUIUSDT", "LTCUSDT"], "data_ok"] = False
    diagnostics.loc["SOLUSDT", "median_quote_volume"] = 11
    diagnostics.loc["BNBUSDT", "median_quote_volume"] = 10

    snapshot = select_trade_universe(datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg)

    assert snapshot.active == (
        "BTCUSDT",
        "ETHUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "LINKUSDT",
        "SOLUSDT",
        "BNBUSDT",
    )
    assert snapshot.allow_new_entries is True


def test_experimental_symbol_uses_same_eligibility_and_respects_limit(tmp_path: Path) -> None:
    config_path = tmp_path / "research.yaml"
    raw = Path("configs/research.yaml").read_text(encoding="utf-8")
    config_path.write_text(
        raw.replace("experimental_enabled: false", "experimental_enabled: true"), encoding="utf-8"
    )
    cfg = load_config(config_path).universe
    symbols = (*cfg.core, *cfg.conditional, *cfg.experimental)
    diagnostics = _passing_diagnostics(symbols)
    diagnostics.loc[["SUIUSDT", "LTCUSDT", "BNBUSDT"], "data_ok"] = False
    diagnostics.loc["SOLUSDT", "median_quote_volume"] = 11
    diagnostics.loc["1000PEPEUSDT", "median_quote_volume"] = 100

    snapshot = select_trade_universe(datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg)

    assert snapshot.active == (
        "BTCUSDT",
        "ETHUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "LINKUSDT",
        "SOLUSDT",
        "1000PEPEUSDT",
    )
    assert len(snapshot.active) == cfg.max_active


def test_fewer_than_six_or_eight_reference_symbols_disables_new_entries() -> None:
    cfg = _config()
    diagnostics = _passing_diagnostics(cfg.core[:5])
    diagnostics.attrs["reference"] = tuple(f"REF{index}" for index in range(8))

    active_too_small = select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    )

    diagnostics.attrs["reference"] = tuple(f"REF{index}" for index in range(7))
    reference_too_small = select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    )

    assert len(active_too_small.active) == 5
    assert active_too_small.allow_new_entries is False
    assert reference_too_small.allow_new_entries is False


def test_candidate_diagnostics_require_complete_history_and_nonzero_variance() -> None:
    cfg = _config()
    index = pd.date_range("2026-01-01", periods=60 * 24, freq="h", tz="UTC")
    market = pd.Series(np.linspace(-0.01, 0.01, len(index)), index=index)
    returns = pd.DataFrame(
        {
            "BTCUSDT": market,
            "ETHUSDT": market * 0.9,
            "XRPUSDT": market * 0.8,
            "DOGEUSDT": market * 0.7,
            "LINKUSDT": market * 0.6,
            "SUIUSDT": market * 0.5,
            "LTCUSDT": market * 0.4,
            "SOLUSDT": market * 0.3,
            "BNBUSDT": market * 0.2,
            "1000PEPEUSDT": market * 0.1,
            "SHORTUSDT": market.iloc[:-1].reindex(index),
            "FLATUSDT": 0.0,
            "NANUSDT": market.where(market.index != index[-1]),
        }
    )

    diagnostics = compute_candidate_diagnostics(
        returns,
        tuple(cfg.core),
        ("SOLUSDT", "BNBUSDT", "1000PEPEUSDT", "SHORTUSDT", "FLATUSDT", "NANUSDT"),
        index[-1].to_pydatetime(),
        _liquidity_stats(
            ("SOLUSDT", "BNBUSDT", "1000PEPEUSDT", "SHORTUSDT", "FLATUSDT", "NANUSDT")
        ),
        cfg,
    )

    assert diagnostics.loc[["SHORTUSDT", "FLATUSDT", "NANUSDT"], "eligible"].eq(False).all()
    assert (
        diagnostics.loc[["SHORTUSDT", "FLATUSDT", "NANUSDT"], ["market_correlation", "vr24"]]
        .isna()
        .all()
        .all()
    )


def test_candidate_diagnostics_calculates_unified_eligibility() -> None:
    cfg = _config()
    index = pd.date_range("2026-01-01", periods=60 * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    market = pd.Series(rng.normal(0.0, 0.01, len(index)), index=index)
    mean_reverting_residual = np.tile([0.001, -0.001], len(index) // 2)
    returns = pd.DataFrame(
        {
            "BTCUSDT": market,
            "ETHUSDT": market + mean_reverting_residual,
            "XRPUSDT": market + mean_reverting_residual,
            "DOGEUSDT": market + mean_reverting_residual,
            "LINKUSDT": market + mean_reverting_residual,
            "SUIUSDT": market + mean_reverting_residual,
            "LTCUSDT": market + mean_reverting_residual,
            "SOLUSDT": market - mean_reverting_residual,
        }
    )

    diagnostics = compute_candidate_diagnostics(
        returns,
        tuple(cfg.core),
        ("SOLUSDT",),
        index[-1].to_pydatetime(),
        _liquidity_stats(("SOLUSDT",)),
        cfg,
    )

    assert diagnostics.loc["SOLUSDT", "data_ok"]
    assert diagnostics.loc["SOLUSDT", "liquid"]
    assert diagnostics.loc["SOLUSDT", "market_correlation"] >= cfg.min_market_correlation
    assert diagnostics.loc["SOLUSDT", "vr24"] <= cfg.max_vr24
    assert diagnostics.loc["SOLUSDT", "reverting_window_share"] >= cfg.min_reverting_window_share
    assert diagnostics.loc["SOLUSDT", "eligible"]


def test_candidate_diagnostics_are_invariant_to_returns_after_as_of() -> None:
    cfg = _config()
    as_of = pd.Timestamp("2026-03-01 23:00", tz="UTC")
    history_index = pd.date_range(end=as_of, periods=60 * 24, freq="h")
    rng = np.random.default_rng(7)
    market = pd.Series(rng.normal(0.0, 0.01, len(history_index)), index=history_index)
    residual = np.tile([0.001, -0.001], len(history_index) // 2)
    returns = pd.DataFrame({symbol: market for symbol in cfg.core})
    returns["SOLUSDT"] = market + residual
    future_index = pd.date_range(as_of + pd.Timedelta(1, unit="h"), periods=48, freq="h")
    future = pd.DataFrame(1_000_000.0, index=future_index, columns=returns.columns)
    stats = _liquidity_stats(("SOLUSDT",))

    before = compute_candidate_diagnostics(
        returns, tuple(cfg.core), ("SOLUSDT",), as_of.to_pydatetime(), stats, cfg
    )
    after = compute_candidate_diagnostics(
        pd.concat([returns, future]),
        tuple(cfg.core),
        ("SOLUSDT",),
        as_of.to_pydatetime(),
        stats,
        cfg,
    )

    assert before.loc["SOLUSDT", "data_ok"]
    pd.testing.assert_frame_equal(before, after)


def test_candidate_liquidity_and_quality_use_reference_thresholds() -> None:
    cfg = _config()
    index = pd.date_range("2026-01-01", periods=60 * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(11)
    market = pd.Series(rng.normal(0.0, 0.01, len(index)), index=index)
    residual = np.tile([0.001, -0.001], len(index) // 2)
    candidates = ("SOLUSDT", "BNBUSDT", "1000PEPEUSDT")
    returns = pd.DataFrame({symbol: market for symbol in cfg.core})
    for candidate in candidates:
        returns[candidate] = market + residual
    stats = _liquidity_stats(candidates)
    stats.loc["BNBUSDT", "median_quote_volume"] = cfg.median_daily_quote_volume - 1
    stats.loc["1000PEPEUSDT", "missing_rate"] = cfg.max_missing_rate + 0.001

    diagnostics = compute_candidate_diagnostics(
        returns, tuple(cfg.core), candidates, index[-1].to_pydatetime(), stats, cfg
    )

    assert diagnostics.loc["SOLUSDT", "median_quote_volume"] == 90e6
    assert diagnostics.loc["SOLUSDT", ["liquid", "data_ok", "eligible"]].all()
    assert not diagnostics.loc["BNBUSDT", "liquid"]
    assert not diagnostics.loc["BNBUSDT", "eligible"]
    assert not diagnostics.loc["1000PEPEUSDT", "data_ok"]
    assert not diagnostics.loc["1000PEPEUSDT", "eligible"]


def test_external_eligible_cannot_bypass_configured_diagnostics() -> None:
    cfg = _config()
    diagnostics = pd.DataFrame(
        {"eligible": [True], "median_quote_volume": [100e6]},
        index=["SOLUSDT"],
    )
    assert not eligible_mask(diagnostics, cfg).any()
    assert not select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    ).active


def test_nan_metric_is_never_eligible_and_thresholds_come_from_config() -> None:
    cfg = _config().model_copy(update={"min_market_correlation": 0.95})
    diagnostics = _passing_diagnostics(("SOLUSDT", "BNBUSDT"))
    diagnostics.loc["SOLUSDT", "market_correlation"] = 0.9
    diagnostics.loc["BNBUSDT", "vr24"] = np.nan

    assert eligible_mask(diagnostics, cfg).eq(False).all()


def test_missing_reference_return_rejects_candidate_diagnostics() -> None:
    cfg = _config()
    index = pd.date_range("2026-01-01", periods=60 * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(19)
    market = pd.Series(rng.normal(0.0, 0.01, len(index)), index=index)
    residual = np.tile([0.001, -0.001], len(index) // 2)
    returns = pd.DataFrame({symbol: market for symbol in cfg.core})
    returns["SOLUSDT"] = market + residual
    returns.loc[index[-10], cfg.core[0]] = np.nan

    diagnostics = compute_candidate_diagnostics(
        returns,
        tuple(cfg.core),
        ("SOLUSDT",),
        index[-1].to_pydatetime(),
        _liquidity_stats(("SOLUSDT",)),
        cfg,
    )

    assert not diagnostics.loc["SOLUSDT", "data_ok"]
    assert not diagnostics.loc["SOLUSDT", "eligible"]
