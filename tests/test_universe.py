from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mr.config import load_config
from crypto_mr.universe import (
    compute_candidate_diagnostics,
    select_reference_universe,
    select_trade_universe,
    variance_ratio,
)


def _config():
    return load_config(Path("configs/research.yaml")).universe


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
    symbols = list(cfg.core) + list(cfg.conditional)
    diagnostics = pd.DataFrame(
        {
            "eligible": [True, True, True, True, True, False, False, True, True],
            "median_quote_volume": [9, 8, 7, 6, 5, 4, 3, 11, 10],
        },
        index=symbols,
    )

    snapshot = select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    )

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
    config_path.write_text(raw.replace("experimental_enabled: false", "experimental_enabled: true"), encoding="utf-8")
    cfg = load_config(config_path).universe
    symbols = list(cfg.core) + list(cfg.conditional) + list(cfg.experimental)
    diagnostics = pd.DataFrame(
        {
            "eligible": [True, True, True, True, True, False, False, True, False, True],
            "median_quote_volume": [9, 8, 7, 6, 5, 4, 3, 11, 10, 100],
        },
        index=symbols,
    )

    snapshot = select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    )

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
    diagnostics = pd.DataFrame(
        {"eligible": [True, True, True, True, True], "median_quote_volume": [5, 4, 3, 2, 1]},
        index=cfg.core[:5],
    )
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
    )

    assert diagnostics.loc[["SHORTUSDT", "FLATUSDT", "NANUSDT"], "eligible"].eq(False).all()
    assert diagnostics.loc[["SHORTUSDT", "FLATUSDT", "NANUSDT"], ["market_correlation", "vr24"]].isna().all().all()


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
            "SOLUSDT": market + mean_reverting_residual,
        }
    )

    diagnostics = compute_candidate_diagnostics(returns, tuple(cfg.core), ("SOLUSDT",))

    assert diagnostics.loc["SOLUSDT", "data_ok"]
    assert diagnostics.loc["SOLUSDT", "liquid"]
    assert diagnostics.loc["SOLUSDT", "market_correlation"] >= cfg.min_market_correlation
    assert diagnostics.loc["SOLUSDT", "vr24"] <= cfg.max_vr24
    assert diagnostics.loc["SOLUSDT", "reverting_window_share"] >= cfg.min_reverting_window_share
    assert diagnostics.loc["SOLUSDT", "eligible"]
