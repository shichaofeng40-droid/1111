from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import crypto_mr.backtest as backtest
from crypto_mr.backtest import execute_rebalance, funding_cashflow
from crypto_mr.config import AppConfig, load_config
from crypto_mr.types import MarketData, UniverseSnapshot


SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "SUIUSDT",
    "LTCUSDT",
    "SOLUSDT",
    "BNBUSDT",
)


def compact_market_data(
    index: pd.DatetimeIndex,
    *,
    btc_open: list[float] | None = None,
    btc_close: list[float] | None = None,
    btc_funding: list[float] | None = None,
) -> MarketData:
    prices = pd.DataFrame(
        {symbol: np.full(len(index), 100.0 + rank * 10.0) for rank, symbol in enumerate(SYMBOLS)},
        index=index,
    )
    open_ = prices.copy()
    close = prices.copy()
    if btc_open is not None:
        open_["BTCUSDT"] = btc_open
    if btc_close is not None:
        close["BTCUSDT"] = btc_close
    high = pd.DataFrame(
        np.maximum(open_, close) * 1.001,
        index=index,
        columns=SYMBOLS,
    )
    low = pd.DataFrame(
        np.minimum(open_, close) * 0.999,
        index=index,
        columns=SYMBOLS,
    )
    funding = pd.DataFrame(np.nan, index=index, columns=SYMBOLS)
    if btc_funding is not None:
        funding["BTCUSDT"] = btc_funding
    return MarketData(
        open=open_,
        high=high,
        low=low,
        close=close,
        quote_volume=pd.DataFrame(100_000_000.0, index=index, columns=SYMBOLS),
        funding_rate=funding,
    )


def market_window(data: MarketData, hours: int) -> MarketData:
    index = data.close.index[-hours:]
    return MarketData(
        open=data.open.loc[index],
        high=data.high.loc[index],
        low=data.low.loc[index],
        close=data.close.loc[index],
        quote_volume=data.quote_volume.loc[index],
        funding_rate=data.funding_rate.loc[index],
    )


def force_targets(
    monkeypatch: pytest.MonkeyPatch,
    targets: list[pd.Series],
) -> None:
    monkeypatch.setattr(
        backtest,
        "select_reference_universe",
        lambda stats, cfg: SYMBOLS,
        raising=False,
    )
    monkeypatch.setattr(
        backtest,
        "compute_candidate_diagnostics",
        lambda returns, reference, candidates, as_of, liquidity_stats, cfg: pd.DataFrame(),
        raising=False,
    )
    monkeypatch.setattr(
        backtest,
        "select_trade_universe",
        lambda timestamp, diagnostics, cfg: UniverseSnapshot(
            timestamp=timestamp,
            reference=SYMBOLS,
            active=SYMBOLS[:7],
            allow_new_entries=True,
        ),
        raising=False,
    )

    def fake_zscore(
        close: pd.DataFrame,
        reference: tuple[str, ...],
        cfg: object,
    ) -> pd.DataFrame:
        values = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        values.loc[:, list(SYMBOLS[:3])] = -3.0
        values.loc[:, list(SYMBOLS[3:6])] = 3.0
        return values

    monkeypatch.setattr(backtest, "residual_zscore", fake_zscore, raising=False)
    monkeypatch.setattr(
        backtest,
        "trend_scale",
        lambda close, cfg: pd.DataFrame(
            {f"{symbol}_{side}": 1.0 for symbol in close.columns for side in ("long", "short")},
            index=close.index,
        ),
        raising=False,
    )
    monkeypatch.setattr(
        backtest,
        "market_stress",
        lambda close, cfg: pd.Series(1.0, index=close.index),
        raising=False,
    )
    monkeypatch.setattr(
        backtest,
        "update_position_intents",
        lambda z, current_sides, holding_hours, cfg, universe=None: {
            symbol: (
                "long" if symbol in SYMBOLS[:3] else "short" if symbol in SYMBOLS[3:6] else "flat"
            )
            for symbol in z.index
        },
        raising=False,
    )
    calls = 0

    def fake_build(*args: object, **kwargs: object) -> pd.Series:
        nonlocal calls
        target = targets[min(calls, len(targets) - 1)]
        calls += 1
        return target.reindex(SYMBOLS, fill_value=0.0)

    monkeypatch.setattr(backtest, "build_target_weights", fake_build, raising=False)


def test_rebalance_uses_next_open_with_exact_adverse_costs() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    quantities, trades = execute_rebalance(
        timestamp=pd.Timestamp("2026-01-01T01:00Z"),
        current_quantities=pd.Series({"BTCUSDT": 0.0}),
        target_weights=pd.Series({"BTCUSDT": 0.10}),
        equity=10_000.0,
        next_open=pd.Series({"BTCUSDT": 100.0}),
        costs=cfg.costs,
    )

    assert len(trades) == 1
    trade = trades[0]
    assert trade.execution_price == pytest.approx(100.02)
    assert trade.fee == pytest.approx(0.50)
    assert trade.slippage == pytest.approx(0.20, abs=5e-5)
    assert quantities["BTCUSDT"] == pytest.approx(1_000.0 / 100.02)


def test_rebalance_sells_below_open_and_lists_slippage_separately() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    _, trades = execute_rebalance(
        timestamp=pd.Timestamp("2026-01-01T01:00Z"),
        current_quantities=pd.Series({"BTCUSDT": 0.0}),
        target_weights=pd.Series({"BTCUSDT": -0.10}),
        equity=10_000.0,
        next_open=pd.Series({"BTCUSDT": 100.0}),
        costs=cfg.costs,
    )

    trade = trades[0]
    assert trade.execution_price == pytest.approx(99.98)
    assert trade.quantity < 0.0
    assert trade.fee == pytest.approx(0.50)
    assert trade.slippage == pytest.approx(0.20, abs=5e-5)


def test_zero_target_fully_closes_existing_quantity() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    quantities, trades = execute_rebalance(
        timestamp=pd.Timestamp("2026-01-01T01:00Z"),
        current_quantities=pd.Series({"BTCUSDT": 10.0}),
        target_weights=pd.Series({"BTCUSDT": 0.0}),
        equity=10_000.0,
        next_open=pd.Series({"BTCUSDT": 100.0}),
        costs=cfg.costs,
    )

    assert quantities["BTCUSDT"] == 0.0
    assert trades[0].quantity == -10.0
    assert trades[0].execution_price == pytest.approx(99.98)


def test_positive_funding_is_paid_by_longs_and_received_by_shorts() -> None:
    weights = pd.Series({"BTCUSDT": 0.2, "ETHUSDT": -0.1})
    rates = pd.Series({"BTCUSDT": 0.0001, "ETHUSDT": 0.0001})

    assert funding_cashflow(weights, 10_000.0, rates) == pytest.approx(-0.10)


def test_missing_funding_rate_is_not_a_settlement() -> None:
    weights = pd.Series({"BTCUSDT": 0.2, "ETHUSDT": -0.1})
    rates = pd.Series({"BTCUSDT": float("nan"), "ETHUSDT": 0.0001})

    assert funding_cashflow(weights, 10_000.0, rates) == pytest.approx(0.10)


def test_target_is_delayed_one_bar(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_open=[100.0, 110.0, 120.0],
        btc_close=[101.0, 999.0, 121.0],
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target])

    result = backtest.run_backtest(data, app_config)

    first_trade = result.trades.iloc[0]
    assert first_trade["timestamp"] == index[1]
    assert first_trade["execution_price"] == pytest.approx(110.0 * 1.0002)


def test_future_close_changes_do_not_change_past_trades(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=24, freq="h", tz="UTC")
    step = np.arange(len(index))
    original = compact_market_data(
        index,
        btc_close=list(100.0 * np.exp(0.002 * np.sin(step / 3.0))),
    )
    changed = compact_market_data(
        index,
        btc_close=list(100.0 * np.exp(0.002 * np.sin(step / 3.0))),
    )
    cutoff = index[15]
    changed.close.loc[index[16] :, "BTCUSDT"] *= 20.0
    short_cfg = app_config.model_copy(
        update={
            "signal": app_config.signal.model_copy(
                update={
                    "beta_hours": 4,
                    "residual_hours": 2,
                    "scale_hours": 3,
                    "fast_ma_hours": 2,
                    "slow_ma_hours": 6,
                }
            )
        }
    )
    snapshot = UniverseSnapshot(
        timestamp=index[0].to_pydatetime(),
        reference=SYMBOLS,
        active=SYMBOLS[:7],
        allow_new_entries=True,
    )

    def signal_driven_targets(
        z: pd.Series,
        *args: object,
        **kwargs: object,
    ) -> pd.Series:
        weights = pd.Series(0.0, index=SYMBOLS)
        if np.isfinite(z["BTCUSDT"]):
            weights["BTCUSDT"] = 0.10 if z["BTCUSDT"] < 0.0 else -0.10
        return weights

    monkeypatch.setattr(backtest, "build_target_weights", signal_driven_targets)
    monkeypatch.setattr(
        backtest,
        "update_position_intents",
        lambda z, current_sides, holding_hours, cfg, universe=None: {
            symbol: (
                "long"
                if np.isfinite(value) and value < 0.0
                else "short"
                if np.isfinite(value) and value > 0.0
                else "flat"
            )
            for symbol, value in z.items()
        },
    )

    first = backtest.run_backtest(
        original,
        short_cfg,
        universe_snapshot=snapshot,
    )
    second = backtest.run_backtest(
        changed,
        short_cfg,
        universe_snapshot=snapshot,
    )

    pd.testing.assert_frame_equal(
        first.trades[first.trades["timestamp"] <= cutoff].reset_index(drop=True),
        second.trades[second.trades["timestamp"] <= cutoff].reset_index(drop=True),
    )


def test_cash_ledger_deducts_execution_price_and_fee_without_double_slippage(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])

    result = backtest.run_backtest(data, app_config)

    trade = result.trades.iloc[0]
    expected = 10_000.0 - float(trade["fee"]) - float(trade["slippage"])
    assert result.equity.loc[index[1]] == pytest.approx(expected)
    assert result.weights.loc[index[1], "BTCUSDT"] > 0.0


def test_initial_equity_is_configurable(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=1, freq="h", tz="UTC")
    data = compact_market_data(index)
    zero = pd.Series(0.0, index=SYMBOLS)
    force_targets(monkeypatch, [zero])

    result = backtest.run_backtest(data, app_config, initial_equity=12_345.0)

    assert result.equity.iloc[0] == pytest.approx(12_345.0)


def test_funding_is_booked_exactly_at_non_missing_settlement_timestamp(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_funding=[np.nan, 0.001, np.nan],
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target])

    result = backtest.run_backtest(data, app_config)

    trade = result.trades.iloc[0]
    position_value = float(trade["quantity"]) * data.close.loc[index[1], "BTCUSDT"]
    expected_cashflow = -position_value * 0.001
    assert len(result.funding) == 1
    assert result.funding.iloc[0]["timestamp"] == index[1]
    assert result.funding.iloc[0]["symbol"] == "BTCUSDT"
    assert result.funding.iloc[0]["cashflow"] == pytest.approx(expected_cashflow)
    assert result.equity.loc[index[1]] == pytest.approx(
        10_000.0 - float(trade["fee"]) - float(trade["slippage"]) + expected_cashflow
    )


def test_invalid_current_bar_never_generates_a_new_target(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index, btc_close=[np.nan, 100.0])
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.trades.empty


def test_empty_events_never_call_model(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class FailingModelService:
        def evaluate(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("model must not be called without events")

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    zero = pd.Series(0.0, index=SYMBOLS)
    force_targets(monkeypatch, [zero, zero])

    result = backtest.run_backtest(
        data,
        app_config,
        events=[],
        model_service=FailingModelService(),
    )

    assert result.trades.empty


def test_weekly_universe_rebuild_receives_only_visible_history(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=169, freq="h", tz="UTC")
    data = compact_market_data(index)
    data.quote_volume.loc[index[1] :, :] = 1_000_000_000_000.0
    zero = pd.Series(0.0, index=SYMBOLS)
    force_targets(monkeypatch, [zero] * len(index))
    calls: list[tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]] = []

    def capture_diagnostics(
        returns: pd.DataFrame,
        reference: tuple[str, ...],
        candidates: tuple[str, ...],
        as_of: object,
        liquidity_stats: pd.DataFrame,
        cfg: object,
    ) -> pd.DataFrame:
        calls.append((pd.Timestamp(as_of), returns.index.max(), liquidity_stats.copy()))
        return pd.DataFrame()

    monkeypatch.setattr(backtest, "compute_candidate_diagnostics", capture_diagnostics)
    monkeypatch.setattr(
        backtest,
        "select_trade_universe",
        lambda timestamp, diagnostics, cfg: UniverseSnapshot(
            timestamp=timestamp,
            reference=SYMBOLS,
            active=(),
            allow_new_entries=False,
        ),
    )

    backtest.run_backtest(data, app_config)

    assert [call[0] for call in calls] == [index[0], index[168]]
    assert all(history_end <= as_of for as_of, history_end, _ in calls)
    assert calls[0][2].loc["BTCUSDT", "median_quote_volume"] == pytest.approx(100_000_000.0)


def test_identical_inputs_produce_identical_audit_ledgers(
    small_market_data: MarketData,
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = market_window(small_market_data, hours=72)
    fast_cfg = app_config.model_copy(
        update={
            "signal": app_config.signal.model_copy(
                update={
                    "beta_hours": 8,
                    "residual_hours": 2,
                    "scale_hours": 4,
                    "fast_ma_hours": 2,
                    "slow_ma_hours": 6,
                }
            )
        }
    )
    snapshot = UniverseSnapshot(
        timestamp=data.close.index[0].to_pydatetime(),
        reference=SYMBOLS,
        active=SYMBOLS[:7],
        allow_new_entries=True,
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target])
    first = backtest.run_backtest(
        data,
        fast_cfg,
        universe_snapshot=snapshot,
    )
    second = backtest.run_backtest(
        data,
        fast_cfg,
        universe_snapshot=snapshot,
    )

    pd.testing.assert_series_equal(first.equity, second.equity)
    pd.testing.assert_frame_equal(first.weights, second.weights)
    pd.testing.assert_frame_equal(first.trades, second.trades)
    pd.testing.assert_frame_equal(first.funding, second.funding)
    pd.testing.assert_frame_equal(first.universe, second.universe)
    assert not first.trades.empty
