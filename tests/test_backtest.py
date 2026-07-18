from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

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
    index = pd.date_range("2026-01-04", periods=193, freq="h", tz="UTC")
    data = compact_market_data(index)
    data.quote_volume.loc[index[24] :, :] = 1_000_000_000_000.0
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

    assert [call[0] for call in calls] == [index[24], index[192]]
    assert [call[1] for call in calls] == [index[23], index[191]]
    assert all(history_end < as_of for as_of, history_end, _ in calls)
    assert calls[0][2].loc["BTCUSDT", "median_quote_volume"] == pytest.approx(2_400_000_000.0)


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


def test_target_and_account_ledgers_reconcile_at_every_close(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_open=[100.0, 110.0, 120.0],
        btc_close=[105.0, 115.0, 125.0],
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.target_weights.loc[index[0], "BTCUSDT"] == pytest.approx(0.10)
    assert result.quantities.loc[index[0], "BTCUSDT"] == 0.0
    assert result.quantities.loc[index[1], "BTCUSDT"] > 0.0
    for timestamp in index:
        position_value = result.quantities.loc[timestamp] * data.close.loc[timestamp]
        assert result.equity.loc[timestamp] == pytest.approx(
            result.cash.loc[timestamp] + position_value.sum()
        )
        pd.testing.assert_series_equal(
            result.weights.loc[timestamp],
            (position_value / result.equity.loc[timestamp]).rename(timestamp),
            check_names=False,
        )


def test_flat_candidate_with_invalid_open_is_rejected_without_later_fill(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(index)
    data.open.loc[index[1], "BTCUSDT"] = np.nan
    data.high.loc[index[1], "BTCUSDT"] = np.nan
    data.low.loc[index[1], "BTCUSDT"] = np.nan
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.trades.empty
    rejection = result.rejected_orders.iloc[0]
    assert rejection["timestamp"] == index[1]
    assert rejection["symbol"] == "BTCUSDT"
    assert rejection["reason"] == "invalid_open_price"
    assert result.status == "completed"
    assert not result.bankrupt


def test_held_position_with_missing_close_terminates_without_hidden_quantity(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    data = compact_market_data(index)
    data.close.loc[index[1], "BTCUSDT"] = np.nan
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.bankrupt
    assert result.status == "bankrupt"
    assert result.termination_timestamp == index[1].to_pydatetime()
    assert result.termination_reason == "held_position_missing_close"
    assert result.equity.loc[index[1] :].eq(0.0).all()
    assert result.cash.loc[index[1] :].eq(0.0).all()
    assert result.quantities.loc[index[1] :].eq(0.0).all(axis=None)
    assert result.weights.loc[index[1] :].eq(0.0).all(axis=None)
    terminated_universe = result.universe[result.universe["timestamp"] >= index[1]]
    assert not terminated_universe["allow_new_entries"].any()
    assert len(result.trades) == 1
    assert result.account_events["reason"].eq("held_position_missing_close").any()


def test_held_position_with_missing_open_terminates_instead_of_freezing_value(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    data = compact_market_data(index)
    data.open.loc[index[2], "BTCUSDT"] = np.nan
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.bankrupt
    assert result.termination_timestamp == index[2].to_pydatetime()
    assert result.termination_reason == "held_position_missing_open"
    assert result.equity.loc[index[2] :].eq(0.0).all()
    assert result.quantities.loc[index[2] :].eq(0.0).all(axis=None)
    assert result.trades["timestamp"].max() == index[1]


def test_intrabar_equity_exhaustion_terminates_and_cannot_revive(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    data = compact_market_data(index)
    data.low.loc[index[1], "BTCUSDT"] = 0.01
    data.open.loc[index[2] :, "BTCUSDT"] = 1_000.0
    data.close.loc[index[2] :, "BTCUSDT"] = 1_000.0
    data.high.loc[index[2] :, "BTCUSDT"] = 1_001.0
    data.low.loc[index[2] :, "BTCUSDT"] = 999.0
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 2.0
    force_targets(monkeypatch, [target, target, target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.bankrupt
    assert result.termination_timestamp == index[1].to_pydatetime()
    assert result.termination_reason == "non_positive_intrabar_equity"
    assert result.equity.loc[index[1] :].eq(0.0).all()
    assert result.quantities.loc[index[1] :].eq(0.0).all(axis=None)
    assert result.trades["timestamp"].max() == index[1]


def test_non_positive_open_equity_terminates_before_rebalance(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_open=[100.0, 100.0, 1.0, 1_000.0],
        btc_close=[100.0, 100.0, 1.0, 1_000.0],
    )
    data.high.loc[index[1], "BTCUSDT"] = 100.1
    data.low.loc[index[1], "BTCUSDT"] = 99.9
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 2.0
    force_targets(monkeypatch, [target, target, target, target])

    result = backtest.run_backtest(data, app_config)

    assert result.bankrupt
    assert result.termination_timestamp == index[2].to_pydatetime()
    assert result.termination_reason == "non_positive_open_equity"
    assert result.equity.loc[index[2] :].eq(0.0).all()
    assert result.trades["timestamp"].max() == index[1]


def test_removed_symbol_is_closed_at_the_next_open(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=171, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target] * len(index))

    def scheduled_snapshot(
        timestamp: pd.Timestamp,
        visible_close: pd.DataFrame,
        visible_volume: pd.DataFrame,
        symbols: pd.Index,
        cfg: AppConfig,
    ) -> UniverseSnapshot:
        del visible_close, visible_volume, symbols, cfg
        active = SYMBOLS[:7] if timestamp == index[0] else SYMBOLS[1:7]
        return UniverseSnapshot(
            timestamp=timestamp.to_pydatetime(),
            reference=SYMBOLS,
            active=active,
            allow_new_entries=True,
        )

    monkeypatch.setattr(backtest, "_rebuild_universe", scheduled_snapshot)
    monkeypatch.setattr(
        backtest,
        "update_position_intents",
        lambda z, current_sides, holding_hours, cfg, universe=None: {
            symbol: (
                "long"
                if symbol == "BTCUSDT" and universe is not None and symbol in universe.active
                else "flat"
            )
            for symbol in z.index
        },
    )

    result = backtest.run_backtest(data, app_config)

    closing_trade = result.trades[result.trades["timestamp"] == index[169]].iloc[0]
    assert closing_trade["symbol"] == "BTCUSDT"
    assert closing_trade["quantity"] < 0.0
    assert result.target_weights.loc[index[168], "BTCUSDT"] == 0.0
    assert result.quantities.loc[index[169], "BTCUSDT"] == 0.0


@pytest.mark.parametrize(
    ("event", "reason"),
    [
        ({"title": "missing"}, "missing_published_at"),
        ({"title": "invalid", "published_at": "not-a-date"}, "invalid_published_at"),
        (
            {"title": "naive", "published_at": "2026-01-05T00:00:00"},
            "naive_published_at",
        ),
        (
            {"title": "future", "published_at": "2026-01-05T01:00:00Z"},
            "published_after_as_of",
        ),
    ],
)
def test_mapping_events_use_the_same_as_of_validation(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
    event: dict[str, object],
    reason: str,
) -> None:
    class BlockingModelService:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, *args: object, **kwargs: object) -> list[SimpleNamespace]:
            self.calls += 1
            return [SimpleNamespace(symbol="BTCUSDT", action="block_new")]

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])
    service = BlockingModelService()

    result = backtest.run_backtest(
        data,
        app_config,
        events={index[0]: [event]},
        model_service=service,
    )

    assert service.calls == 0
    assert len(result.trades) == 1
    assert result.event_audit.iloc[0]["status"] == "rejected"
    assert result.event_audit.iloc[0]["reason"] == reason


def test_model_response_is_recorded_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class FixedModelService:
        def evaluate(
            self,
            events: list[dict[str, object]],
            candidates: dict[str, str],
            as_of: object,
        ) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    symbol="BTCUSDT",
                    action="reduce_long",
                    event_type="exchange",
                    severity="high",
                    confidence=0.9,
                    valid_until=pd.Timestamp(as_of).to_pydatetime() + timedelta(hours=4),
                    reason="scheduled maintenance",
                )
            ]

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])
    events = [
        {
            "published_at": index[0],
            "title": "Maintenance",
            "symbols": ["BTCUSDT"],
        }
    ]

    first = backtest.run_backtest(
        data,
        app_config,
        events=events,
        model_service=FixedModelService(),
    )
    force_targets(monkeypatch, [target, target])
    second = backtest.run_backtest(
        data,
        app_config,
        events=events,
        model_service=FixedModelService(),
    )

    assert first.target_weights.loc[index[0], "BTCUSDT"] == pytest.approx(0.05)
    assert first.model_actions.iloc[0]["action"] == "reduce_long"
    pd.testing.assert_frame_equal(first.target_weights, second.target_weights)
    pd.testing.assert_frame_equal(first.model_actions, second.model_actions)
    pd.testing.assert_frame_equal(first.trades, second.trades)
