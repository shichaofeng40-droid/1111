import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

import crypto_mr.backtest as backtest
from crypto_mr.backtest import (
    BacktestOptions,
    StrategyVariant,
    execute_rebalance,
    funding_cashflow,
)
from crypto_mr.config import AppConfig, ModelConfig, load_config
from crypto_mr.event_schedule import prepare_event_schedule
from crypto_mr.execution import ExecutionConstraints, execute_rebalance_audited
from crypto_mr.model_audit import model_actions
from crypto_mr.model_filter.providers import OpenAICompatibleProvider
from crypto_mr.model_filter.schema import RiskAction
from crypto_mr.model_filter.service import ModelRiskService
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


def model_action(
    *,
    symbol: str = "BTCUSDT",
    action: str = "reduce_long",
    as_of: pd.Timestamp = pd.Timestamp("2026-01-05T00:00:00Z"),
    severity: str = "high",
    valid_hours: int = 4,
) -> dict[str, object]:
    return {
        "symbol": symbol,
        "action": action,
        "event_type": "exchange",
        "severity": severity,
        "confidence": 0.9,
        "valid_until": as_of + timedelta(hours=valid_hours),
        "reason": "public risk",
    }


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


@pytest.mark.parametrize(
    ("current_quantity", "target_weight", "expected_trade_quantity"),
    [
        (10.0, -0.10, -10.0),
        (-10.0, 0.10, 10.0),
    ],
)
def test_no_increase_constraint_closes_instead_of_reversing(
    current_quantity: float,
    target_weight: float,
    expected_trade_quantity: float,
) -> None:
    cfg = load_config(Path("configs/research.yaml"))

    outcome = execute_rebalance_audited(
        timestamp=pd.Timestamp("2026-01-01T01:00Z"),
        current_quantities=pd.Series({"BTCUSDT": current_quantity}),
        target_weights=pd.Series({"BTCUSDT": target_weight}),
        equity=10_000.0,
        next_open=pd.Series({"BTCUSDT": 100.0}),
        costs=cfg.costs,
        constraints=ExecutionConstraints(no_increase_symbols=frozenset({"BTCUSDT"})),
    )

    assert outcome.quantities["BTCUSDT"] == 0.0
    assert outcome.trades[0].quantity == expected_trade_quantity
    assert outcome.trades[0].fee > 0.0


def test_positive_funding_is_paid_by_longs_and_received_by_shorts() -> None:
    weights = pd.Series({"BTCUSDT": 0.2, "ETHUSDT": -0.1})
    rates = pd.Series({"BTCUSDT": 0.0001, "ETHUSDT": 0.0001})

    assert funding_cashflow(weights, 10_000.0, rates) == pytest.approx(-0.10)


def test_missing_funding_rate_is_not_a_settlement() -> None:
    weights = pd.Series({"BTCUSDT": 0.2, "ETHUSDT": -0.1})
    rates = pd.Series({"BTCUSDT": float("nan"), "ETHUSDT": 0.0001})

    assert funding_cashflow(weights, 10_000.0, rates) == pytest.approx(0.10)


def test_intrabar_worst_case_uses_lows_for_longs_and_highs_for_shorts() -> None:
    from crypto_mr.execution import adverse_intrabar_equity

    equity, missing = adverse_intrabar_equity(
        cash=1_000.0,
        quantities=pd.Series({"BTCUSDT": 2.0, "ETHUSDT": -3.0}),
        high=pd.Series({"BTCUSDT": 120.0, "ETHUSDT": 140.0}),
        low=pd.Series({"BTCUSDT": 80.0, "ETHUSDT": 90.0}),
    )

    assert missing == ()
    assert equity == pytest.approx(1_000.0 + 2.0 * 80.0 - 3.0 * 140.0)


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


def test_empty_market_data_is_rejected_explicitly(app_config: AppConfig) -> None:
    index = pd.DatetimeIndex([], tz="UTC")
    empty = pd.DataFrame(index=index, columns=SYMBOLS, dtype=float)
    data = MarketData(
        open=empty.copy(),
        high=empty.copy(),
        low=empty.copy(),
        close=empty.copy(),
        quote_volume=empty.copy(),
        funding_rate=empty.copy(),
    )

    with pytest.raises(ValueError, match="close must have a non-empty"):
        backtest.run_backtest(data, app_config)


def test_funding_is_booked_exactly_at_non_missing_settlement_timestamp(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_funding=[np.nan, 0.001, np.nan],
    )
    data = replace(data, funding_rate=data.funding_rate.dropna(how="all"))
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


def test_stale_direct_funding_closes_targets_and_cannot_increase_positions(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=16, freq="h", tz="UTC")
    alternating_returns = np.resize(np.array([0.01, -0.006, 0.004]), len(index) - 1)
    close = pd.DataFrame(
        {
            symbol: (100.0 + rank * 10.0)
            * np.exp(np.r_[0.0, alternating_returns * (1.0 + rank / 20.0)].cumsum())
            for rank, symbol in enumerate(SYMBOLS)
        },
        index=index,
    )
    open_ = close.shift(1).fillna(close.iloc[0])
    data = MarketData(
        open=open_,
        high=pd.DataFrame(np.maximum(open_, close) * 1.001, index=index, columns=SYMBOLS),
        low=pd.DataFrame(np.minimum(open_, close) * 0.999, index=index, columns=SYMBOLS),
        close=close,
        quote_volume=pd.DataFrame(100_000_000.0, index=index, columns=SYMBOLS),
        funding_rate=pd.DataFrame(0.0001, index=index[:1], columns=SYMBOLS),
    )
    cfg = app_config.model_copy(
        update={"signal": app_config.signal.model_copy(update={"scale_hours": 2})}
    )
    snapshot = UniverseSnapshot(
        timestamp=index[0].to_pydatetime(),
        reference=SYMBOLS,
        active=SYMBOLS[:7],
        allow_new_entries=True,
    )
    z = pd.DataFrame(0.0, index=index, columns=SYMBOLS)
    z.loc[:, list(SYMBOLS[:3])] = -3.0
    z.loc[:, list(SYMBOLS[3:6])] = 3.0
    monkeypatch.setattr(backtest, "residual_zscore", lambda *args, **kwargs: z)
    monkeypatch.setattr(
        backtest,
        "trend_scale",
        lambda close, cfg: pd.DataFrame(
            {f"{symbol}_{side}": 1.0 for symbol in close.columns for side in ("long", "short")},
            index=close.index,
        ),
    )
    monkeypatch.setattr(
        backtest,
        "market_stress",
        lambda close, cfg: pd.Series(1.0, index=close.index),
    )

    result = backtest.run_backtest(data, cfg, universe_snapshot=snapshot)

    assert result.target_weights.loc[index[12]].abs().sum() > 0.0
    assert result.target_weights.loc[index[13]].abs().sum() == 0.0
    assert result.quantities.loc[index[14]].abs().sum() == 0.0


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


def test_mean_reversion_ablation_uses_residual_with_unity_trend_and_model_off(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    data = compact_market_data(index)
    residual_calls: list[tuple[str, ...]] = []
    risk_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        backtest,
        "_rebuild_universe",
        lambda timestamp, *args: UniverseSnapshot(
            timestamp=timestamp.to_pydatetime(),
            reference=SYMBOLS,
            active=SYMBOLS[:7],
            allow_new_entries=True,
        ),
    )

    def residual(
        close: pd.DataFrame,
        reference: tuple[str, ...],
        cfg: object,
    ) -> pd.DataFrame:
        del cfg
        residual_calls.append(reference)
        values = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        values.loc[:, list(SYMBOLS[:3])] = -3.0
        values.loc[:, list(SYMBOLS[3:6])] = 3.0
        return values

    monkeypatch.setattr(backtest, "residual_zscore", residual)
    monkeypatch.setattr(
        backtest,
        "trend_scale",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("MR ablation must not call trend_scale")
        ),
    )
    monkeypatch.setattr(
        backtest,
        "market_stress",
        lambda close, cfg: pd.Series(1.0, index=close.index),
    )

    def risk_builder(**kwargs: object) -> pd.Series:
        risk_calls.append(kwargs)
        pd.testing.assert_series_equal(
            kwargs["long_scale"],
            pd.Series(1.0, index=SYMBOLS),
            check_names=False,
        )
        pd.testing.assert_series_equal(
            kwargs["short_scale"],
            pd.Series(1.0, index=SYMBOLS),
            check_names=False,
        )
        target = pd.Series(0.0, index=SYMBOLS)
        target.loc[list(SYMBOLS[:3])] = 0.10
        target.loc[list(SYMBOLS[3:6])] = -0.10
        return target

    monkeypatch.setattr(backtest, "build_target_weights", risk_builder)

    class FailingModelService:
        def evaluate(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("ablation baselines must not call a model")

    result = backtest.run_backtest(
        data,
        app_config,
        events=[model_action(as_of=index[0])],
        model_service=FailingModelService(),
        options=BacktestOptions(
            variant=StrategyVariant.MEAN_REVERSION_WITHOUT_TREND_FILTER,
            model_filter_enabled=False,
        ),
    )

    assert residual_calls
    assert risk_calls
    assert result.metadata["strategy_variant"] == (
        StrategyVariant.MEAN_REVERSION_WITHOUT_TREND_FILTER.value
    )
    assert result.metadata["model_filter_enabled"] is False
    assert result.model_actions.empty
    assert result.model_audit.empty
    assert result.universe["active"].map(lambda active: active == SYMBOLS[:7]).all()
    assert not result.trades.empty
    assert result.trades["fee"].sum() > 0.0
    assert result.trades["slippage"].sum() > 0.0


def test_mean_reversion_ablation_bypasses_non_unity_trend_and_market_stress(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-01", periods=900, freq="h", tz="UTC")
    step = np.arange(len(index), dtype=float)
    common = np.exp(step * 0.0002)
    close = pd.DataFrame(
        {symbol: (100.0 + rank * 10.0) * common for rank, symbol in enumerate(SYMBOLS)},
        index=index,
    )
    aligned_extreme_trend = np.exp(step * 0.001)
    close[["BTCUSDT", "ETHUSDT"]] = close[["BTCUSDT", "ETHUSDT"]].mul(
        aligned_extreme_trend,
        axis=0,
    )
    real_trend = backtest.trend_scale(close, app_config.signal)
    real_stress = backtest.market_stress(close, app_config.signal)
    assert real_trend.iloc[-1].ne(1.0).any()
    assert real_stress.iloc[-1] == 0.5

    monkeypatch.setattr(
        backtest,
        "trend_scale",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("trend scaling must be bypassed")
        ),
    )
    monkeypatch.setattr(
        backtest,
        "market_stress",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("market stress must be bypassed")
        ),
    )

    precomputed = backtest._precompute_signals(
        close,
        pd.DataFrame(0.0001, index=index, columns=SYMBOLS),
        app_config,
        BacktestOptions(
            variant=StrategyVariant.MEAN_REVERSION_WITHOUT_TREND_FILTER,
            model_filter_enabled=False,
        ),
    )

    assert precomputed.long_scale.eq(1.0).all().all()
    assert precomputed.short_scale.eq(1.0).all().all()
    assert precomputed.stress.eq(1.0).all()


def test_trend_only_ablation_skips_residual_and_reuses_universe_risk_path(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-05", periods=4, freq="h", tz="UTC")
    data = compact_market_data(index)
    rebuild_calls: list[pd.Timestamp] = []
    trend_calls = 0
    trend_intent_calls = 0
    risk_calls: list[dict[str, object]] = []

    def rebuild(timestamp: pd.Timestamp, *args: object) -> UniverseSnapshot:
        rebuild_calls.append(timestamp)
        return UniverseSnapshot(
            timestamp=timestamp.to_pydatetime(),
            reference=SYMBOLS,
            active=SYMBOLS[:7],
            allow_new_entries=True,
        )

    monkeypatch.setattr(backtest, "_rebuild_universe", rebuild)
    monkeypatch.setattr(
        backtest,
        "residual_zscore",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("trend-only must not call residual_zscore")
        ),
    )
    monkeypatch.setattr(
        backtest,
        "trend_scale",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("trend-only direction must not call trend_scale")
        ),
    )
    monkeypatch.setattr(
        backtest,
        "market_stress",
        lambda close, cfg: pd.Series(1.0, index=close.index),
    )

    def trend_score(close: pd.DataFrame, cfg: object) -> pd.DataFrame:
        nonlocal trend_calls
        del cfg
        trend_calls += 1
        values = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        values.loc[:, list(SYMBOLS[:3])] = -0.01
        values.loc[:, list(SYMBOLS[3:6])] = 0.01
        return values

    monkeypatch.setattr(backtest, "trend_direction_score", trend_score)
    original_trend_intents = backtest.update_trend_intents

    def trend_intents(*args: object, **kwargs: object) -> dict[str, str]:
        nonlocal trend_intent_calls
        trend_intent_calls += 1
        return original_trend_intents(*args, **kwargs)

    monkeypatch.setattr(backtest, "update_trend_intents", trend_intents)
    monkeypatch.setattr(
        backtest,
        "update_position_intents",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("trend-only must use trend intents")
        ),
    )

    def risk_builder(**kwargs: object) -> pd.Series:
        risk_calls.append(kwargs)
        assert isinstance(kwargs["annualized_vol"], pd.Series)
        assert isinstance(kwargs["funding_bps"], pd.Series)
        assert isinstance(kwargs["jump_blocked"], pd.Series)
        assert kwargs["universe"].active == SYMBOLS[:7]
        return pd.Series(0.0, index=SYMBOLS)

    monkeypatch.setattr(backtest, "build_target_weights", risk_builder)

    result = backtest.run_backtest(
        data,
        app_config,
        events=[model_action(as_of=index[0])],
        model_service=object(),
        options=BacktestOptions(
            variant=StrategyVariant.TREND_FILTER_WITHOUT_MEAN_REVERSION,
            model_filter_enabled=False,
        ),
    )

    assert rebuild_calls == [index[0]]
    assert trend_calls == 1
    assert trend_intent_calls == len(index)
    assert risk_calls
    assert result.metadata["strategy_variant"] == (
        StrategyVariant.TREND_FILTER_WITHOUT_MEAN_REVERSION.value
    )
    assert result.metadata["model_filter_enabled"] is False
    assert result.model_actions.empty
    assert result.model_audit.empty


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
    assert np.isnan(calls[0][2].loc["BTCUSDT", "median_quote_volume"])


@pytest.mark.parametrize(
    "snapshot_timestamp",
    [
        pd.Timestamp("2026-01-04T01:00:00Z").to_pydatetime(),
        pd.Timestamp("2026-01-04T00:00:00").to_pydatetime(),
    ],
)
def test_external_universe_snapshot_must_be_aware_and_not_from_the_future(
    app_config: AppConfig,
    snapshot_timestamp: object,
) -> None:
    index = pd.date_range("2026-01-04", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    snapshot = UniverseSnapshot(
        timestamp=snapshot_timestamp,
        reference=SYMBOLS,
        active=SYMBOLS[:7],
        allow_new_entries=True,
    )

    with pytest.raises(ValueError, match="universe_snapshot"):
        backtest.run_backtest(data, app_config, universe_snapshot=snapshot)


def test_external_universe_snapshot_is_rebuilt_on_the_next_monday(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    index = pd.date_range("2026-01-04", periods=25, freq="h", tz="UTC")
    data = compact_market_data(index)
    initial = UniverseSnapshot(
        timestamp=index[0].to_pydatetime(),
        reference=SYMBOLS,
        active=SYMBOLS[:7],
        allow_new_entries=True,
    )
    zero = pd.Series(0.0, index=SYMBOLS)
    force_targets(monkeypatch, [zero] * len(index))
    calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def rebuild(
        timestamp: pd.Timestamp,
        visible_close: pd.DataFrame,
        visible_volume: pd.DataFrame,
        symbols: pd.Index,
        cfg: AppConfig,
    ) -> UniverseSnapshot:
        del visible_volume, symbols, cfg
        calls.append((timestamp, visible_close.index.max()))
        return UniverseSnapshot(
            timestamp=timestamp.to_pydatetime(),
            reference=SYMBOLS,
            active=SYMBOLS[1:7],
            allow_new_entries=True,
        )

    monkeypatch.setattr(backtest, "_rebuild_universe", rebuild)

    result = backtest.run_backtest(
        data,
        app_config,
        universe_snapshot=initial,
    )

    assert calls == [(index[24], index[23])]
    monday = result.universe[result.universe["timestamp"] == index[24]].iloc[0]
    assert bool(monday["rebuilt"])
    assert monday["active"] == SYMBOLS[1:7]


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

        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            self.calls += 1
            return [model_action(action="block_new")]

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


@pytest.mark.parametrize(
    ("mapping_key", "batch", "audit_position", "reason"),
    [
        ("not-a-timestamp", [], 0, "invalid_mapping_timestamp"),
        (
            pd.Timestamp("2026-01-05T00:00:00"),
            [],
            0,
            "naive_mapping_timestamp",
        ),
        (
            pd.Timestamp("2026-01-04T23:00:00Z"),
            [],
            0,
            "mapping_timestamp_before_range",
        ),
        (
            pd.Timestamp("2026-01-05T02:00:00Z"),
            [],
            -1,
            "mapping_timestamp_after_range",
        ),
        (
            pd.Timestamp("2026-01-05T00:00:00Z"),
            ({"published_at": "2026-01-05T00:00:00Z"},),
            0,
            "mapping_batch_not_list",
        ),
    ],
)
def test_invalid_mapping_keys_and_batches_are_audited(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
    mapping_key: object,
    batch: object,
    audit_position: int,
    reason: str,
) -> None:
    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    zero = pd.Series(0.0, index=SYMBOLS)
    force_targets(monkeypatch, [zero, zero])

    result = backtest.run_backtest(
        data,
        app_config,
        events={mapping_key: batch},
    )

    assert len(result.event_audit) == 1
    assert result.event_audit.iloc[0]["timestamp"] == index[audit_position]
    assert result.event_audit.iloc[0]["status"] == "rejected"
    assert result.event_audit.iloc[0]["reason"] == reason


def test_block_new_keeps_an_existing_long_and_allows_core_reduction(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class BlockingModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [model_action(action="block_new", as_of=index[1])]

    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(index)
    entry = pd.Series(0.0, index=SYMBOLS)
    entry["BTCUSDT"] = 0.10
    reduction = pd.Series(0.0, index=SYMBOLS)
    reduction["BTCUSDT"] = 0.05
    force_targets(monkeypatch, [entry, reduction, reduction])
    events = [{"published_at": index[1], "headline": "Risk notice"}]

    result = backtest.run_backtest(
        data,
        app_config,
        events=events,
        model_service=BlockingModelService(),
    )

    assert result.quantities.loc[index[1], "BTCUSDT"] > 0.0
    assert result.target_weights.loc[index[1], "BTCUSDT"] == pytest.approx(0.05)
    assert (
        0.0
        < result.quantities.loc[index[2], "BTCUSDT"]
        < result.quantities.loc[index[1], "BTCUSDT"]
    )


def test_block_new_still_blocks_a_flat_candidate(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class BlockingModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [model_action(action="block_new", as_of=index[0])]

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])

    result = backtest.run_backtest(
        data,
        app_config,
        events=[{"published_at": index[0], "headline": "Risk notice"}],
        model_service=BlockingModelService(),
    )

    assert result.target_weights.loc[index[0], "BTCUSDT"] == 0.0
    assert result.trades.empty


def test_block_new_prevents_long_quantity_increase_after_down_gap(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class BlockingModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [model_action(action="block_new", as_of=index[1])]

    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_open=[100.0, 100.0, 50.0],
        btc_close=[100.0, 100.0, 50.0],
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target, target])

    result = backtest.run_backtest(
        data,
        app_config,
        events=[{"published_at": index[1], "headline": "Risk notice"}],
        model_service=BlockingModelService(),
    )

    before = result.quantities.loc[index[1], "BTCUSDT"]
    after = result.quantities.loc[index[2], "BTCUSDT"]
    gap_trades = result.trades[result.trades["timestamp"] == index[2]]
    assert after == pytest.approx(before)
    assert gap_trades.empty
    assert result.cash.loc[index[2]] == pytest.approx(result.cash.loc[index[1]])


def test_block_new_allows_short_reduction_after_up_gap_with_normal_cost_ledger(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class BlockingModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [model_action(action="block_new", as_of=index[1])]

    index = pd.date_range("2026-01-05", periods=3, freq="h", tz="UTC")
    data = compact_market_data(
        index,
        btc_open=[100.0, 100.0, 200.0],
        btc_close=[100.0, 100.0, 200.0],
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = -0.10
    force_targets(monkeypatch, [target, target, target])
    monkeypatch.setattr(
        backtest,
        "update_position_intents",
        lambda z, current_sides, holding_hours, cfg, universe=None: {
            symbol: "short" if symbol == "BTCUSDT" else "flat" for symbol in z.index
        },
    )

    result = backtest.run_backtest(
        data,
        app_config,
        events=[{"published_at": index[1], "headline": "Risk notice"}],
        model_service=BlockingModelService(),
    )

    before = result.quantities.loc[index[1], "BTCUSDT"]
    after = result.quantities.loc[index[2], "BTCUSDT"]
    gap_trade = result.trades[result.trades["timestamp"] == index[2]].iloc[0]
    assert before < after <= 0.0
    assert abs(after) <= abs(before)
    assert gap_trade["quantity"] > 0.0
    assert gap_trade["execution_price"] == pytest.approx(200.04)
    assert gap_trade["fee"] == pytest.approx(
        abs(gap_trade["quantity"] * gap_trade["execution_price"])
        * app_config.costs.taker_bps
        / 10_000.0
    )


@pytest.mark.parametrize(
    ("item", "intents", "reason"),
    [
        (
            {"symbol": "BTCUSDT", "action": "reduce_long"},
            {"BTCUSDT": "long"},
            "schema_validation_failed",
        ),
        (
            model_action(
                action="reduce_long",
                as_of=pd.Timestamp("2026-01-04T20:00:00Z"),
            ),
            {"BTCUSDT": "long"},
            "action_expired",
        ),
        (
            model_action(action="reduce_short"),
            {"BTCUSDT": "long"},
            "candidate_direction_mismatch",
        ),
        (
            model_action(symbol="ETHUSDT", action="reduce_long"),
            {"BTCUSDT": "long"},
            "symbol_not_candidate",
        ),
    ],
)
def test_outer_model_validation_rejects_invalid_risk_actions(
    item: dict[str, object],
    intents: dict[str, str],
    reason: str,
) -> None:
    class RawModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [item]

    actions, rows, audit = model_actions(
        [{"published_at": "2026-01-05T00:00:00+00:00", "headline": "Notice"}],
        intents,
        pd.Timestamp("2026-01-05T00:00:00Z"),
        RawModelService(),
    )

    assert actions == {}
    assert rows == []
    assert audit[0]["status"] == "invalid"
    assert audit[0]["reason"] == reason


@pytest.mark.parametrize(
    ("item", "intents", "reason"),
    [
        (
            model_action(action="reduce_short"),
            {"BTCUSDT": "long"},
            "candidate_direction_mismatch",
        ),
        (
            model_action(
                action="reduce_long",
                as_of=pd.Timestamp("2026-01-04T20:00:00Z"),
            ),
            {"BTCUSDT": "long"},
            "action_expired",
        ),
        (
            model_action(symbol="ETHUSDT", action="reduce_long"),
            {"BTCUSDT": "long"},
            "symbol_not_candidate",
        ),
    ],
)
def test_real_model_service_exposes_outer_validation_reasons(
    tmp_path: Path,
    item: dict[str, object],
    intents: dict[str, str],
    reason: str,
) -> None:
    class Provider:
        provider_name = "fixture-provider"
        model_name = "fixture-model"
        prompt_version = "fixture-prompt-v1"

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            return [item]

    service = ModelRiskService(
        ModelConfig(),
        [Provider()],
        cache_path=tmp_path / "model-cache.jsonl",
    )

    actions, rows, audit = model_actions(
        [{"published_at": "2026-01-05T00:00:00+00:00", "headline": "Notice"}],
        intents,
        pd.Timestamp("2026-01-05T00:00:00Z"),
        service,
    )

    assert actions == {}
    assert rows == []
    assert reason in {row["reason"] for row in audit}


def test_model_block_new_persists_without_recalling_provider_until_expiry(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
    tmp_path: Path,
) -> None:
    index = pd.date_range("2026-01-05", periods=6, freq="h", tz="UTC")

    class Provider:
        provider_name = "fixture-provider"
        model_name = "fixture-model"
        prompt_version = "fixture-prompt-v1"

        def __init__(self) -> None:
            self.calls = 0

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            self.calls += 1
            return [model_action(action="block_new", as_of=index[0])]

    data = compact_market_data(
        index,
        btc_open=[100.0, 100.0, 50.0, 25.0, 25.0, 25.0],
        btc_close=[100.0, 100.0, 50.0, 25.0, 25.0, 25.0],
    )
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target] * len(index))
    provider = Provider()
    service = ModelRiskService(
        ModelConfig(),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )

    result = backtest.run_backtest(
        data,
        app_config,
        events=[{"published_at": index[1], "headline": "Risk notice"}],
        model_service=service,
    )

    quantities = result.quantities["BTCUSDT"]
    assert quantities.loc[index[2]] == pytest.approx(quantities.loc[index[1]])
    assert quantities.loc[index[3]] == pytest.approx(quantities.loc[index[1]])
    assert quantities.loc[index[4]] == pytest.approx(quantities.loc[index[1]])
    assert quantities.loc[index[5]] > quantities.loc[index[4]]
    assert provider.calls == 1
    expired = result.model_audit[result.model_audit["reason"] == "action_expired"]
    assert expired["timestamp"].tolist() == [index[4]]


def test_same_symbol_actions_are_audited_then_resolved_by_conservative_priority(
    tmp_path: Path,
) -> None:
    as_of = pd.Timestamp("2026-01-05T00:00:00Z")

    class Provider:
        provider_name = "fixture-provider"
        model_name = "fixture-model"
        prompt_version = "fixture-prompt-v1"

        def __init__(self) -> None:
            self.calls = 0

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            self.calls += 1
            return [
                model_action(
                    action="block_new",
                    as_of=as_of,
                    severity="critical",
                    valid_hours=4,
                ),
                model_action(
                    action="neutral",
                    as_of=as_of,
                    severity="low",
                    valid_hours=24,
                ),
            ]

    provider = Provider()
    service = ModelRiskService(
        ModelConfig(),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )
    event = [{"published_at": as_of, "headline": "Risk notice"}]

    initial_actions, initial_rows, initial_audit = model_actions(
        event,
        {"BTCUSDT": "long"},
        as_of,
        service,
    )
    expiry_actions, expiry_rows, expiry_audit = model_actions(
        [],
        {"BTCUSDT": "long"},
        as_of + timedelta(hours=4),
        service,
    )
    later_actions, later_rows, _ = model_actions(
        [],
        {"BTCUSDT": "long"},
        as_of + timedelta(hours=5),
        service,
    )

    assert initial_actions == {"BTCUSDT": "block_new"}
    assert [row["action"] for row in initial_rows] == ["block_new", "neutral"]
    assert [row["validated_action"] for row in initial_audit if row["status"] == "validated"] == [
        "block_new",
        "neutral",
    ]
    assert expiry_actions == {"BTCUSDT": "neutral"}
    assert [row["action"] for row in expiry_rows] == ["neutral"]
    assert "action_expired" in {row["reason"] for row in expiry_audit}
    assert later_actions == {"BTCUSDT": "neutral"}
    assert [row["action"] for row in later_rows] == ["neutral"]
    assert provider.calls == 1


@pytest.mark.parametrize(
    ("invalid_action", "reason"),
    [
        (
            model_action(
                action="reduce_long",
                as_of=pd.Timestamp("2026-01-04T20:00:00Z"),
            ),
            "action_expired",
        ),
        (model_action(action="reduce_short"), "candidate_direction_mismatch"),
        (
            model_action(symbol="ETHUSDT", action="reduce_long"),
            "symbol_not_candidate",
        ),
    ],
)
def test_invalid_new_batch_action_cannot_replace_valid_active_action(
    tmp_path: Path,
    invalid_action: dict[str, object],
    reason: str,
) -> None:
    as_of = pd.Timestamp("2026-01-05T00:00:00Z")

    class Provider:
        provider_name = "fixture-provider"
        prompt_version = "fixture-prompt-v1"

        def __init__(self) -> None:
            self.model_name = "model-a"
            self.response = [
                model_action(
                    action="block_new",
                    as_of=as_of,
                    valid_hours=12,
                )
            ]

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            return self.response

    provider = Provider()
    service = ModelRiskService(
        ModelConfig(),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )
    model_actions(
        [{"published_at": as_of, "headline": "Initial"}],
        {"BTCUSDT": "long"},
        as_of,
        service,
    )
    provider.model_name = "model-b"
    provider.response = [invalid_action]

    current_actions, _, current_audit = model_actions(
        [{"published_at": as_of + timedelta(hours=1), "headline": "Invalid update"}],
        {"BTCUSDT": "long"},
        as_of + timedelta(hours=1),
        service,
    )
    replay_actions, _, _ = model_actions(
        [],
        {"BTCUSDT": "long"},
        as_of + timedelta(hours=2),
        service,
    )

    assert current_actions == {"BTCUSDT": "block_new"}
    assert reason in {row["reason"] for row in current_audit}
    rejected = next(row for row in current_audit if row["reason"] == reason)
    validated = next(row for row in current_audit if row["status"] == "validated")
    assert rejected["model"] == "model-b"
    assert validated["model"] == "model-a"
    assert replay_actions == {"BTCUSDT": "block_new"}


def test_non_candidate_neutral_is_audited_without_replacing_active_block(
    tmp_path: Path,
) -> None:
    as_of = pd.Timestamp("2026-01-05T00:00:00Z")

    class Provider:
        provider_name = "fixture-provider"
        prompt_version = "fixture-prompt-v1"

        def __init__(self) -> None:
            self.model_name = "model-a"
            self.response = [
                model_action(
                    action="block_new",
                    as_of=as_of,
                    valid_hours=12,
                )
            ]

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            return self.response

    provider = Provider()
    service = ModelRiskService(
        ModelConfig(),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )
    model_actions(
        [{"published_at": as_of, "headline": "Initial"}],
        {"BTCUSDT": "long"},
        as_of,
        service,
    )
    provider.model_name = "model-b"
    provider.response = [
        model_action(
            action="neutral",
            as_of=as_of + timedelta(hours=1),
            valid_hours=12,
        )
    ]

    current_actions, _, current_audit = model_actions(
        [{"published_at": as_of + timedelta(hours=1), "headline": "Neutral update"}],
        {"BTCUSDT": "flat"},
        as_of + timedelta(hours=1),
        service,
    )
    replay_actions, _, replay_audit = model_actions(
        [],
        {"BTCUSDT": "long"},
        as_of + timedelta(hours=2),
        service,
    )

    assert current_actions == {}
    assert {row["reason"] for row in current_audit if row["status"] == "invalid"} == {
        "symbol_not_candidate"
    }
    assert replay_actions == {"BTCUSDT": "block_new"}
    replay_validated = next(row for row in replay_audit if row["status"] == "validated")
    assert replay_validated["model"] == "model-a"


def test_same_action_key_rejections_keep_new_and_active_provenance(
    tmp_path: Path,
) -> None:
    as_of = pd.Timestamp("2026-01-05T00:00:00Z")
    shared_action = model_action(
        action="block_new",
        as_of=as_of,
        valid_hours=12,
    )

    class Provider:
        provider_name = "fixture-provider"
        prompt_version = "fixture-prompt-v1"

        def __init__(self) -> None:
            self.model_name = "model-a"

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            return [shared_action]

    provider = Provider()
    service = ModelRiskService(
        ModelConfig(),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )
    model_actions(
        [{"published_at": as_of, "headline": "Initial"}],
        {"BTCUSDT": "long"},
        as_of,
        service,
    )
    provider.model_name = "model-b"

    current_actions, _, current_audit = model_actions(
        [{"published_at": as_of + timedelta(hours=1), "headline": "Duplicate update"}],
        {"BTCUSDT": "flat"},
        as_of + timedelta(hours=1),
        service,
    )
    replay_actions, _, replay_audit = model_actions(
        [],
        {"BTCUSDT": "long"},
        as_of + timedelta(hours=2),
        service,
    )

    rejected = [row for row in current_audit if row["status"] == "invalid"]
    assert current_actions == {}
    assert [row["reason"] for row in rejected] == [
        "symbol_not_candidate",
        "symbol_not_candidate",
    ]
    assert [row["model"] for row in rejected] == ["model-b", "model-a"]
    assert replay_actions == {"BTCUSDT": "block_new"}
    replay_validated = next(row for row in replay_audit if row["status"] == "validated")
    assert replay_validated["model"] == "model-a"


def test_outer_model_validation_accepts_an_existing_risk_action() -> None:
    action = RiskAction.model_validate(model_action())

    class TypedModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[RiskAction]:
            return [action]

    actions, rows, audit = model_actions(
        [{"published_at": "2026-01-05T00:00:00+00:00", "headline": "Notice"}],
        {"BTCUSDT": "long"},
        pd.Timestamp("2026-01-05T00:00:00Z"),
        TypedModelService(),
    )

    assert actions == {"BTCUSDT": "reduce_long"}
    assert rows[0]["valid_until"] == action.valid_until
    assert audit[0]["status"] == "validated"


def test_raw_action_audit_never_contains_symbol_or_action_text() -> None:
    class SensitiveModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "api_key",
                    "action": "MUST_NOT_BE_RECORDED",
                    "secret": "MUST_NOT_BE_RECORDED",
                }
            ]

    _, _, audit = model_actions(
        [{"published_at": "2026-01-05T00:00:00+00:00", "headline": "Notice"}],
        {"BTCUSDT": "long"},
        pd.Timestamp("2026-01-05T00:00:00Z"),
        SensitiveModelService(),
    )

    audit_text = " ".join(str(value) for row in audit for value in row.values())
    assert "api_key" not in audit_text
    assert "MUST_NOT_BE_RECORDED" not in audit_text
    assert "sha256" in str(audit[0]["raw_action"])


def test_outer_model_audit_merges_provider_trace_without_validated_empty() -> None:
    class TracedEmptyService:
        def evaluate(self, *args: object, **kwargs: object) -> list[RiskAction]:
            return []

        def attempt_trace(self) -> tuple[dict[str, str], ...]:
            return (
                {
                    "provider": "deepseek",
                    "model": "deepseek-test",
                    "status": "error",
                    "reason": "provider_error",
                    "error": "TimeoutError",
                },
                {
                    "provider": "qwen",
                    "model": "qwen-test",
                    "status": "success",
                    "reason": "provider_success",
                    "error": "",
                },
            )

    _, _, audit = model_actions(
        [{"published_at": "2026-01-05T00:00:00+00:00", "headline": "Notice"}],
        {"BTCUSDT": "long"},
        pd.Timestamp("2026-01-05T00:00:00Z"),
        TracedEmptyService(),
    )

    assert [(row["provider"], row["status"]) for row in audit] == [
        ("deepseek", "error"),
        ("qwen", "success"),
    ]
    assert all(row["status"] != "validated_empty" for row in audit)


def test_validated_action_uses_the_successful_fallback_provider_metadata() -> None:
    action = RiskAction.model_validate(model_action())

    class TracedActionService:
        def evaluate(self, *args: object, **kwargs: object) -> list[RiskAction]:
            return [action]

        def attempt_trace(self) -> tuple[dict[str, str], ...]:
            return (
                {
                    "provider": "deepseek",
                    "model": "deepseek-test",
                    "status": "error",
                    "reason": "provider_error",
                    "error": "TimeoutError",
                },
                {
                    "provider": "qwen",
                    "model": "qwen-test",
                    "status": "success",
                    "reason": "provider_success",
                    "error": "",
                },
            )

    _, _, audit = model_actions(
        [{"published_at": "2026-01-05T00:00:00+00:00", "headline": "Notice"}],
        {"BTCUSDT": "long"},
        pd.Timestamp("2026-01-05T00:00:00Z"),
        TracedActionService(),
    )

    assert [(row["provider"], row["model"], row["status"]) for row in audit] == [
        ("deepseek", "deepseek-test", "error"),
        ("qwen", "qwen-test", "success"),
        ("qwen", "qwen-test", "validated"),
    ]


def test_each_action_keeps_its_provider_across_batches_and_active_replay(
    tmp_path: Path,
) -> None:
    as_of = pd.Timestamp("2026-01-05T00:00:00Z")

    class MutableProvider:
        provider_name = "fixture-provider"

        def __init__(self) -> None:
            self.model_name = "model-a"
            self.prompt_version = "prompt-a"
            self.response = [
                model_action(
                    action="reduce_long",
                    as_of=as_of,
                    valid_hours=12,
                )
            ]

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            return self.response

    provider = MutableProvider()
    service = ModelRiskService(
        ModelConfig(),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )
    model_actions(
        [{"published_at": as_of, "headline": "BTC review"}],
        {"BTCUSDT": "long", "ETHUSDT": "long"},
        as_of,
        service,
    )
    provider.model_name = "model-b"
    provider.prompt_version = "prompt-b"
    provider.response = [
        model_action(
            symbol="ETHUSDT",
            action="block_new",
            as_of=as_of + timedelta(hours=1),
            valid_hours=12,
        )
    ]

    second_actions, _, second_audit = model_actions(
        [{"published_at": as_of + timedelta(hours=1), "headline": "ETH review"}],
        {"BTCUSDT": "long", "ETHUSDT": "long"},
        as_of + timedelta(hours=1),
        service,
    )
    replay_actions, _, replay_audit = model_actions(
        [],
        {"BTCUSDT": "long", "ETHUSDT": "long"},
        as_of + timedelta(hours=2),
        service,
    )
    provider.model_name = "model-c"
    provider.prompt_version = "prompt-c"
    provider.response = [
        model_action(
            action="neutral",
            as_of=as_of + timedelta(hours=3),
            valid_hours=12,
        )
    ]
    replaced_actions, _, replaced_audit = model_actions(
        [{"published_at": as_of + timedelta(hours=3), "headline": "BTC update"}],
        {"BTCUSDT": "long", "ETHUSDT": "long"},
        as_of + timedelta(hours=3),
        service,
    )

    assert second_actions == {
        "BTCUSDT": "reduce_long",
        "ETHUSDT": "block_new",
    }
    assert _validated_action_sources(second_audit) == {
        "reduce_long": ("fixture-provider", "model-a", "prompt-a"),
        "block_new": ("fixture-provider", "model-b", "prompt-b"),
    }
    assert replay_actions == second_actions
    assert _validated_action_sources(replay_audit) == {
        "reduce_long": ("fixture-provider", "model-a", "prompt-a"),
        "block_new": ("fixture-provider", "model-b", "prompt-b"),
    }
    assert replaced_actions == {
        "BTCUSDT": "neutral",
        "ETHUSDT": "block_new",
    }
    assert _validated_action_sources(replaced_audit) == {
        "neutral": ("fixture-provider", "model-c", "prompt-c"),
        "block_new": ("fixture-provider", "model-b", "prompt-b"),
    }


def _validated_action_sources(
    audit: list[dict[str, object]],
) -> dict[object, tuple[object, object, object]]:
    return {
        row["validated_action"]: (
            row["provider"],
            row["model"],
            row["prompt_version"],
        )
        for row in audit
        if row["status"] == "validated"
    }


def test_event_schedule_normalizes_published_at_without_mutating_input() -> None:
    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    published = pd.Timestamp("2026-01-05T00:00:00Z")
    event = {"published_at": published, "headline": "Public notice"}

    schedule = prepare_event_schedule([event], index)
    accepted = schedule.batches[index[0]][0]

    assert accepted is not event
    assert accepted["published_at"] == "2026-01-05T00:00:00+00:00"
    assert event["published_at"] is published


def test_timestamp_event_reaches_http_provider_and_model_audit(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"actions": [model_action(as_of=index[0])]},
                                default=str,
                            )
                        }
                    }
                ]
            },
        )

    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:8080/v1",
        api_key_env=None,
        model="local-test",
        timeout_seconds=1.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        provider_name="local",
    )
    service = ModelRiskService(
        ModelConfig(mode="local"),
        [provider],
        cache_path=tmp_path / "model-cache.jsonl",
    )
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])
    event = {"published_at": index[0], "headline": "Public notice"}

    result = backtest.run_backtest(
        data,
        app_config,
        events=[event],
        model_service=service,
    )

    assert len(requests) == 1
    request_payload = json.loads(requests[0].content)
    provider_input = json.loads(request_payload["messages"][1]["content"])
    assert provider_input["events"][0]["published_at"] == "2026-01-05T00:00:00+00:00"
    assert result.event_audit.iloc[0]["status"] == "accepted"
    assert "validated_empty" not in set(result.model_audit["status"])
    assert {"success", "validated"}.issubset(set(result.model_audit["status"]))
    assert result.model_actions.iloc[0]["action"] == "reduce_long"
    assert isinstance(event["published_at"], pd.Timestamp)


def test_successful_model_call_has_replayable_safe_audit(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class AuditedModelService:
        provider = "fixture-provider"
        model = "fixture-model"
        prompt_version = "fixture-v1"

        def evaluate(
            self,
            events: list[dict[str, object]],
            candidates: dict[str, str],
            as_of: object,
        ) -> list[dict[str, object]]:
            return [model_action(as_of=pd.Timestamp(as_of))]

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])
    events = [
        {
            "published_at": index[0],
            "headline": "Public notice",
            "api_key": "MUST_NOT_BE_RECORDED",
        }
    ]

    first = backtest.run_backtest(
        data,
        app_config,
        events=events,
        model_service=AuditedModelService(),
    )
    force_targets(monkeypatch, [target, target])
    second = backtest.run_backtest(
        data,
        app_config,
        events=events,
        model_service=AuditedModelService(),
    )

    audit = first.model_audit.iloc[0]
    assert audit["provider"] == "fixture-provider"
    assert audit["model"] == "fixture-model"
    assert audit["prompt_version"] == "fixture-v1"
    assert len(audit["input_hash"]) == 64
    assert audit["status"] == "validated"
    assert audit["validated_action"] == "reduce_long"
    assert float(audit["latency_ms"]) >= 0.0
    assert "MUST_NOT_BE_RECORDED" not in first.model_audit.to_string()
    pd.testing.assert_frame_equal(
        first.model_audit.drop(columns="latency_ms"),
        second.model_audit.drop(columns="latency_ms"),
    )


def test_model_input_hash_is_canonical_and_binds_candidates_and_as_of() -> None:
    from crypto_mr.model_audit import model_input_hash

    as_of = pd.Timestamp("2026-01-05T00:00:00Z")
    first_events = [
        {
            "headline": "Notice",
            "published_at": as_of,
            "symbols": ["BTCUSDT"],
        }
    ]
    reordered_events = [
        {
            "symbols": ["BTCUSDT"],
            "published_at": as_of,
            "headline": "Notice",
        }
    ]

    first = model_input_hash(
        first_events,
        {"BTCUSDT": "long", "ETHUSDT": "short"},
        as_of,
    )
    reordered = model_input_hash(
        reordered_events,
        {"ETHUSDT": "short", "BTCUSDT": "long"},
        as_of,
    )

    assert first == reordered
    assert first != model_input_hash(first_events, {"BTCUSDT": "short"}, as_of)
    assert first != model_input_hash(
        first_events,
        {"BTCUSDT": "long", "ETHUSDT": "short"},
        as_of + timedelta(hours=1),
    )


def test_model_exception_is_audited_and_falls_back_to_core_target(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class FailingModelService:
        provider = "fixture-provider"
        model = "fixture-model"
        prompt_version = "fixture-v1"

        def evaluate(self, *args: object, **kwargs: object) -> object:
            raise TimeoutError("private body must not be logged")

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])

    result = backtest.run_backtest(
        data,
        app_config,
        events=[{"published_at": index[0], "headline": "Public notice"}],
        model_service=FailingModelService(),
    )

    audit = result.model_audit.iloc[0]
    assert audit["status"] == "error"
    assert audit["reason"] == "model_call_error"
    assert audit["error"] == "TimeoutError"
    assert "private body" not in result.model_audit.to_string()
    assert result.model_actions.empty
    assert result.target_weights.loc[index[0], "BTCUSDT"] == pytest.approx(0.10)


def test_invalid_model_item_is_audited_without_sensitive_raw_fields(
    monkeypatch: pytest.MonkeyPatch,
    app_config: AppConfig,
) -> None:
    class InvalidModelService:
        def evaluate(self, *args: object, **kwargs: object) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTCUSDT",
                    "action": "increase_long",
                    "secret": "MUST_NOT_BE_RECORDED",
                }
            ]

    index = pd.date_range("2026-01-05", periods=2, freq="h", tz="UTC")
    data = compact_market_data(index)
    target = pd.Series(0.0, index=SYMBOLS)
    target["BTCUSDT"] = 0.10
    force_targets(monkeypatch, [target, target])

    result = backtest.run_backtest(
        data,
        app_config,
        events=[{"published_at": index[0], "headline": "Public notice"}],
        model_service=InvalidModelService(),
    )

    audit = result.model_audit.iloc[0]
    assert audit["provider"] == "unknown-provider"
    assert audit["model"] == "unknown-model"
    assert audit["prompt_version"] == "unknown-prompt-version"
    assert audit["status"] == "invalid"
    assert audit["reason"] == "schema_validation_failed"
    assert audit["validated_action"] == ""
    assert "MUST_NOT_BE_RECORDED" not in result.model_audit.to_string()
    assert result.model_actions.empty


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
        ) -> list[dict[str, object]]:
            action = model_action(as_of=pd.Timestamp(as_of))
            action["reason"] = "scheduled maintenance"
            return [action]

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
