import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from crypto_mr.baselines import run_weight_plan
from crypto_mr.metrics import (
    METRIC_KEYS,
    compute_metrics,
    max_drawdown,
    sharpe_ratio,
    slice_backtest_result,
)
from crypto_mr.types import BacktestResult, MarketData


SYMBOLS = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT")


def _empty_frame(index: pd.DatetimeIndex, columns: tuple[str, ...] = SYMBOLS) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=index, columns=columns)


def _result_with_episode_ledgers() -> BacktestResult:
    index = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    symbol_pnl = pd.DataFrame(
        {
            "BTCUSDT": [2.0, 1.0, -0.5, 0.0],
            "ETHUSDT": [0.0, 0.0, 0.0, 5.0],
            "XRPUSDT": 0.0,
            "DOGEUSDT": 0.0,
        },
        index=index,
    )
    equity = 100.0 + symbol_pnl.sum(axis=1).cumsum()
    quantities = _empty_frame(index)
    quantities["BTCUSDT"] = [1.0, 1.0, 0.0, 0.0]
    quantities["ETHUSDT"] = [0.0, 0.0, -1.0, -1.0]
    pnl = pd.DataFrame(
        [
            {
                "timestamp": index[0],
                "symbol": "BTCUSDT",
                "side": "long",
                "price_pnl": 2.7,
                "fee_pnl": -0.5,
                "slippage_pnl": -0.2,
                "funding_pnl": 0.0,
                "write_off_pnl": 0.0,
                "reconciliation_pnl": 0.0,
                "net_pnl": 2.0,
            },
            {
                "timestamp": index[1],
                "symbol": "BTCUSDT",
                "side": "long",
                "price_pnl": 1.0,
                "fee_pnl": 0.0,
                "slippage_pnl": 0.0,
                "funding_pnl": 0.0,
                "write_off_pnl": 0.0,
                "reconciliation_pnl": 0.0,
                "net_pnl": 1.0,
            },
            {
                "timestamp": index[2],
                "symbol": "BTCUSDT",
                "side": "long",
                "price_pnl": 0.0,
                "fee_pnl": -0.4,
                "slippage_pnl": -0.1,
                "funding_pnl": 0.0,
                "write_off_pnl": 0.0,
                "reconciliation_pnl": 0.0,
                "net_pnl": -0.5,
            },
            {
                "timestamp": index[3],
                "symbol": "ETHUSDT",
                "side": "short",
                "price_pnl": 5.0,
                "fee_pnl": 0.0,
                "slippage_pnl": 0.0,
                "funding_pnl": 0.0,
                "write_off_pnl": 0.0,
                "reconciliation_pnl": 0.0,
                "net_pnl": 5.0,
            },
        ]
    )
    trades = pd.DataFrame(
        [
            {
                "timestamp": index[0],
                "symbol": "BTCUSDT",
                "quantity": 1.0,
                "execution_price": 100.2,
                "fee": 0.5,
                "slippage": 0.2,
            },
            {
                "timestamp": index[2],
                "symbol": "BTCUSDT",
                "quantity": -1.0,
                "execution_price": 101.9,
                "fee": 0.4,
                "slippage": 0.1,
            },
        ]
    )
    funding = pd.DataFrame(
        [
            {
                "timestamp": index[1],
                "symbol": "BTCUSDT",
                "rate": 0.001,
                "weight": 0.1,
                "cashflow": -0.25,
            }
        ]
    )
    return BacktestResult(
        equity=equity.rename("equity"),
        weights=_empty_frame(index),
        trades=trades,
        funding=funding,
        universe=pd.DataFrame(),
        cash=equity.rename("cash"),
        quantities=quantities,
        target_weights=_empty_frame(index),
        rejected_orders=pd.DataFrame(),
        model_actions=pd.DataFrame(),
        model_audit=pd.DataFrame(),
        event_audit=pd.DataFrame(),
        account_events=pd.DataFrame(),
        status="completed",
        bankrupt=False,
        termination_reason=None,
        termination_timestamp=None,
        pnl=pnl,
        symbol_pnl=symbol_pnl,
        market_returns=_empty_frame(index),
        metadata={"initial_equity": 100.0},
    )


def _bankruptcy_result(
    index: pd.DatetimeIndex,
    termination_position: int,
) -> BacktestResult:
    zero = _empty_frame(index)
    equity = pd.Series(100.0, index=index, name="equity")
    equity.iloc[termination_position:] = 0.0
    symbol_pnl = zero.copy()
    symbol_pnl["BTCUSDT"] = equity.diff().fillna(equity.iloc[0] - 100.0)
    return BacktestResult(
        equity=equity,
        weights=zero.copy(),
        trades=pd.DataFrame(),
        funding=pd.DataFrame(),
        universe=pd.DataFrame(),
        cash=equity.rename("cash"),
        quantities=zero.copy(),
        target_weights=zero.copy(),
        rejected_orders=pd.DataFrame(),
        model_actions=pd.DataFrame(),
        model_audit=pd.DataFrame(),
        event_audit=pd.DataFrame(),
        account_events=pd.DataFrame(),
        status="bankrupt",
        bankrupt=True,
        termination_reason="equity_non_positive",
        termination_timestamp=index[termination_position],
        pnl=pd.DataFrame(),
        symbol_pnl=symbol_pnl,
        market_returns=zero.copy(),
        metadata={"initial_equity": 100.0},
    )


def _market_data(hours: int = 10) -> MarketData:
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    step = np.arange(hours, dtype=float)
    close = pd.DataFrame(
        {
            "BTCUSDT": 100.0 + step,
            "ETHUSDT": 120.0 - 0.5 * step,
            "XRPUSDT": 10.0 + np.sin(step),
            "DOGEUSDT": 5.0 - 0.1 * np.cos(step),
        },
        index=index,
    )
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.DataFrame(np.maximum(open_, close) * 1.001, index=index, columns=SYMBOLS)
    low = pd.DataFrame(np.minimum(open_, close) * 0.999, index=index, columns=SYMBOLS)
    funding = pd.DataFrame(np.nan, index=index, columns=SYMBOLS)
    funding.loc[index[4], ["BTCUSDT", "ETHUSDT"]] = [0.001, -0.001]
    return MarketData(
        open=open_,
        high=high,
        low=low,
        close=close,
        quote_volume=pd.DataFrame(100_000_000.0, index=index, columns=SYMBOLS),
        funding_rate=funding,
    )


def test_max_drawdown_uses_running_peak_and_bankruptcy_boundary() -> None:
    assert max_drawdown(pd.Series([100.0, 120.0, 90.0, 108.0])) == pytest.approx(-0.25)
    assert max_drawdown(pd.Series([100.0, 0.0])) == -1.0
    assert max_drawdown(pd.Series(dtype=float)) == 0.0


def test_hourly_sharpe_annualizes_with_8760_and_handles_invalid_values() -> None:
    returns = pd.Series([0.001, 0.002, -0.001, 0.003])
    expected = returns.mean() / returns.std(ddof=1) * (8760**0.5)
    assert sharpe_ratio(returns) == pytest.approx(expected)
    assert sharpe_ratio(pd.Series([0.0, 0.0, np.nan, np.inf])) == 0.0


def test_metrics_report_total_loss_when_bankruptcy_precedes_report_window() -> None:
    index = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    result = _bankruptcy_result(index, termination_position=1)

    sliced = slice_backtest_result(result, index[4], index[7])
    metrics = compute_metrics(sliced)

    assert sliced.metadata["original_initial_equity"] == 100.0
    assert sliced.metadata["pre_window_bankruptcy"] is True
    assert metrics["annual_return"] == -1.0
    assert metrics["max_drawdown"] == -1.0
    assert metrics["sharpe"] < 0.0
    assert metrics["bankrupt"] is True


def test_metrics_report_total_loss_when_bankruptcy_occurs_inside_report_window() -> None:
    index = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    result = _bankruptcy_result(index, termination_position=5)

    sliced = slice_backtest_result(result, index[3], index[7])
    metrics = compute_metrics(sliced)

    assert sliced.metadata["pre_window_bankruptcy"] is False
    assert metrics["annual_return"] == -1.0
    assert metrics["max_drawdown"] == -1.0
    assert metrics["sharpe"] < 0.0
    assert metrics["bankrupt"] is True


def test_normal_negative_return_is_not_reported_as_bankruptcy() -> None:
    result = _result_with_episode_ledgers()
    equity = pd.Series(
        [100.0, 99.999, 99.9975, 99.997],
        index=result.equity.index,
        name="equity",
    )
    result = replace(
        result,
        equity=equity,
        cash=equity.rename("cash"),
        symbol_pnl=pd.DataFrame(
            {
                "BTCUSDT": [0.0, -0.001, -0.0015, -0.0005],
                "ETHUSDT": 0.0,
                "XRPUSDT": 0.0,
                "DOGEUSDT": 0.0,
            },
            index=equity.index,
        ),
        pnl=pd.DataFrame(),
    )

    metrics = compute_metrics(result)

    assert -1.0 < metrics["annual_return"] < 0.0
    assert -1.0 < metrics["max_drawdown"] < 0.0
    assert metrics["sharpe"] < 0.0
    assert metrics["bankrupt"] is False


def test_compute_metrics_uses_completed_position_episodes_only() -> None:
    metrics = compute_metrics(_result_with_episode_ledgers())

    assert tuple(key for key in METRIC_KEYS if key in metrics) == METRIC_KEYS
    assert metrics["average_holding_hours"] == pytest.approx(2.0)
    assert metrics["win_rate"] == 1.0
    assert metrics["net_profit_per_trade"] == pytest.approx(2.5)
    assert metrics["closed_trades"] == 1
    assert metrics["open_episodes"] == 1
    assert metrics["long_pnl"] == pytest.approx(2.5)
    assert metrics["short_pnl"] == pytest.approx(5.0)
    assert metrics["fees"] == pytest.approx(0.9)
    assert metrics["slippage"] == pytest.approx(0.3)
    assert metrics["funding"] == pytest.approx(-0.25)


def test_symbol_contribution_beta_and_json_output_are_finite() -> None:
    result = _result_with_episode_ledgers()
    hourly_returns = pd.Series([0.01, -0.005, 0.002, 0.004], index=result.equity.index)
    equity = 100.0 * (1.0 + hourly_returns).cumprod()
    increments = equity.diff()
    increments.iloc[0] = equity.iloc[0] - 100.0
    symbol_pnl = _empty_frame(result.equity.index)
    symbol_pnl["BTCUSDT"] = increments
    market_returns = result.market_returns.copy()
    market_returns["BTCUSDT"] = hourly_returns
    market_returns["ETHUSDT"] = hourly_returns * 2.0
    pnl = pd.DataFrame(
        {
            "timestamp": result.equity.index,
            "symbol": "BTCUSDT",
            "side": "long",
            "price_pnl": increments.to_numpy(),
            "fee_pnl": 0.0,
            "slippage_pnl": 0.0,
            "funding_pnl": 0.0,
            "write_off_pnl": 0.0,
            "reconciliation_pnl": 0.0,
            "net_pnl": increments.to_numpy(),
        }
    )
    result = replace(
        result,
        equity=equity.rename("equity"),
        symbol_pnl=symbol_pnl,
        market_returns=market_returns,
        pnl=pnl,
    )

    metrics = compute_metrics(result)

    assert metrics["symbol_pnl"]["BTCUSDT"] == pytest.approx(float(increments.sum()))
    assert metrics["btc_beta"] == pytest.approx(1.0)
    assert metrics["eth_beta"] == pytest.approx(0.5)
    assert metrics["concentration_warning"] is True
    json.dumps(metrics, allow_nan=False)


def test_weight_plan_pnl_audit_reconciles_equity_and_costs(
    app_config,
) -> None:
    data = _market_data()
    targets = pd.DataFrame(np.nan, index=data.close.index, columns=SYMBOLS)
    targets.loc[data.close.index[0]] = [0.5, -0.5, 0.0, 0.0]
    targets.loc[data.close.index[6]] = 0.0

    result = run_weight_plan(data, app_config, targets, initial_equity=10_000.0)

    expected = result.equity.diff()
    expected.iloc[0] = result.equity.iloc[0] - 10_000.0
    pd.testing.assert_series_equal(
        result.symbol_pnl.sum(axis=1),
        expected,
        check_names=False,
        atol=1e-9,
        rtol=1e-9,
    )
    component_total = (
        result.pnl.groupby("timestamp")["net_pnl"]
        .sum()
        .reindex(result.equity.index, fill_value=0.0)
    )
    pd.testing.assert_series_equal(
        component_total,
        expected,
        check_names=False,
        atol=1e-9,
        rtol=1e-9,
    )
    metrics = compute_metrics(result)
    assert metrics["fees"] > 0.0
    assert metrics["slippage"] > 0.0
    assert metrics["pnl_reconciled"] is True


def test_bankrupt_metrics_never_emit_nan_or_infinity() -> None:
    result = _result_with_episode_ledgers()
    result.equity[:] = [100.0, 50.0, 0.0, 0.0]
    result.symbol_pnl[:] = 0.0
    result.symbol_pnl.loc[result.equity.index[1], "BTCUSDT"] = -50.0
    result.symbol_pnl.loc[result.equity.index[2], "BTCUSDT"] = -50.0

    metrics = compute_metrics(result)

    assert metrics["annual_return"] == -1.0
    assert metrics["max_drawdown"] == -1.0
    json.dumps(metrics, allow_nan=False)
