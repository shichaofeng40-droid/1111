import numpy as np
import pandas as pd
import pytest

import crypto_mr.walk_forward as walk_forward
from crypto_mr.baselines import (
    BASELINES,
    RANDOM_BASELINE_SEED,
    run_baselines,
    run_random_baseline,
    run_weight_plan,
)
from crypto_mr.metrics import compute_metrics
from crypto_mr.types import BacktestResult, MarketData
from crypto_mr.walk_forward import make_walk_forward_splits, parameter_grid, run_walk_forward


SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "SUIUSDT",
)


def _market_data(
    index: pd.DatetimeIndex,
    symbols: tuple[str, ...] = SYMBOLS,
) -> MarketData:
    step = np.arange(len(index), dtype=float)
    close = pd.DataFrame(
        {
            symbol: (100.0 + rank * 12.0)
            * np.exp(
                0.0003 * step * (1.0 if rank % 2 == 0 else -0.6)
                + 0.02 * np.sin(step / (3.0 + rank))
            )
            for rank, symbol in enumerate(symbols)
        },
        index=index,
    )
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.DataFrame(np.maximum(open_, close) * 1.002, index=index, columns=symbols)
    low = pd.DataFrame(np.minimum(open_, close) * 0.998, index=index, columns=symbols)
    funding = pd.DataFrame(np.nan, index=index, columns=symbols)
    funding.iloc[::8] = 0.0001
    return MarketData(
        open=open_,
        high=high,
        low=low,
        close=close,
        quote_volume=pd.DataFrame(100_000_000.0, index=index, columns=symbols),
        funding_rate=funding,
    )


def _stub_result(index: pd.DatetimeIndex, metadata: dict[str, object]) -> BacktestResult:
    symbols = pd.Index(["BTCUSDT", "ETHUSDT"])
    zero = pd.DataFrame(0.0, index=index, columns=symbols)
    return BacktestResult(
        equity=pd.Series(10_000.0, index=index, name="equity"),
        weights=zero.copy(),
        trades=pd.DataFrame(),
        funding=pd.DataFrame(),
        universe=pd.DataFrame(),
        cash=pd.Series(10_000.0, index=index, name="cash"),
        quantities=zero.copy(),
        target_weights=zero.copy(),
        rejected_orders=pd.DataFrame(),
        model_actions=pd.DataFrame(),
        model_audit=pd.DataFrame(),
        event_audit=pd.DataFrame(),
        account_events=pd.DataFrame(),
        status="completed",
        bankrupt=False,
        termination_reason=None,
        termination_timestamp=None,
        pnl=pd.DataFrame(),
        symbol_pnl=zero.copy(),
        market_returns=zero.copy(),
        metadata={"initial_equity": 10_000.0, **metadata},
    )


def test_parameter_grid_is_pre_registered_27_global_combinations() -> None:
    grid = parameter_grid()

    assert len(grid) == 27
    assert len({tuple(sorted(item.items())) for item in grid}) == 27
    assert {item["residual_hours"] for item in grid} == {12, 24, 36}
    assert {item["scale_hours"] for item in grid} == {48, 72, 96}
    assert {item["entry_z"] for item in grid} == {1.25, 1.5, 1.75}
    assert all(set(item) == {"residual_hours", "scale_hours", "entry_z"} for item in grid)


def test_walk_forward_uses_calendar_months_utc_and_non_overlapping_periods() -> None:
    raw = pd.date_range("2023-01-01", "2026-07-01", freq="6h", tz="Asia/Shanghai")
    raw = raw.append(pd.DatetimeIndex([raw[50], raw[10]]))

    splits = make_walk_forward_splits(raw)

    assert splits
    for split in splits:
        assert split.train_start.tzinfo is not None
        assert str(split.train_start.tzinfo) == "UTC"
        assert split.train_start.day == split.validation_start.day == split.test_start.day == 1
        assert split.train_start.hour == split.validation_start.hour == split.test_start.hour == 0
        assert split.train_end < split.validation_start
        assert split.validation_end < split.test_start
        assert split.test_end <= raw.tz_convert("UTC").max()
        assert split.validation_start == split.train_start + pd.DateOffset(months=12)
        assert split.test_start == split.validation_start + pd.DateOffset(months=3)
    assert all(
        later.train_start == earlier.train_start + pd.DateOffset(months=3)
        for earlier, later in zip(splits, splits[1:], strict=False)
    )


def test_walk_forward_short_empty_and_naive_indexes_have_explicit_behavior() -> None:
    assert make_walk_forward_splits(pd.DatetimeIndex([], tz="UTC")) == ()
    short = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC")
    assert make_walk_forward_splits(short) == ()
    with pytest.raises(ValueError, match="timezone"):
        make_walk_forward_splits(pd.date_range("2024-01-01", periods=20_000, freq="h"))


def test_run_walk_forward_uses_validation_stability_and_calls_final_test_once(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    index = pd.date_range("2024-01-01", "2025-07-01", freq="12h", tz="UTC")
    data = _market_data(index, ("BTCUSDT", "ETHUSDT"))
    calls: list[dict[str, object]] = []

    def fake_runner(
        sliced: MarketData,
        cfg,
        initial_equity: float = 10_000.0,
        **_: object,
    ) -> BacktestResult:
        params = {
            "residual_hours": cfg.signal.residual_hours,
            "scale_hours": cfg.signal.scale_hours,
            "entry_z": cfg.signal.entry_z,
        }
        calls.append({"end": sliced.close.index.max(), **params})
        return _stub_result(
            sliced.close.index,
            {"params": params, "initial_equity": initial_equity},
        )

    levels = {
        "residual_hours": (12, 24, 36),
        "scale_hours": (48, 72, 96),
        "entry_z": (1.25, 1.5, 1.75),
    }
    center = {"residual_hours": 24, "scale_hours": 72, "entry_z": 1.5}
    corner = {"residual_hours": 12, "scale_hours": 48, "entry_z": 1.25}

    def grid_distance(left: dict[str, object], right: dict[str, object]) -> int:
        return sum(
            abs(levels[key].index(left[key]) - levels[key].index(right[key])) for key in levels
        )

    def fake_metrics(result: BacktestResult) -> dict[str, object]:
        params = result.metadata["params"]
        if params == corner:
            score = 3.0
        elif grid_distance(params, corner) == 1:
            score = -5.0
        elif params == center:
            score = 2.0
        elif grid_distance(params, center) == 1:
            score = 1.9
        else:
            score = 0.5
        return {"sharpe": score}

    monkeypatch.setattr(walk_forward, "compute_metrics", fake_metrics)

    result = run_walk_forward(
        data,
        app_config,
        backtest_runner=fake_runner,
    )

    assert len(result.folds) == 1
    fold = result.folds[0]
    assert fold.selected_params == center
    selected = [candidate for candidate in fold.candidates if candidate.selected]
    assert len(selected) == 1
    assert selected[0].stable is True
    assert "stable" in selected[0].selection_reason
    assert len(calls) == 28
    final_calls = [call for call in calls if call["end"] > fold.split.validation_end]
    assert len(final_calls) == 1
    assert final_calls[0]["end"] <= fold.split.test_end
    assert result.final_test_metrics == {"sharpe": 2.0}
    assert result.to_dict()["final_selected_params"] == center


def test_run_walk_forward_updates_only_global_signal_config(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    index = pd.date_range("2024-01-01", "2025-07-01", freq="12h", tz="UTC")
    data = _market_data(index, ("BTCUSDT", "ETHUSDT"))
    seen: list[object] = []

    def runner(sliced: MarketData, cfg, **_: object) -> BacktestResult:
        seen.append(cfg)
        assert not hasattr(cfg, "per_symbol")
        assert cfg.universe is app_config.universe
        assert cfg.risk is app_config.risk
        return _stub_result(
            sliced.close.index,
            {
                "params": {
                    "residual_hours": cfg.signal.residual_hours,
                    "scale_hours": cfg.signal.scale_hours,
                    "entry_z": cfg.signal.entry_z,
                }
            },
        )

    monkeypatch.setattr(
        walk_forward,
        "compute_metrics",
        lambda result: {"sharpe": float(result.metadata["params"]["residual_hours"])},
    )

    run_walk_forward(data, app_config, backtest_runner=runner)

    assert seen
    assert all(cfg.signal is not app_config.signal for cfg in seen)


def test_five_baselines_are_independent_cost_aware_and_deterministic(
    app_config,
) -> None:
    index = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    baseline_symbols = SYMBOLS[:4]
    base_data = _market_data(index, baseline_symbols)
    step = np.arange(len(index), dtype=float)
    close = base_data.close.copy()
    for rank, symbol in enumerate(baseline_symbols):
        direction = 1.0 if rank % 2 == 0 else -1.0
        close[symbol] *= np.exp(direction * 0.02 * step)
    open_ = close.shift(1).fillna(close.iloc[0])
    data = MarketData(
        open=open_,
        high=pd.DataFrame(
            np.maximum(open_, close) * 1.002,
            index=index,
            columns=baseline_symbols,
        ),
        low=pd.DataFrame(
            np.minimum(open_, close) * 0.998,
            index=index,
            columns=baseline_symbols,
        ),
        close=close,
        quote_volume=base_data.quote_volume,
        funding_rate=base_data.funding_rate,
    )
    cfg = app_config.model_copy(
        update={
            "signal": app_config.signal.model_copy(
                update={
                    "beta_hours": 2,
                    "residual_hours": 2,
                    "scale_hours": 2,
                    "entry_z": 0.05,
                    "fast_ma_hours": 2,
                    "slow_ma_hours": 3,
                }
            ),
            "risk": app_config.risk.model_copy(
                update={
                    "min_positions_per_side": 1,
                    "max_positions_per_side": 2,
                }
            ),
        }
    )
    primary_targets = pd.DataFrame(np.nan, index=index, columns=baseline_symbols)
    for offset in range(0, len(index) - 1, 3):
        sign = 1.0 if (offset // 3) % 2 == 0 else -1.0
        primary_targets.loc[index[offset]] = [
            0.25 * sign,
            -0.25 * sign,
            0.25 * sign,
            -0.25 * sign,
        ]
    primary = run_weight_plan(data, cfg, primary_targets)

    first = run_baselines(data, cfg, primary_result=primary)
    second_random = run_random_baseline(data, cfg, primary_result=primary)

    assert tuple(first) == BASELINES
    assert len({id(value) for value in first.values()}) == 5
    assert all(result.metadata["baseline"] == name for name, result in first.items())
    assert first["random_long_short_same_turnover"].metadata["seed"] == RANDOM_BASELINE_SEED
    pd.testing.assert_frame_equal(
        first["random_long_short_same_turnover"].target_weights,
        second_random.target_weights,
    )
    pd.testing.assert_series_equal(
        first["random_long_short_same_turnover"].equity,
        second_random.equity,
    )
    random_targets = first["random_long_short_same_turnover"].target_weights.dropna(how="all")
    assert np.allclose(random_targets.fillna(0.0).sum(axis=1), 0.0, atol=1e-12)
    assert first["equal_weight_buy_hold"].trades["timestamp"].min() == index[1]
    assert all(not result.trades.empty for result in first.values())
    assert all(compute_metrics(result)["fees"] > 0.0 for result in first.values())
    assert all(compute_metrics(result)["slippage"] > 0.0 for result in first.values())
    assert not first["mean_reversion_without_trend_filter"].equity.equals(
        first["trend_filter_without_mean_reversion"].equity
    )
    primary_turnover = float(compute_metrics(primary)["turnover"])
    random_turnover = float(compute_metrics(first["random_long_short_same_turnover"])["turnover"])
    assert 0.25 <= random_turnover / primary_turnover <= 2.0


def test_baseline_api_requires_primary_result_for_turnover_matching(
    app_config,
) -> None:
    data = _market_data(pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC"))
    with pytest.raises(ValueError, match="primary_result"):
        run_baselines(data, app_config, primary_result=None)
