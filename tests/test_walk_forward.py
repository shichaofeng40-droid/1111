from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import crypto_mr.baselines as baselines
import crypto_mr.walk_forward as walk_forward
from crypto_mr.backtest import BacktestOptions, StrategyVariant
from crypto_mr.baselines import (
    BASELINES,
    RANDOM_BASELINE_SEED,
    run_baselines,
    run_random_baseline,
    run_weight_plan,
)
from crypto_mr.data import load_market_directory, write_market_directory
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


def _one_fold_index() -> pd.DatetimeIndex:
    month_starts = pd.date_range(
        "2024-01-01",
        "2025-06-01",
        freq="MS",
        tz="UTC",
    )
    return month_starts.append(pd.DatetimeIndex([pd.Timestamp("2025-06-30T23:00:00Z")]))


def _volatile_turnover_market_data() -> tuple[MarketData, pd.DatetimeIndex, pd.Index]:
    index = pd.date_range("2026-01-01", periods=9, freq="h", tz="UTC")
    symbols = pd.Index(SYMBOLS)
    close = pd.DataFrame(100.0, index=index, columns=symbols)
    close["DOGEUSDT"] = [100.0, 160.0, 65.0, 170.0, 60.0, 165.0, 70.0, 150.0, 100.0]
    open_ = close.shift(1).fillna(close.iloc[0])
    return (
        MarketData(
            open=open_,
            high=pd.DataFrame(
                np.maximum(open_, close) * 1.001,
                index=index,
                columns=symbols,
            ),
            low=pd.DataFrame(
                np.minimum(open_, close) * 0.999,
                index=index,
                columns=symbols,
            ),
            close=close,
            quote_volume=pd.DataFrame(100_000_000.0, index=index, columns=symbols),
            funding_rate=pd.DataFrame(np.nan, index=index, columns=symbols),
        ),
        index,
        symbols,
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


def _selection_result(
    index: pd.DatetimeIndex,
    *,
    bankruptcy_timestamp: pd.Timestamp | None,
    metadata: dict[str, object],
) -> BacktestResult:
    result = _stub_result(index, metadata)
    returns = np.resize(np.array([-0.001, 0.0009]), len(index))
    equity = pd.Series(
        10_000.0 * np.cumprod(1.0 + returns),
        index=index,
        name="equity",
    )
    if bankruptcy_timestamp is not None:
        equity.loc[equity.index >= bankruptcy_timestamp] = 0.0
    symbol_pnl = result.symbol_pnl.copy()
    symbol_pnl["BTCUSDT"] = equity.diff().fillna(equity.iloc[0] - 10_000.0)
    return replace(
        result,
        equity=equity,
        cash=equity.rename("cash"),
        symbol_pnl=symbol_pnl,
        status="bankrupt" if bankruptcy_timestamp is not None else "completed",
        bankrupt=bankruptcy_timestamp is not None,
        termination_reason=("equity_non_positive" if bankruptcy_timestamp is not None else None),
        termination_timestamp=bankruptcy_timestamp,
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


def test_walk_forward_splits_reject_duplicate_and_non_monotonic_indexes() -> None:
    index = pd.date_range("2023-01-01", "2025-01-01", freq="24h", tz="UTC")
    duplicate = index.append(pd.DatetimeIndex([index[10]]))
    non_monotonic = index.take([0, 2, 1, *range(3, len(index))])

    with pytest.raises(ValueError, match="duplicate"):
        make_walk_forward_splits(duplicate)
    with pytest.raises(ValueError, match="monotonic"):
        make_walk_forward_splits(non_monotonic)


@pytest.mark.parametrize(
    ("frame_name", "index_transform", "message"),
    [
        (
            "open",
            lambda index: index.where(np.arange(len(index)) != 2, index[1]),
            "duplicate",
        ),
        (
            "high",
            lambda index: index.take([0, 2, 1, *range(3, len(index))]),
            "monotonic",
        ),
        (
            "low",
            lambda index: pd.date_range(
                start=index[0] + pd.DateOffset(hours=1),
                periods=len(index),
                freq="h",
            ),
            "same index",
        ),
        (
            "funding_rate",
            lambda index: index + pd.DateOffset(minutes=30),
            "subset",
        ),
    ],
)
def test_run_walk_forward_rejects_invalid_market_frame_indexes_before_backtest(
    frame_name: str,
    index_transform,
    message: str,
    app_config,
) -> None:
    index = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
    data = _market_data(index, ("BTCUSDT", "ETHUSDT"))
    bad_frame = getattr(data, frame_name).copy()
    bad_frame.index = index_transform(bad_frame.index)
    bad_data = replace(data, **{frame_name: bad_frame})
    called = False

    def runner(*_: object, **__: object) -> BacktestResult:
        nonlocal called
        called = True
        raise AssertionError("backtest must not be called")

    with pytest.raises(ValueError, match=message):
        run_walk_forward(bad_data, app_config, backtest_runner=runner)
    assert called is False


def test_run_walk_forward_rejects_mismatched_funding_columns_before_backtest(
    app_config,
) -> None:
    index = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
    data = _market_data(index, ("BTCUSDT", "ETHUSDT"))
    funding = data.funding_rate.rename(columns={"ETHUSDT": "SOLUSDT"})
    bad_data = replace(data, funding_rate=funding)
    called = False

    def runner(*_: object, **__: object) -> BacktestResult:
        nonlocal called
        called = True
        raise AssertionError("backtest must not be called")

    with pytest.raises(ValueError, match="same columns"):
        run_walk_forward(bad_data, app_config, backtest_runner=runner)
    assert called is False


def test_loaded_sparse_funding_runs_through_walk_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    root = tmp_path / "market"
    index = pd.date_range(
        "2024-01-01T00:00:00Z",
        "2025-06-30T23:00:00Z",
        freq="h",
        name="timestamp",
    )
    step = np.arange(len(index), dtype=float)
    close = 100.0 * np.exp(0.00001 * step)
    klines = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "quote_volume": 100_000_000.0,
        },
        index=index,
    )
    funding_index = index[::8]
    write_market_directory(
        root,
        "BTCUSDT",
        klines,
        pd.DataFrame({"funding_rate": 0.0001}, index=funding_index),
        downloaded_at="2025-07-01T00:00:00Z",
    )
    loaded = load_market_directory(root)
    seen_indexes: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []

    def runner(sliced: MarketData, cfg, **_: object) -> BacktestResult:
        del cfg
        seen_indexes.append((sliced.funding_rate.index, sliced.close.index))
        assert sliced.funding_rate.index.isin(sliced.close.index).all()
        return _stub_result(sliced.close.index, {})

    monkeypatch.setattr(
        walk_forward,
        "parameter_grid",
        lambda: ({"residual_hours": 24, "scale_hours": 72, "entry_z": 1.5},),
    )
    monkeypatch.setattr(walk_forward, "compute_metrics", lambda result: {"sharpe": 1.0})

    result = run_walk_forward(loaded, app_config, backtest_runner=runner)

    assert len(loaded.funding_rate.index) < len(loaded.close.index)
    assert seen_indexes
    assert all(
        len(sparse_funding_index) < len(close_index)
        for sparse_funding_index, close_index in seen_indexes
    )
    assert result.final_test_result.equity.index[0] == result.folds[-1].split.test_start


def test_run_walk_forward_uses_validation_stability_and_calls_final_test_once(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    index = _one_fold_index()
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
    assert fold.warmup_result.equity.index[0] == fold.split.train_start
    assert fold.warmup_result.equity.index[-1] == fold.split.test_end
    assert result.final_warmup_result is fold.warmup_result
    assert "warmup_result" not in result.to_dict()["folds"][0]


def test_run_walk_forward_updates_only_global_signal_config(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    index = _one_fold_index()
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


def test_walk_forward_disqualifies_train_and_validation_bankruptcies(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    index = _one_fold_index()
    data = _market_data(index, ("BTCUSDT", "ETHUSDT"))
    grid = (
        {"residual_hours": 12, "scale_hours": 72, "entry_z": 1.5},
        {"residual_hours": 24, "scale_hours": 72, "entry_z": 1.5},
        {"residual_hours": 36, "scale_hours": 72, "entry_z": 1.5},
    )

    def runner(sliced: MarketData, cfg, **_: object) -> BacktestResult:
        residual_hours = cfg.signal.residual_hours
        if residual_hours == 12:
            bankruptcy_timestamp = sliced.close.index[10]
        elif residual_hours == 24:
            bankruptcy_timestamp = pd.Timestamp("2025-02-01", tz="UTC")
        else:
            bankruptcy_timestamp = None
        return _selection_result(
            sliced.close.index,
            bankruptcy_timestamp=bankruptcy_timestamp,
            metadata={"residual_hours": residual_hours},
        )

    monkeypatch.setattr(walk_forward, "parameter_grid", lambda: grid)

    result = run_walk_forward(data, app_config, backtest_runner=runner)

    fold = result.folds[0]
    assert fold.selected_params["residual_hours"] == 36
    candidates = {candidate.params["residual_hours"]: candidate for candidate in fold.candidates}
    assert candidates[12].disqualified is True
    assert candidates[12].disqualification_reason == "bankrupt_before_validation_end"
    assert candidates[24].disqualified is True
    assert candidates[24].disqualification_reason == "bankrupt_before_validation_end"
    assert candidates[12].selection_score < candidates[36].selection_score
    assert candidates[24].selection_score < candidates[36].selection_score
    assert candidates[36].disqualified is False
    assert candidates[36].validation_sharpe < 0.0


def test_stable_candidate_selection_rejects_all_unstable_eligible_candidates() -> None:
    grid = (
        {"residual_hours": 12, "scale_hours": 72, "entry_z": 1.5},
        {"residual_hours": 24, "scale_hours": 72, "entry_z": 1.5},
    )
    scores = {walk_forward._parameter_key(params): float("nan") for params in grid}

    with pytest.raises(RuntimeError, match="none.*stable"):
        walk_forward._select_stable_candidate(grid, scores, set())


def test_random_baseline_fixed_permutation_preserves_turnover_counterexample(
    app_config,
) -> None:
    index = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
    symbols = SYMBOLS[:4]
    constant = pd.DataFrame(100.0, index=index, columns=symbols)
    data = MarketData(
        open=constant.copy(),
        high=constant.copy(),
        low=constant.copy(),
        close=constant.copy(),
        quote_volume=pd.DataFrame(100_000_000.0, index=index, columns=symbols),
        funding_rate=pd.DataFrame(np.nan, index=index, columns=symbols),
    )
    targets = pd.DataFrame(np.nan, index=index, columns=symbols)
    for offset in range(9):
        shift = 0.01 if offset % 2 else 0.0
        targets.loc[index[offset]] = [
            0.14 + shift,
            -0.14 - shift,
            0.11 - shift,
            -0.11 + shift,
        ]
    targets.loc[index[9]] = 0.0
    primary = run_weight_plan(data, app_config, targets)

    random_result = run_random_baseline(
        data,
        app_config,
        primary_result=primary,
    )
    repeated_random = run_random_baseline(
        data,
        app_config,
        primary_result=primary,
    )

    primary_targets = primary.target_weights.dropna(how="all").fillna(0.0)
    random_targets = random_result.target_weights.dropna(how="all").fillna(0.0)
    pd.testing.assert_frame_equal(
        random_result.target_weights,
        repeated_random.target_weights,
    )
    pd.testing.assert_series_equal(
        random_result.equity,
        repeated_random.equity,
    )
    pd.testing.assert_series_equal(
        primary_targets.sum(axis=1),
        random_targets.sum(axis=1),
        check_names=False,
        atol=1e-12,
        rtol=1e-12,
    )
    pd.testing.assert_series_equal(
        primary_targets.abs().sum(axis=1),
        random_targets.abs().sum(axis=1),
        check_names=False,
        atol=1e-12,
        rtol=1e-12,
    )
    pd.testing.assert_series_equal(
        primary_targets.diff().abs().sum(axis=1).fillna(0.0),
        random_targets.diff().abs().sum(axis=1).fillna(0.0),
        check_names=False,
        atol=1e-12,
        rtol=1e-12,
    )
    primary_turnover = float(compute_metrics(primary)["turnover"])
    random_turnover = float(compute_metrics(random_result)["turnover"])
    assert random_turnover / primary_turnover == pytest.approx(1.0, rel=0.05)
    assert random_result.metadata["primary_turnover"] == pytest.approx(primary_turnover)
    assert random_result.metadata["random_turnover"] == pytest.approx(random_turnover)
    assert random_result.metadata["turnover_ratio"] == pytest.approx(
        random_turnover / primary_turnover
    )
    assert random_targets.abs().max().max() <= app_config.risk.max_symbol_weight + 1e-12
    assert random_targets.abs().sum(axis=1).max() <= app_config.risk.max_gross_exposure + 1e-12


def test_random_baseline_calibrates_realized_turnover_after_volatile_permutation(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    monkeypatch.setattr(
        baselines,
        "attach_result_audit",
        lambda result, *args, **kwargs: result,
    )
    data, index, symbols = _volatile_turnover_market_data()
    primary_targets = pd.DataFrame(0.0, index=index, columns=symbols)
    primary_targets["XRPUSDT"] = 0.10
    primary_targets["SUIUSDT"] = -0.10
    primary = run_weight_plan(data, app_config, primary_targets)
    base_plan, permutation = baselines._random_turnover_plan(
        index,
        symbols,
        primary,
        app_config,
    )
    uncalibrated = run_weight_plan(data, app_config, base_plan)

    primary_turnover = float(compute_metrics(primary)["turnover"])
    uncalibrated_turnover = float(compute_metrics(uncalibrated)["turnover"])
    assert permutation["XRPUSDT"] == "DOGEUSDT"
    assert primary_turnover == pytest.approx(0.2028, abs=0.003)
    assert uncalibrated_turnover == pytest.approx(0.81875, abs=0.02)

    result = run_random_baseline(
        data,
        app_config,
        primary_result=primary,
    )
    repeated = run_random_baseline(
        data,
        app_config,
        primary_result=primary,
    )

    actual_turnover = float(compute_metrics(result)["turnover"])
    assert abs(actual_turnover / primary_turnover - 1.0) <= 0.02
    assert result.metadata["target_turnover"] == pytest.approx(primary_turnover)
    assert result.metadata["actual_turnover"] == pytest.approx(actual_turnover)
    assert result.metadata["ratio"] == pytest.approx(actual_turnover / primary_turnover)
    assert result.metadata["scale"] > 0.0
    assert 1 <= result.metadata["iterations"] <= 6
    assert result.metadata["matched"] is True
    pd.testing.assert_frame_equal(result.target_weights, repeated.target_weights)
    pd.testing.assert_series_equal(result.equity, repeated.equity)
    scheduled = result.target_weights.dropna(how="all").fillna(0.0)
    assert np.allclose(scheduled.sum(axis=1), 0.0, atol=1e-12)
    assert scheduled.abs().max().max() <= app_config.risk.max_symbol_weight + 1e-12
    assert scheduled.abs().sum(axis=1).max() <= app_config.risk.max_gross_exposure + 1e-12


def test_random_baseline_zero_primary_turnover_stays_zero(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    monkeypatch.setattr(
        baselines,
        "attach_result_audit",
        lambda result, *args, **kwargs: result,
    )
    index = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    data = _market_data(index)
    zero_targets = pd.DataFrame(0.0, index=index, columns=SYMBOLS)
    primary = run_weight_plan(data, app_config, zero_targets)

    result = run_random_baseline(
        data,
        app_config,
        primary_result=primary,
    )

    assert compute_metrics(primary)["turnover"] == 0.0
    assert compute_metrics(result)["turnover"] == 0.0
    assert result.metadata["target_turnover"] == 0.0
    assert result.metadata["actual_turnover"] == 0.0
    assert result.metadata["ratio"] == 1.0
    assert result.metadata["scale"] == 0.0
    assert result.metadata["iterations"] == 1
    assert result.metadata["matched"] is True


def test_random_baseline_uses_seeded_high_turnover_plan_when_fixed_plan_is_capped(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    monkeypatch.setattr(
        baselines,
        "attach_result_audit",
        lambda result, *args, **kwargs: result,
    )
    data, index, symbols = _volatile_turnover_market_data()
    primary_targets = pd.DataFrame(0.0, index=index, columns=symbols)
    primary_targets["DOGEUSDT"] = 0.10
    primary_targets["BTCUSDT"] = -0.10
    primary = run_weight_plan(data, app_config, primary_targets)
    fixed_plan, permutation = baselines._random_turnover_plan(
        index,
        symbols,
        primary,
        app_config,
    )
    fixed = run_weight_plan(data, app_config, fixed_plan)

    target_turnover = float(compute_metrics(primary)["turnover"])
    assert permutation["DOGEUSDT"] == "SUIUSDT"
    assert compute_metrics(fixed)["turnover"] < target_turnover * 0.5

    result = run_random_baseline(
        data,
        app_config,
        primary_result=primary,
    )

    actual_turnover = float(compute_metrics(result)["turnover"])
    assert abs(actual_turnover / target_turnover - 1.0) <= 0.05
    assert result.metadata["calibration_plan"] == "high_turnover"
    assert result.metadata["matched"] is True
    assert result.metadata["iterations"] <= 6
    scheduled = result.target_weights.dropna(how="all").fillna(0.0)
    assert np.allclose(scheduled.sum(axis=1), 0.0, atol=1e-12)
    assert scheduled.abs().max().max() <= app_config.risk.max_symbol_weight + 1e-12
    assert scheduled.abs().sum(axis=1).max() <= app_config.risk.max_gross_exposure + 1e-12


def test_five_baselines_are_independent_cost_aware_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    app_config,
) -> None:
    index = pd.date_range("2026-01-01", periods=4_400, freq="h", tz="UTC")
    baseline_symbols = SYMBOLS[:4]
    data = _market_data(index, baseline_symbols)
    primary = _stub_result(index, {})
    ablation_calls: list[tuple[object, BacktestOptions, pd.DatetimeIndex]] = []
    plan_calls: list[str] = []

    def fake_weight_plan(
        sliced: MarketData,
        cfg,
        targets: pd.DataFrame,
        *,
        initial_equity: float = 10_000.0,
        metadata: dict[str, object],
    ) -> BacktestResult:
        del targets
        assert cfg.model.mode == "off"
        name = str(metadata["baseline"])
        plan_calls.append(name)
        return _stub_result(
            sliced.close.index,
            {"initial_equity": initial_equity, **metadata},
        )

    def fake_random_baseline(
        sliced: MarketData,
        cfg,
        *,
        primary_result: BacktestResult,
        initial_equity: float = 10_000.0,
    ) -> BacktestResult:
        del primary_result
        assert cfg.model.mode == "off"
        plan_calls.append("random_long_short_same_turnover")
        return _stub_result(
            sliced.close.index,
            {
                "initial_equity": initial_equity,
                "baseline": "random_long_short_same_turnover",
                "seed": RANDOM_BASELINE_SEED,
                "primary_turnover": 1.0,
                "random_turnover": 1.0,
                "turnover_ratio": 1.0,
            },
        )

    def fake_backtest(
        sliced: MarketData,
        cfg,
        initial_equity: float = 10_000.0,
        *,
        options: BacktestOptions,
        **kwargs: object,
    ) -> BacktestResult:
        assert not kwargs
        assert cfg.model.mode == "off"
        assert options.model_filter_enabled is False
        ablation_calls.append((cfg, options, sliced.close.index))
        return _stub_result(
            sliced.close.index,
            {
                "initial_equity": initial_equity,
                "strategy_variant": options.variant.value,
                "model_filter_enabled": options.model_filter_enabled,
            },
        )

    monkeypatch.setattr(baselines, "run_backtest", fake_backtest)
    monkeypatch.setattr(baselines, "run_weight_plan", fake_weight_plan)
    monkeypatch.setattr(baselines, "run_random_baseline", fake_random_baseline)

    first = run_baselines(data, app_config, primary_result=primary)

    assert tuple(first) == BASELINES
    assert len({id(value) for value in first.values()}) == 5
    assert all(result.metadata["baseline"] == name for name, result in first.items())
    assert first["random_long_short_same_turnover"].metadata["seed"] == RANDOM_BASELINE_SEED
    assert plan_calls == [
        "equal_weight_buy_hold",
        "btc_eth_buy_hold",
        "random_long_short_same_turnover",
    ]
    assert [call[1].variant for call in ablation_calls] == [
        StrategyVariant.MEAN_REVERSION_WITHOUT_TREND_FILTER,
        StrategyVariant.TREND_FILTER_WITHOUT_MEAN_REVERSION,
    ]
    assert all(call[2][0] == index[0] for call in ablation_calls)
    assert all(len(call[2]) >= app_config.universe.listing_days * 24 for call in ablation_calls)
    assert all(
        first[variant.value].metadata["strategy_variant"] == variant.value
        for variant in (
            StrategyVariant.MEAN_REVERSION_WITHOUT_TREND_FILTER,
            StrategyVariant.TREND_FILTER_WITHOUT_MEAN_REVERSION,
        )
    )
    assert first["random_long_short_same_turnover"].metadata["turnover_ratio"] == 1.0


def test_baseline_api_requires_primary_result_for_turnover_matching(
    app_config,
) -> None:
    data = _market_data(pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC"))
    with pytest.raises(ValueError, match="primary_result"):
        run_baselines(data, app_config, primary_result=None)
