from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from crypto_mr.backtest import run_backtest
from crypto_mr.baselines import BASELINES, run_baselines
from crypto_mr.config import AppConfig
from crypto_mr.metrics import compute_metrics, slice_backtest_result
from crypto_mr.types import BacktestResult, MarketData


GRID_LEVELS = {
    "residual_hours": (12, 24, 36),
    "scale_hours": (48, 72, 96),
    "entry_z": (1.25, 1.5, 1.75),
}
STABILITY_MAX_SHARPE_DROP = 0.5
DISQUALIFIED_SCORE = -float(np.finfo(float).max)


@dataclass(frozen=True)
class WalkForwardSplit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def to_dict(self) -> dict[str, str]:
        return {
            field: getattr(self, field).isoformat()
            for field in (
                "train_start",
                "train_end",
                "validation_start",
                "validation_end",
                "test_start",
                "test_end",
            )
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    params: dict[str, float | int]
    validation_metrics: dict[str, object]
    validation_sharpe: float
    selection_score: float
    neighbor_median_sharpe: float
    stable: bool
    disqualified: bool
    disqualification_reason: str | None
    selected: bool
    selection_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "params": dict(self.params),
            "validation_metrics": self.validation_metrics,
            "validation_sharpe": self.validation_sharpe,
            "selection_score": self.selection_score,
            "neighbor_median_sharpe": self.neighbor_median_sharpe,
            "stable": self.stable,
            "disqualified": self.disqualified,
            "disqualification_reason": self.disqualification_reason,
            "selected": self.selected,
            "selection_reason": self.selection_reason,
        }


@dataclass(frozen=True)
class WalkForwardFoldResult:
    split: WalkForwardSplit
    candidates: tuple[CandidateEvaluation, ...]
    selected_params: dict[str, float | int]
    test_metrics: dict[str, object]
    test_result: BacktestResult
    warmup_result: BacktestResult | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split.to_dict(),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selected_params": dict(self.selected_params),
            "test_metrics": self.test_metrics,
        }


@dataclass(frozen=True)
class WalkForwardResult:
    folds: tuple[WalkForwardFoldResult, ...]
    final_selected_params: dict[str, float | int]
    final_test_metrics: dict[str, object]

    @property
    def final_test_result(self) -> BacktestResult:
        return self.folds[-1].test_result

    @property
    def final_warmup_result(self) -> BacktestResult:
        warmup_result = self.folds[-1].warmup_result
        if warmup_result is None:
            raise RuntimeError("final fold warmup result is unavailable")
        return warmup_result

    def to_dict(self) -> dict[str, object]:
        return {
            "folds": [fold.to_dict() for fold in self.folds],
            "final_selected_params": dict(self.final_selected_params),
            "final_test_metrics": self.final_test_metrics,
        }


BacktestRunner = Callable[..., BacktestResult]

__all__ = (
    "BASELINES",
    "CandidateEvaluation",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "WalkForwardSplit",
    "make_walk_forward_splits",
    "parameter_grid",
    "run_baselines",
    "run_walk_forward",
)


def parameter_grid() -> tuple[dict[str, float | int], ...]:
    return tuple(
        {
            "residual_hours": residual_hours,
            "scale_hours": scale_hours,
            "entry_z": entry_z,
        }
        for residual_hours, scale_hours, entry_z in product(
            GRID_LEVELS["residual_hours"],
            GRID_LEVELS["scale_hours"],
            GRID_LEVELS["entry_z"],
        )
    )


def make_walk_forward_splits(
    index: pd.DatetimeIndex,
) -> tuple[WalkForwardSplit, ...]:
    normalized = _normalized_index(index)
    if normalized.empty:
        return ()
    first = normalized[0]
    anchor = pd.Timestamp(year=first.year, month=first.month, day=1, tz="UTC")
    if first > anchor:
        anchor += pd.DateOffset(months=1)
    last = normalized[-1]
    splits: list[WalkForwardSplit] = []
    while True:
        validation_start = anchor + pd.DateOffset(months=12)
        test_start = validation_start + pd.DateOffset(months=3)
        test_end_exclusive = test_start + pd.DateOffset(months=3)
        if last < test_end_exclusive - pd.offsets.Hour(1):
            break
        train_values = normalized[(normalized >= anchor) & (normalized < validation_start)]
        validation_values = normalized[(normalized >= validation_start) & (normalized < test_start)]
        test_values = normalized[(normalized >= test_start) & (normalized < test_end_exclusive)]
        if train_values.empty or validation_values.empty or test_values.empty:
            break
        splits.append(
            WalkForwardSplit(
                train_start=anchor,
                train_end=train_values[-1],
                validation_start=validation_start,
                validation_end=validation_values[-1],
                test_start=test_start,
                test_end=test_values[-1],
            )
        )
        anchor += pd.DateOffset(months=3)
    return tuple(splits)


def run_walk_forward(
    market_data: MarketData,
    cfg: AppConfig,
    *,
    initial_equity: float = 10_000.0,
    backtest_runner: BacktestRunner = run_backtest,
) -> WalkForwardResult:
    market_index = _validated_market_index(market_data)
    splits = make_walk_forward_splits(market_index)
    if not splits:
        raise ValueError("at least 18 complete calendar months are required")
    folds: list[WalkForwardFoldResult] = []
    grid = parameter_grid()
    for split in splits:
        visible_validation_data = _slice_market_data(
            market_data,
            split.train_start,
            split.validation_end,
        )
        metrics_by_params: dict[tuple[float | int, ...], dict[str, object]] = {}
        validation_sharpe_by_params: dict[tuple[float | int, ...], float] = {}
        sharpe_by_params: dict[tuple[float | int, ...], float] = {}
        disqualified: set[tuple[float | int, ...]] = set()
        for params in grid:
            candidate_cfg = _config_with_signal_params(cfg, params)
            validation_run = backtest_runner(
                visible_validation_data,
                candidate_cfg,
                initial_equity=initial_equity,
            )
            validation_only = slice_backtest_result(
                validation_run,
                split.validation_start,
                split.validation_end,
            )
            validation_metrics = compute_metrics(validation_only)
            key = _parameter_key(params)
            metrics_by_params[key] = validation_metrics
            validation_sharpe = _finite_score(validation_metrics.get("sharpe", 0.0))
            validation_sharpe_by_params[key] = validation_sharpe
            if _bankrupt_by(validation_run, split.validation_end):
                disqualified.add(key)
                sharpe_by_params[key] = DISQUALIFIED_SCORE
            else:
                sharpe_by_params[key] = validation_sharpe

        selection = _select_stable_candidate(grid, sharpe_by_params, disqualified)
        selected_key = _parameter_key(selection)
        candidates = tuple(
            CandidateEvaluation(
                params=dict(params),
                validation_metrics=metrics_by_params[_parameter_key(params)],
                validation_sharpe=validation_sharpe_by_params[_parameter_key(params)],
                selection_score=sharpe_by_params[_parameter_key(params)],
                neighbor_median_sharpe=_neighbor_median(
                    params,
                    sharpe_by_params,
                    disqualified,
                ),
                stable=_is_stable(params, sharpe_by_params, disqualified),
                disqualified=_parameter_key(params) in disqualified,
                disqualification_reason=(
                    "bankrupt_before_validation_end"
                    if _parameter_key(params) in disqualified
                    else None
                ),
                selected=_parameter_key(params) == selected_key,
                selection_reason=_selection_reason(
                    params,
                    selected_key,
                    sharpe_by_params,
                    disqualified,
                ),
            )
            for params in grid
        )

        selected_cfg = _config_with_signal_params(cfg, selection)
        visible_test_data = _slice_market_data(
            market_data,
            split.train_start,
            split.test_end,
        )
        test_run = backtest_runner(
            visible_test_data,
            selected_cfg,
            initial_equity=initial_equity,
        )
        test_only = slice_backtest_result(test_run, split.test_start, split.test_end)
        test_metrics = compute_metrics(test_only)
        folds.append(
            WalkForwardFoldResult(
                split=split,
                candidates=candidates,
                selected_params=dict(selection),
                test_metrics=test_metrics,
                test_result=test_only,
                warmup_result=test_run,
            )
        )
    final = folds[-1]
    return WalkForwardResult(
        folds=tuple(folds),
        final_selected_params=dict(final.selected_params),
        final_test_metrics=final.test_metrics,
    )


def _select_stable_candidate(
    grid: tuple[dict[str, float | int], ...],
    scores: dict[tuple[float | int, ...], float],
    disqualified: set[tuple[float | int, ...]],
) -> dict[str, float | int]:
    eligible = [params for params in grid if _parameter_key(params) not in disqualified]
    if not eligible:
        raise RuntimeError("all validation candidates were bankrupt before validation_end")
    stable = [params for params in eligible if _is_stable(params, scores, disqualified)]
    if not stable:
        raise RuntimeError("eligible validation candidates exist but none are stable")
    return max(
        stable,
        key=lambda params: (
            scores[_parameter_key(params)],
            _neighbor_median(params, scores, disqualified),
            tuple(-GRID_LEVELS[key].index(params[key]) for key in GRID_LEVELS),
        ),
    )


def _is_stable(
    params: dict[str, float | int],
    scores: dict[tuple[float | int, ...], float],
    disqualified: set[tuple[float | int, ...]],
) -> bool:
    if _parameter_key(params) in disqualified:
        return False
    score = scores[_parameter_key(params)]
    neighbor_median = _neighbor_median(params, scores, disqualified)
    return bool(
        np.isfinite(score)
        and np.isfinite(neighbor_median)
        and neighbor_median >= score - STABILITY_MAX_SHARPE_DROP
    )


def _neighbor_median(
    params: dict[str, float | int],
    scores: dict[tuple[float | int, ...], float],
    disqualified: set[tuple[float | int, ...]],
) -> float:
    values = [
        scores[key]
        for key in scores
        if key not in disqualified and _grid_distance(_params_from_key(key), params) == 1
    ]
    return _finite_score(float(np.median(values)) if values else scores[_parameter_key(params)])


def _selection_reason(
    params: dict[str, float | int],
    selected_key: tuple[float | int, ...],
    scores: dict[tuple[float | int, ...], float],
    disqualified: set[tuple[float | int, ...]],
) -> str:
    key = _parameter_key(params)
    if key in disqualified:
        return "disqualified_bankrupt_before_validation_end"
    if key == selected_key:
        return "highest_validation_sharpe_among_stable_neighbors"
    return (
        "stable_not_selected" if _is_stable(params, scores, disqualified) else "unstable_neighbors"
    )


def _config_with_signal_params(
    cfg: AppConfig,
    params: dict[str, float | int],
) -> AppConfig:
    signal = cfg.signal.model_copy(update=params)
    return cfg.model_copy(update={"signal": signal})


def _slice_market_data(
    market_data: MarketData,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> MarketData:
    start = _utc_timestamp(start)
    end = _utc_timestamp(end)
    frames: dict[str, pd.DataFrame] = {}
    for name in ("open", "high", "low", "close", "quote_volume", "funding_rate"):
        frame = getattr(market_data, name).copy()
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{name} must use a timezone-aware DatetimeIndex")
        frame.index = frame.index.tz_convert("UTC")
        frames[name] = frame.loc[(frame.index >= start) & (frame.index <= end)]
    return MarketData(**frames)


def _normalized_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a DatetimeIndex")
    if index.tz is None:
        raise ValueError("index must be timezone-aware")
    normalized = pd.DatetimeIndex(index.tz_convert("UTC"))
    if normalized.has_duplicates:
        raise ValueError("index must not contain duplicate timestamps")
    if not normalized.is_monotonic_increasing:
        raise ValueError("index must be monotonic increasing")
    return normalized


def _validated_market_index(market_data: MarketData) -> pd.DatetimeIndex:
    reference: pd.DatetimeIndex | None = None
    reference_columns: pd.Index | None = None
    for name in ("open", "high", "low", "close", "quote_volume"):
        frame = getattr(market_data, name)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a DataFrame")
        try:
            normalized = _normalized_index(frame.index)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{name} {error}") from error
        if reference is None:
            reference = normalized
            reference_columns = frame.columns
        elif not normalized.equals(reference):
            raise ValueError(f"{name} must use the same index as open")
        elif not frame.columns.equals(reference_columns):
            raise ValueError(f"{name} must use the same columns as open")
    if reference is None or reference_columns is None:
        raise ValueError("market data has no frames")

    funding = market_data.funding_rate
    if not isinstance(funding, pd.DataFrame):
        raise TypeError("funding_rate must be a DataFrame")
    try:
        funding_index = _normalized_index(funding.index)
    except (TypeError, ValueError) as error:
        raise type(error)(f"funding_rate {error}") from error
    if not funding.columns.equals(reference_columns):
        raise ValueError("funding_rate must use the same columns as open")
    if not funding_index.isin(reference).all():
        raise ValueError("funding_rate timestamps must be a subset of the market index")
    return reference


def _parameter_key(params: dict[str, float | int]) -> tuple[float | int, ...]:
    return tuple(params[key] for key in GRID_LEVELS)


def _params_from_key(key: tuple[float | int, ...]) -> dict[str, float | int]:
    return dict(zip(GRID_LEVELS, key, strict=True))


def _grid_distance(
    left: dict[str, float | int],
    right: dict[str, float | int],
) -> int:
    return sum(
        abs(GRID_LEVELS[key].index(left[key]) - GRID_LEVELS[key].index(right[key]))
        for key in GRID_LEVELS
    )


def _finite_score(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return -float(np.finfo(float).max)
    return number if np.isfinite(number) else -float(np.finfo(float).max)


def _bankrupt_by(result: BacktestResult, end: pd.Timestamp) -> bool:
    if not result.bankrupt:
        return False
    if result.termination_timestamp is None:
        return True
    return _utc_timestamp(pd.Timestamp(result.termination_timestamp)) <= _utc_timestamp(end)


def _utc_timestamp(timestamp: pd.Timestamp) -> pd.Timestamp:
    return (
        timestamp.tz_convert("UTC")
        if timestamp.tzinfo is not None
        else timestamp.tz_localize("UTC")
    )
