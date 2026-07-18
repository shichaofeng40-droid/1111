from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from crypto_mr.backtest import BacktestOptions, StrategyVariant, run_backtest
from crypto_mr.config import AppConfig
from crypto_mr.execution import (
    FUNDING_COLUMNS,
    REJECTED_ORDER_COLUMNS,
    TRADE_COLUMNS,
    process_account_bar,
    trade_rows,
)
from crypto_mr.metrics import compute_metrics
from crypto_mr.result_audit import PNL_COLUMNS, attach_result_audit
from crypto_mr.types import BacktestResult, MarketData


BASELINES = (
    "equal_weight_buy_hold",
    "btc_eth_buy_hold",
    "random_long_short_same_turnover",
    "mean_reversion_without_trend_filter",
    "trend_filter_without_mean_reversion",
)
RANDOM_BASELINE_SEED = 20260717
TURNOVER_CALIBRATION_MAX_RUNS = 6
TURNOVER_DESIRED_RELATIVE_ERROR = 0.02
TURNOVER_MAX_RELATIVE_ERROR = 0.05
_ACCOUNT_EVENT_COLUMNS = ("timestamp", "stage", "symbol", "event", "reason")


@dataclass(frozen=True)
class _TurnoverCalibration:
    result: BacktestResult
    actual_turnover: float
    scale: float
    iterations: int
    plan_kind: str


def run_weight_plan(
    market_data: MarketData,
    cfg: AppConfig,
    target_weights: pd.DataFrame,
    *,
    initial_equity: float = 10_000.0,
    metadata: Mapping[str, object] | None = None,
) -> BacktestResult:
    """Execute a causal close-target plan at the next hourly open."""
    data, index, symbols = _aligned_market_data(market_data)
    if not np.isfinite(initial_equity) or initial_equity <= 0.0:
        raise ValueError("initial_equity must be finite and positive")
    targets = target_weights.copy()
    if not isinstance(targets.index, pd.DatetimeIndex) or targets.index.tz is None:
        raise ValueError("target_weights must use a timezone-aware DatetimeIndex")
    targets.index = targets.index.tz_convert("UTC")
    targets = targets.reindex(index=index, columns=symbols)

    zero = pd.Series(0.0, index=symbols, dtype=float)
    nan_target = pd.Series(np.nan, index=symbols, dtype=float)
    cash = float(initial_equity)
    quantities = zero.copy()
    pending_target: pd.Series | None = None
    equity_values: list[float] = []
    cash_values: list[float] = []
    weight_rows: list[pd.Series] = []
    quantity_rows: list[pd.Series] = []
    target_rows: list[pd.Series] = []
    trades_ledger: list[dict[str, object]] = []
    funding_ledger: list[dict[str, object]] = []
    rejected_orders: list[dict[str, object]] = []
    account_events: list[dict[str, object]] = []
    bankrupt = False
    termination_reason: str | None = None
    termination_timestamp = None

    for offset, timestamp in enumerate(index):
        if bankrupt:
            equity_values.append(0.0)
            cash_values.append(0.0)
            weight_rows.append(zero.rename(timestamp))
            quantity_rows.append(zero.rename(timestamp))
            target_rows.append(nan_target.rename(timestamp))
            continue

        accounting = process_account_bar(
            timestamp=timestamp,
            cash=cash,
            current_quantities=quantities,
            pending_target=pending_target,
            open_prices=data.open.iloc[offset],
            high_prices=data.high.iloc[offset],
            low_prices=data.low.iloc[offset],
            close_prices=data.close.iloc[offset],
            funding_rates=data.funding_rate.iloc[offset],
            costs=cfg.costs,
            symbols=symbols,
        )
        pending_target = None
        trades_ledger.extend(trade_rows(accounting.trades))
        funding_ledger.extend(accounting.funding_rows)
        rejected_orders.extend(accounting.rejected_orders)
        if accounting.termination is not None:
            bankrupt = True
            termination_reason = accounting.termination.reason
            termination_timestamp = timestamp.to_pydatetime()
            cash = 0.0
            quantities = zero.copy()
            for symbol in accounting.termination.affected_symbols or ("",):
                account_events.append(
                    {
                        "timestamp": timestamp,
                        "stage": accounting.termination.stage,
                        "symbol": symbol,
                        "event": "conservative_write_off",
                        "reason": accounting.termination.reason,
                    }
                )
            equity = 0.0
            weights = zero.copy()
        else:
            cash = accounting.cash
            quantities = accounting.quantities
            equity = accounting.equity
            weights = accounting.weights

        scheduled = _scheduled_target(targets.iloc[offset], symbols)
        if not bankrupt and scheduled is not None:
            pending_target = scheduled
        equity_values.append(float(equity))
        cash_values.append(float(cash))
        weight_rows.append(weights.rename(timestamp))
        quantity_rows.append(quantities.rename(timestamp))
        target_rows.append((scheduled if scheduled is not None else nan_target).rename(timestamp))

    result = BacktestResult(
        equity=pd.Series(equity_values, index=index, name="equity", dtype=float),
        weights=pd.DataFrame(weight_rows, index=index, columns=symbols, dtype=float),
        trades=pd.DataFrame(trades_ledger, columns=TRADE_COLUMNS),
        funding=pd.DataFrame(funding_ledger, columns=FUNDING_COLUMNS),
        universe=pd.DataFrame(),
        cash=pd.Series(cash_values, index=index, name="cash", dtype=float),
        quantities=pd.DataFrame(quantity_rows, index=index, columns=symbols, dtype=float),
        target_weights=pd.DataFrame(target_rows, index=index, columns=symbols, dtype=float),
        rejected_orders=pd.DataFrame(rejected_orders, columns=REJECTED_ORDER_COLUMNS),
        model_actions=pd.DataFrame(),
        model_audit=pd.DataFrame(),
        event_audit=pd.DataFrame(),
        account_events=pd.DataFrame(account_events, columns=_ACCOUNT_EVENT_COLUMNS),
        status="bankrupt" if bankrupt else "completed",
        bankrupt=bankrupt,
        termination_reason=termination_reason,
        termination_timestamp=termination_timestamp,
        pnl=pd.DataFrame(columns=PNL_COLUMNS),
        symbol_pnl=pd.DataFrame(0.0, index=index, columns=symbols),
        market_returns=pd.DataFrame(index=index, columns=symbols, dtype=float),
        metadata={"initial_equity": float(initial_equity), **dict(metadata or {})},
    )
    return attach_result_audit(
        result,
        data,
        initial_equity=initial_equity,
    )


def run_baselines(
    market_data: MarketData,
    cfg: AppConfig,
    *,
    primary_result: BacktestResult | None,
    initial_equity: float = 10_000.0,
) -> dict[str, BacktestResult]:
    if primary_result is None:
        raise ValueError("primary_result is required to match random baseline turnover")
    _, index, symbols = _aligned_market_data(market_data)
    baseline_cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"mode": "off"})})
    plans = {
        "equal_weight_buy_hold": _equal_weight_plan(index, symbols),
        "btc_eth_buy_hold": _btc_eth_plan(index, symbols),
    }
    results: dict[str, BacktestResult] = {}
    for name in BASELINES:
        if name == "random_long_short_same_turnover":
            results[name] = run_random_baseline(
                market_data,
                baseline_cfg,
                primary_result=primary_result,
                initial_equity=initial_equity,
            )
            continue
        if name in plans:
            results[name] = run_weight_plan(
                market_data,
                baseline_cfg,
                plans[name],
                initial_equity=initial_equity,
                metadata={"baseline": name},
            )
            continue
        variant = StrategyVariant(name)
        ablation = run_backtest(
            market_data,
            baseline_cfg,
            initial_equity=initial_equity,
            options=BacktestOptions(
                variant=variant,
                model_filter_enabled=False,
            ),
        )
        results[name] = replace(
            ablation,
            metadata={**ablation.metadata, "baseline": name},
        )
    return results


def run_random_baseline(
    market_data: MarketData,
    cfg: AppConfig,
    *,
    primary_result: BacktestResult,
    initial_equity: float = 10_000.0,
) -> BacktestResult:
    _, index, symbols = _aligned_market_data(market_data)
    plan, permutation = _random_turnover_plan(index, symbols, primary_result, cfg)
    target_turnover = float(compute_metrics(primary_result)["turnover"])
    calibration = _calibrate_random_turnover(
        market_data,
        cfg,
        plan,
        primary_result,
        target_turnover,
        initial_equity=initial_equity,
    )
    ratio = calibration.actual_turnover / target_turnover if target_turnover > 0.0 else 1.0
    return replace(
        calibration.result,
        metadata={
            **calibration.result.metadata,
            "baseline": "random_long_short_same_turnover",
            "seed": RANDOM_BASELINE_SEED,
            "symbol_permutation": permutation,
            "target_turnover": target_turnover,
            "actual_turnover": calibration.actual_turnover,
            "ratio": ratio,
            "scale": calibration.scale,
            "iterations": calibration.iterations,
            "matched": True,
            "calibration_plan": calibration.plan_kind,
            "primary_turnover": target_turnover,
            "random_turnover": calibration.actual_turnover,
            "turnover_ratio": ratio,
        },
    )


def _equal_weight_plan(index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    plan = _empty_plan(index, symbols)
    if len(index) and len(symbols):
        plan.loc[index[0]] = 1.0 / len(symbols)
    return plan


def _btc_eth_plan(index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    plan = _empty_plan(index, symbols)
    selected = [symbol for symbol in ("BTCUSDT", "ETHUSDT") if symbol in symbols]
    if len(index) and selected:
        plan.loc[index[0]] = 0.0
        plan.loc[index[0], selected] = 1.0 / len(selected)
    return plan


def _random_turnover_plan(
    index: pd.DatetimeIndex,
    symbols: pd.Index,
    primary_result: BacktestResult,
    cfg: AppConfig,
) -> tuple[pd.DataFrame, dict[str, str]]:
    plan = _empty_plan(index, symbols)
    if len(symbols) < 2:
        return plan, {}
    rng = np.random.default_rng(RANDOM_BASELINE_SEED)
    destination_symbols = pd.Index(rng.permutation(symbols.to_numpy()), dtype="object")
    permutation = {
        str(source): str(destination)
        for source, destination in zip(symbols, destination_symbols, strict=True)
    }
    primary_targets = _aligned_primary_targets(index, symbols, primary_result)
    for signal_time, row in primary_targets.iterrows():
        if row.isna().all():
            continue
        values = _validated_target_row(row)
        permuted = pd.Series(
            values.to_numpy(dtype=float),
            index=destination_symbols,
            dtype=float,
        )
        _validate_plan_row(permuted, cfg)
        plan.loc[signal_time] = permuted.reindex(symbols)
    return plan, permutation


def _high_turnover_plan(
    index: pd.DatetimeIndex,
    symbols: pd.Index,
    primary_result: BacktestResult,
    cfg: AppConfig,
) -> pd.DataFrame:
    plan = _empty_plan(index, symbols)
    if len(symbols) < 2:
        return plan
    rng = np.random.default_rng(RANDOM_BASELINE_SEED)
    previous_destinations: pd.Index | None = None
    primary_targets = _aligned_primary_targets(index, symbols, primary_result)
    for signal_time, row in primary_targets.iterrows():
        if row.isna().all():
            continue
        values = _validated_target_row(row)
        destinations = pd.Index(rng.permutation(symbols.to_numpy()), dtype="object")
        if previous_destinations is not None and destinations.equals(previous_destinations):
            destinations = pd.Index(np.roll(destinations.to_numpy(), 1), dtype="object")
        previous_destinations = destinations
        permuted = pd.Series(
            values.to_numpy(dtype=float),
            index=destinations,
            dtype=float,
        )
        _validate_plan_row(permuted, cfg)
        plan.loc[signal_time] = permuted.reindex(symbols)
    return plan


def _aligned_primary_targets(
    index: pd.DatetimeIndex,
    symbols: pd.Index,
    primary_result: BacktestResult,
) -> pd.DataFrame:
    primary_targets = primary_result.target_weights.copy()
    if not isinstance(primary_targets.index, pd.DatetimeIndex) or primary_targets.index.tz is None:
        raise ValueError("primary target weights must use a timezone-aware DatetimeIndex")
    primary_targets.index = primary_targets.index.tz_convert("UTC")
    return primary_targets.reindex(index=index, columns=symbols)


def _validated_target_row(row: pd.Series) -> pd.Series:
    values = pd.to_numeric(row, errors="coerce")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("primary scheduled target weights must be finite")
    return values.astype(float)


def _validate_plan_row(row: pd.Series, cfg: AppConfig) -> None:
    if row.abs().max() > cfg.risk.max_symbol_weight + 1e-12:
        raise ValueError("primary target exceeds max_symbol_weight")
    if row.abs().sum() > cfg.risk.max_gross_exposure + 1e-12:
        raise ValueError("primary target exceeds max_gross_exposure")
    if abs(float(row.sum())) > cfg.risk.max_net_exposure + 1e-12:
        raise ValueError("primary target exceeds max_net_exposure")


def _calibrate_random_turnover(
    market_data: MarketData,
    cfg: AppConfig,
    base_plan: pd.DataFrame,
    primary_result: BacktestResult,
    target_turnover: float,
    *,
    initial_equity: float,
) -> _TurnoverCalibration:
    if not np.isfinite(target_turnover) or target_turnover < 0.0:
        raise ValueError("primary turnover must be finite and non-negative")

    cache: dict[tuple[str, float], tuple[BacktestResult, float]] = {}
    runs = 0

    def evaluate(
        plan_kind: str,
        plan: pd.DataFrame,
        scale: float,
    ) -> tuple[BacktestResult, float, float]:
        nonlocal runs
        normalized_scale = float(np.clip(scale, 0.0, _plan_scale_limit(plan, cfg)))
        cache_key = (plan_kind, round(normalized_scale, 12))
        if cache_key in cache:
            cached_result, cached_turnover = cache[cache_key]
            return cached_result, cached_turnover, normalized_scale
        if runs >= TURNOVER_CALIBRATION_MAX_RUNS:
            raise RuntimeError("random turnover calibration exhausted its run budget")
        result = run_weight_plan(
            market_data,
            cfg,
            _scaled_plan(plan, normalized_scale),
            initial_equity=initial_equity,
            metadata={
                "baseline": "random_long_short_same_turnover",
                "seed": RANDOM_BASELINE_SEED,
            },
        )
        turnover = float(compute_metrics(result)["turnover"])
        runs += 1
        cache[cache_key] = (result, turnover)
        return result, turnover, normalized_scale

    if target_turnover == 0.0:
        result, actual, scale = evaluate("fixed_permutation", base_plan, 0.0)
        return _TurnoverCalibration(result, actual, scale, runs, "fixed_permutation")

    best: tuple[float, BacktestResult, float, float, str] | None = None
    for plan_kind in ("fixed_permutation", "high_turnover"):
        calibration_plan = (
            base_plan
            if plan_kind == "fixed_permutation"
            else _high_turnover_plan(
                base_plan.index,
                base_plan.columns,
                primary_result,
                cfg,
            )
        )
        limit = _plan_scale_limit(calibration_plan, cfg)
        if limit <= 0.0:
            continue
        scale = min(1.0, limit) if plan_kind == "fixed_permutation" else limit
        while runs < TURNOVER_CALIBRATION_MAX_RUNS:
            result, turnover, scale = evaluate(plan_kind, calibration_plan, scale)
            error = _turnover_error(turnover, target_turnover)
            if best is None or error < best[0]:
                best = (error, result, turnover, scale, plan_kind)
            if error <= TURNOVER_DESIRED_RELATIVE_ERROR:
                return _TurnoverCalibration(result, turnover, scale, runs, plan_kind)
            next_scale = (
                limit
                if turnover <= 0.0
                else float(np.clip(scale * target_turnover / turnover, 0.0, limit))
            )
            if abs(next_scale - scale) <= 1e-10:
                break
            scale = next_scale
        if best is not None and best[0] <= TURNOVER_MAX_RELATIVE_ERROR:
            break

    if best is None or best[0] > TURNOVER_MAX_RELATIVE_ERROR:
        raise RuntimeError("random baseline turnover could not be matched within 5%")
    _, best_result, best_turnover, best_scale, best_kind = best
    return _TurnoverCalibration(best_result, best_turnover, best_scale, runs, best_kind)


def _scaled_plan(plan: pd.DataFrame, scale: float) -> pd.DataFrame:
    return plan * float(scale)


def _plan_scale_limit(plan: pd.DataFrame, cfg: AppConfig) -> float:
    scheduled = plan.dropna(how="all")
    if scheduled.empty:
        return 0.0
    values = scheduled.fillna(0.0).abs()
    max_symbol = float(values.max(axis=None))
    max_gross = float(values.sum(axis=1).max())
    max_net = float(scheduled.fillna(0.0).sum(axis=1).abs().max())
    if max_symbol <= 0.0 or max_gross <= 0.0:
        return 0.0
    limits = [
        cfg.risk.max_symbol_weight / max_symbol,
        cfg.risk.max_gross_exposure / max_gross,
    ]
    if max_net > 0.0:
        limits.append(cfg.risk.max_net_exposure / max_net)
    return max(0.0, min(limits))


def _turnover_error(actual: float, target: float) -> float:
    if target <= 0.0:
        return 0.0 if actual == 0.0 else float(np.finfo(float).max)
    return abs(actual / target - 1.0)


def _empty_plan(index: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=symbols, dtype=float)


def _scheduled_target(row: pd.Series, symbols: pd.Index) -> pd.Series | None:
    if row.isna().all():
        return None
    if row.isna().any():
        raise ValueError("scheduled target rows must specify every symbol")
    numeric = pd.to_numeric(row, errors="coerce")
    if not np.isfinite(numeric).all():
        raise ValueError("scheduled target weights must be finite")
    return numeric.reindex(symbols).astype(float)


def _aligned_market_data(
    market_data: MarketData,
) -> tuple[MarketData, pd.DatetimeIndex, pd.Index]:
    close = market_data.close
    if (
        not isinstance(close, pd.DataFrame)
        or close.empty
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.tz is None
        or close.index.has_duplicates
        or not close.index.is_monotonic_increasing
    ):
        raise ValueError("market data must use a non-empty ordered timezone-aware index")
    index = close.index.tz_convert("UTC")
    symbols = pd.Index(close.columns.astype(str), dtype="object")
    frames = {}
    for name in ("open", "high", "low", "close", "quote_volume", "funding_rate"):
        frame = getattr(market_data, name).copy()
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{name} must use a timezone-aware DatetimeIndex")
        frame.index = frame.index.tz_convert("UTC")
        frame = frame.reindex(index=index, columns=close.columns)
        frame.columns = symbols
        frames[name] = frame
    return MarketData(**frames), index, symbols
