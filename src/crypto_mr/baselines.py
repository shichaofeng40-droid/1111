from collections.abc import Mapping
from dataclasses import replace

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
_ACCOUNT_EVENT_COLUMNS = ("timestamp", "stage", "symbol", "event", "reason")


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
    result = run_weight_plan(
        market_data,
        cfg,
        plan,
        initial_equity=initial_equity,
        metadata={
            "baseline": "random_long_short_same_turnover",
            "seed": RANDOM_BASELINE_SEED,
            "symbol_permutation": permutation,
        },
    )
    primary_turnover = float(compute_metrics(primary_result)["turnover"])
    random_turnover = float(compute_metrics(result)["turnover"])
    turnover_ratio = (
        random_turnover / primary_turnover
        if primary_turnover > 0.0
        else 1.0
        if random_turnover == 0.0
        else float(np.finfo(float).max)
    )
    return replace(
        result,
        metadata={
            **result.metadata,
            "primary_turnover": primary_turnover,
            "random_turnover": random_turnover,
            "turnover_ratio": turnover_ratio,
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
    primary_targets = primary_result.target_weights.copy()
    if not isinstance(primary_targets.index, pd.DatetimeIndex) or primary_targets.index.tz is None:
        raise ValueError("primary target weights must use a timezone-aware DatetimeIndex")
    primary_targets.index = primary_targets.index.tz_convert("UTC")
    primary_targets = primary_targets.reindex(index=index, columns=symbols)
    for signal_time, row in primary_targets.iterrows():
        if row.isna().all():
            continue
        values = pd.to_numeric(row, errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError("primary scheduled target weights must be finite")
        permuted = pd.Series(
            values.to_numpy(dtype=float),
            index=destination_symbols,
            dtype=float,
        )
        if permuted.abs().max() > cfg.risk.max_symbol_weight + 1e-12:
            raise ValueError("primary target exceeds max_symbol_weight")
        if permuted.abs().sum() > cfg.risk.max_gross_exposure + 1e-12:
            raise ValueError("primary target exceeds max_gross_exposure")
        plan.loc[signal_time] = permuted.reindex(symbols)
    return plan, permutation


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
