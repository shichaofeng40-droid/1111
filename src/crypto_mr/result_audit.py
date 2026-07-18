from dataclasses import replace

import numpy as np
import pandas as pd

from crypto_mr.types import BacktestResult, MarketData


PNL_COLUMNS = (
    "timestamp",
    "symbol",
    "side",
    "price_pnl",
    "fee_pnl",
    "slippage_pnl",
    "funding_pnl",
    "write_off_pnl",
    "reconciliation_pnl",
    "net_pnl",
)
_COMPONENT_COLUMNS = PNL_COLUMNS[3:-1]


def attach_result_audit(
    result: BacktestResult,
    market_data: MarketData,
    *,
    initial_equity: float,
    metadata: dict[str, object] | None = None,
) -> BacktestResult:
    """Attach vectorized hourly PnL whose symbol sum equals each equity change."""
    index = result.equity.index
    symbols = result.quantities.columns
    open_prices = _numeric_frame(market_data.open, index, symbols)
    close_prices = _numeric_frame(market_data.close, index, symbols)
    quantities = _numeric_frame(result.quantities, index, symbols).fillna(0.0)
    previous_quantities = quantities.shift(1, fill_value=0.0)

    gap_pnl = previous_quantities.mul(open_prices.sub(close_prices.shift(1))).fillna(0.0)
    intrabar_pnl = quantities.mul(close_prices.sub(open_prices)).fillna(0.0)
    termination = _termination_timestamp(result)
    if termination is not None and termination in index:
        gap_pnl.loc[termination] = 0.0
        intrabar_pnl.loc[termination] = 0.0

    fee_cost = _ledger_matrix(result.trades, "fee", index, symbols)
    slippage_cost = _ledger_matrix(result.trades, "slippage", index, symbols)
    funding_pnl = _ledger_matrix(result.funding, "cashflow", index, symbols)
    symbol_pnl = gap_pnl + intrabar_pnl - fee_cost - slippage_cost + funding_pnl

    expected_change = pd.to_numeric(result.equity, errors="coerce").diff()
    if not expected_change.empty:
        expected_change.iloc[0] = float(result.equity.iloc[0]) - float(initial_equity)
    residual = expected_change.sub(symbol_pnl.sum(axis=1)).fillna(0.0)
    residual_rows = _apply_residuals(
        symbol_pnl,
        residual,
        previous_quantities,
        quantities,
        result.trades,
        termination,
    )

    if not np.allclose(
        symbol_pnl.sum(axis=1).to_numpy(dtype=float),
        expected_change.to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9,
        equal_nan=False,
    ):
        raise AssertionError("hourly symbol PnL does not reconcile to equity")

    component_rows = [
        _matrix_rows(gap_pnl, previous_quantities, "price_pnl"),
        _matrix_rows(intrabar_pnl, quantities, "price_pnl"),
        _trade_cost_rows(result.trades, previous_quantities),
        _funding_rows(result.funding, quantities),
        pd.DataFrame(residual_rows, columns=PNL_COLUMNS[:-1]),
    ]
    nonempty = [frame for frame in component_rows if not frame.empty]
    if nonempty:
        raw = pd.concat(nonempty, ignore_index=True)
        pnl = (
            raw.groupby(["timestamp", "symbol", "side"], as_index=False, sort=True)[
                list(_COMPONENT_COLUMNS)
            ]
            .sum()
            .reset_index(drop=True)
        )
        pnl["net_pnl"] = pnl[list(_COMPONENT_COLUMNS)].sum(axis=1)
        pnl = pnl.loc[pnl["net_pnl"].abs() > 0.0, list(PNL_COLUMNS)]
    else:
        pnl = pd.DataFrame(columns=PNL_COLUMNS)

    combined_metadata = {
        **result.metadata,
        **(metadata or {}),
        "initial_equity": float(initial_equity),
        "pnl_reconciled": True,
    }
    return replace(
        result,
        pnl=pnl,
        symbol_pnl=symbol_pnl.astype(float),
        market_returns=close_prices.pct_change(fill_method=None),
        metadata=combined_metadata,
    )


def _apply_residuals(
    symbol_pnl: pd.DataFrame,
    residual: pd.Series,
    previous_quantities: pd.DataFrame,
    quantities: pd.DataFrame,
    trades: pd.DataFrame,
    termination: pd.Timestamp | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    traded_by_time: dict[pd.Timestamp, tuple[str, ...]] = {}
    if not trades.empty and {"timestamp", "symbol"}.issubset(trades.columns):
        normalized = trades.copy()
        normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
        traded_by_time = {
            pd.Timestamp(timestamp): tuple(group["symbol"].astype(str).unique())
            for timestamp, group in normalized.groupby("timestamp", sort=False)
        }
    for timestamp, amount in residual.items():
        amount = float(amount)
        if abs(amount) <= 1e-10:
            continue
        is_write_off = termination is not None and pd.Timestamp(timestamp) == termination
        field = "write_off_pnl" if is_write_off else "reconciliation_pnl"
        allocations = _residual_allocations(
            pd.Timestamp(timestamp),
            amount,
            previous_quantities,
            quantities,
            traded_by_time,
        )
        for symbol, allocated in allocations:
            symbol_pnl.loc[timestamp, symbol] += allocated
            current = float(quantities.loc[timestamp, symbol])
            previous = float(previous_quantities.loc[timestamp, symbol])
            side = _side(current if abs(current) > 1e-12 else previous)
            rows.append(
                _component_row(
                    pd.Timestamp(timestamp),
                    str(symbol),
                    side,
                    **{field: allocated},
                )
            )
    return rows


def _residual_allocations(
    timestamp: pd.Timestamp,
    amount: float,
    previous_quantities: pd.DataFrame,
    quantities: pd.DataFrame,
    traded_by_time: dict[pd.Timestamp, tuple[str, ...]],
) -> tuple[tuple[str, float], ...]:
    exposure = previous_quantities.loc[timestamp].abs() + quantities.loc[timestamp].abs()
    for symbol in traded_by_time.get(timestamp, ()):
        if symbol in exposure.index and exposure[symbol] <= 1e-12:
            exposure[symbol] = 1.0
    active = exposure[exposure > 1e-12]
    if active.empty:
        return ((str(quantities.columns[0]), amount),)
    weights = active / active.sum()
    allocations: list[tuple[str, float]] = []
    allocated = 0.0
    for position, (symbol, weight) in enumerate(weights.items()):
        value = amount - allocated if position == len(weights) - 1 else amount * float(weight)
        allocations.append((str(symbol), value))
        allocated += value
    return tuple(allocations)


def _matrix_rows(
    values: pd.DataFrame,
    side_quantities: pd.DataFrame,
    component: str,
) -> pd.DataFrame:
    array = values.to_numpy(dtype=float)
    row_indexes, column_indexes = np.nonzero(np.isfinite(array) & (np.abs(array) > 0.0))
    if not len(row_indexes):
        return pd.DataFrame(columns=PNL_COLUMNS[:-1])
    quantity_array = side_quantities.to_numpy(dtype=float)
    rows = pd.DataFrame(
        {
            "timestamp": values.index.take(row_indexes),
            "symbol": values.columns.take(column_indexes).astype(str),
            "side": [
                _side(quantity_array[row, column])
                for row, column in zip(row_indexes, column_indexes, strict=True)
            ],
        }
    )
    for field in _COMPONENT_COLUMNS:
        rows[field] = array[row_indexes, column_indexes] if field == component else 0.0
    return rows


def _trade_cost_rows(
    trades: pd.DataFrame,
    previous_quantities: pd.DataFrame,
) -> pd.DataFrame:
    if trades.empty or not {
        "timestamp",
        "symbol",
        "quantity",
        "fee",
        "slippage",
    }.issubset(trades.columns):
        return pd.DataFrame(columns=PNL_COLUMNS[:-1])
    normalized = trades.copy()
    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
    running: dict[tuple[pd.Timestamp, str], float] = {}
    rows: list[dict[str, object]] = []
    for trade in normalized.itertuples(index=False):
        timestamp = pd.Timestamp(trade.timestamp)
        symbol = str(trade.symbol)
        key = (timestamp, symbol)
        before = running.get(key, float(previous_quantities.loc[timestamp, symbol]))
        quantity_delta = float(trade.quantity)
        after = before + quantity_delta
        for side, fraction in _cost_allocations(before, after, quantity_delta):
            rows.append(
                _component_row(
                    timestamp,
                    symbol,
                    side,
                    fee_pnl=-float(trade.fee) * fraction,
                    slippage_pnl=-float(trade.slippage) * fraction,
                )
            )
        running[key] = after
    return pd.DataFrame(rows, columns=PNL_COLUMNS[:-1])


def _funding_rows(
    funding: pd.DataFrame,
    quantities: pd.DataFrame,
) -> pd.DataFrame:
    if funding.empty or not {"timestamp", "symbol", "cashflow"}.issubset(funding.columns):
        return pd.DataFrame(columns=PNL_COLUMNS[:-1])
    rows: list[dict[str, object]] = []
    normalized = funding.copy()
    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
    for item in normalized.itertuples(index=False):
        cashflow = float(item.cashflow)
        if cashflow == 0.0:
            continue
        timestamp = pd.Timestamp(item.timestamp)
        symbol = str(item.symbol)
        rows.append(
            _component_row(
                timestamp,
                symbol,
                _side(float(quantities.loc[timestamp, symbol])),
                funding_pnl=cashflow,
            )
        )
    return pd.DataFrame(rows, columns=PNL_COLUMNS[:-1])


def _ledger_matrix(
    ledger: pd.DataFrame,
    value_column: str,
    index: pd.DatetimeIndex,
    symbols: pd.Index,
) -> pd.DataFrame:
    if ledger.empty or not {"timestamp", "symbol", value_column}.issubset(ledger.columns):
        return pd.DataFrame(0.0, index=index, columns=symbols)
    normalized = ledger.copy()
    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True)
    normalized[value_column] = pd.to_numeric(normalized[value_column], errors="coerce").fillna(0.0)
    matrix = normalized.pivot_table(
        index="timestamp",
        columns="symbol",
        values=value_column,
        aggfunc="sum",
        fill_value=0.0,
    )
    return matrix.reindex(index=index, columns=symbols, fill_value=0.0).astype(float)


def _numeric_frame(
    frame: pd.DataFrame,
    index: pd.DatetimeIndex,
    symbols: pd.Index,
) -> pd.DataFrame:
    aligned = frame.reindex(index=index, columns=symbols)
    return aligned.apply(pd.to_numeric, errors="coerce")


def _component_row(
    timestamp: pd.Timestamp,
    symbol: str,
    side: str,
    **components: float,
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "symbol": symbol,
        "side": side,
        **{field: float(components.get(field, 0.0)) for field in _COMPONENT_COLUMNS},
    }


def _cost_allocations(
    before: float,
    after: float,
    quantity_delta: float,
) -> tuple[tuple[str, float], ...]:
    if abs(quantity_delta) <= 1e-12:
        return ()
    before_side = _side(before)
    after_side = _side(after)
    if before_side == "flat":
        return ((after_side, 1.0),)
    if after_side == "flat" or before_side == after_side:
        return ((before_side, 1.0),)
    closing_fraction = min(abs(before) / abs(quantity_delta), 1.0)
    return (
        (before_side, closing_fraction),
        (after_side, 1.0 - closing_fraction),
    )


def _termination_timestamp(result: BacktestResult) -> pd.Timestamp | None:
    if result.termination_timestamp is None:
        return None
    timestamp = pd.Timestamp(result.termination_timestamp)
    return (
        timestamp.tz_convert("UTC")
        if timestamp.tzinfo is not None
        else timestamp.tz_localize("UTC")
    )


def _side(quantity: float) -> str:
    return "long" if quantity > 1e-12 else "short" if quantity < -1e-12 else "flat"
