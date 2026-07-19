from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_mr.config import CostConfig
from crypto_mr.types import Trade


TRADE_COLUMNS = (
    "timestamp",
    "symbol",
    "quantity",
    "execution_price",
    "fee",
    "slippage",
)
FUNDING_COLUMNS = ("timestamp", "symbol", "rate", "weight", "cashflow")
REJECTED_ORDER_COLUMNS = (
    "timestamp",
    "symbol",
    "target_weight",
    "current_quantity",
    "reason",
)


@dataclass(frozen=True)
class RebalanceOutcome:
    quantities: pd.Series
    trades: tuple[Trade, ...]
    rejected_orders: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class ExecutionConstraints:
    no_increase_symbols: frozenset[str] = frozenset()


@dataclass(frozen=True)
class AccountTermination:
    stage: str
    reason: str
    affected_symbols: tuple[str, ...]


@dataclass(frozen=True)
class AccountBarOutcome:
    cash: float
    quantities: pd.Series
    equity: float
    weights: pd.Series
    trades: tuple[Trade, ...]
    funding_rows: tuple[dict[str, object], ...]
    rejected_orders: tuple[dict[str, object], ...]
    termination: AccountTermination | None


def valid_prices(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(np.isfinite(numeric) & (numeric > 0.0))


def held_symbols(quantities: pd.Series) -> pd.Index:
    numeric = pd.to_numeric(quantities, errors="coerce").fillna(0.0)
    return numeric.index[numeric.abs() > 1e-12]


def missing_held_prices(quantities: pd.Series, prices: pd.Series) -> tuple[str, ...]:
    held = held_symbols(quantities)
    if held.empty:
        return ()
    aligned = valid_prices(prices.reindex(held))
    return tuple(str(symbol) for symbol in held[aligned.isna()])


def marked_equity(cash: float, quantities: pd.Series, marks: pd.Series) -> float:
    missing = missing_held_prices(quantities, marks)
    if missing or not np.isfinite(cash):
        return float("nan")
    return float(cash + (quantities * valid_prices(marks).fillna(0.0)).sum())


def adverse_intrabar_equity(
    cash: float,
    quantities: pd.Series,
    high: pd.Series,
    low: pd.Series,
) -> tuple[float, tuple[str, ...]]:
    held = held_symbols(quantities)
    if held.empty:
        return float(cash), ()
    valid_high = valid_prices(high.reindex(held))
    valid_low = valid_prices(low.reindex(held))
    missing_mask = valid_high.isna() | valid_low.isna()
    missing = tuple(str(symbol) for symbol in held[missing_mask])
    if missing or not np.isfinite(cash):
        return float("nan"), missing
    adverse_marks = valid_low.where(quantities.reindex(held) > 0.0, valid_high)
    return float(cash + (quantities.reindex(held) * adverse_marks).sum()), ()


def execute_rebalance_audited(
    timestamp: pd.Timestamp,
    current_quantities: pd.Series,
    target_weights: pd.Series,
    equity: float,
    next_open: pd.Series,
    costs: CostConfig,
    *,
    constraints: ExecutionConstraints | None = None,
) -> RebalanceOutcome:
    symbols = target_weights.index
    quantities = current_quantities.reindex(symbols, fill_value=0.0).astype(float).copy()
    trades: list[Trade] = []
    rejected: list[dict[str, object]] = []
    slip = costs.slippage_bps / 10_000.0
    fee_rate = costs.taker_bps / 10_000.0
    no_increase = constraints.no_increase_symbols if constraints is not None else frozenset()

    for symbol, target_weight in target_weights.items():
        current_quantity = float(quantities[symbol])
        target = _finite_number(target_weight)
        raw_price = _finite_positive(next_open.get(symbol, np.nan))
        reason: str | None = None
        if target is None:
            reason = "invalid_target_weight"
        elif not np.isfinite(equity) or equity <= 0.0:
            reason = "invalid_equity"
        elif raw_price is None and (abs(current_quantity) > 1e-12 or abs(target) > 1e-12):
            reason = "invalid_open_price"
        if reason is not None:
            rejected.append(
                {
                    "timestamp": timestamp,
                    "symbol": str(symbol),
                    "target_weight": target_weight,
                    "current_quantity": current_quantity,
                    "reason": reason,
                }
            )
            continue
        if raw_price is None or target is None:
            continue

        current_notional = current_quantity * raw_price
        target_notional = target * equity
        delta_notional = target_notional - current_notional
        if abs(delta_notional) < 1e-10:
            continue
        execution_price = raw_price * (1.0 + slip if delta_notional > 0.0 else 1.0 - slip)
        quantity_delta = -current_quantity if target == 0.0 else delta_notional / execution_price
        if str(symbol) in no_increase:
            desired_quantity = current_quantity + quantity_delta
            constrained_quantity = _no_increase_quantity(
                current_quantity,
                desired_quantity,
            )
            quantity_delta = constrained_quantity - current_quantity
            if abs(quantity_delta) < 1e-10:
                continue
        executed_notional = abs(quantity_delta * execution_price)
        trade = Trade(
            timestamp=timestamp.to_pydatetime(),
            symbol=str(symbol),
            quantity=quantity_delta,
            execution_price=execution_price,
            fee=executed_notional * fee_rate,
            slippage=abs(quantity_delta) * abs(execution_price - raw_price),
        )
        trades.append(trade)
        quantities[symbol] += quantity_delta

    return RebalanceOutcome(
        quantities=quantities,
        trades=tuple(trades),
        rejected_orders=tuple(rejected),
    )


def execute_rebalance(
    timestamp: pd.Timestamp,
    current_quantities: pd.Series,
    target_weights: pd.Series,
    equity: float,
    next_open: pd.Series,
    costs: CostConfig,
) -> tuple[pd.Series, list[Trade]]:
    """Execute target weights at the supplied open with adverse slippage."""
    outcome = execute_rebalance_audited(
        timestamp,
        current_quantities,
        target_weights,
        equity,
        next_open,
        costs,
    )
    return outcome.quantities, list(outcome.trades)


def apply_trades_to_cash(cash: float, trades: tuple[Trade, ...]) -> float:
    for trade in trades:
        cash -= trade.quantity * trade.execution_price + trade.fee
    return float(cash)


def funding_cashflow(weights: pd.Series, equity: float, rates: pd.Series) -> float:
    """Return settlement cashflow; positive rates are paid by longs."""
    aligned = pd.to_numeric(rates.reindex(weights.index), errors="coerce").fillna(0.0)
    numeric_weights = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    return float(-(numeric_weights * aligned).sum() * equity)


def book_funding(
    timestamp: pd.Timestamp,
    position_values: pd.Series,
    equity: float,
    rates: pd.Series,
) -> tuple[float, list[dict[str, object]]]:
    if rates.empty:
        return 0.0, []
    aligned_values = position_values.reindex(rates.index).fillna(0.0)
    cashflows = -(aligned_values * rates)
    weights = (
        aligned_values / equity
        if np.isfinite(equity) and equity != 0.0
        else pd.Series(0.0, index=rates.index)
    )
    rows = [
        {
            "timestamp": timestamp,
            "symbol": str(symbol),
            "rate": float(rates[symbol]),
            "weight": float(weights[symbol]),
            "cashflow": float(cashflows[symbol]),
        }
        for symbol in rates.index
    ]
    total = (
        funding_cashflow(weights, equity, rates)
        if np.isfinite(equity) and equity != 0.0
        else float(cashflows.sum())
    )
    return total, rows


def process_account_bar(
    *,
    timestamp: pd.Timestamp,
    cash: float,
    current_quantities: pd.Series,
    pending_target: pd.Series | None,
    open_prices: pd.Series,
    high_prices: pd.Series,
    low_prices: pd.Series,
    close_prices: pd.Series,
    funding_rates: pd.Series,
    costs: CostConfig,
    symbols: pd.Index,
    pending_constraints: ExecutionConstraints | None = None,
) -> AccountBarOutcome:
    zero = pd.Series(0.0, index=symbols, dtype=float)
    quantities = current_quantities.reindex(symbols, fill_value=0.0).astype(float).copy()
    trades: tuple[Trade, ...] = ()
    rejected: tuple[dict[str, object], ...] = ()
    funding_rows: tuple[dict[str, object], ...] = ()

    def terminated(
        stage: str,
        reason: str,
        affected: tuple[str, ...],
    ) -> AccountBarOutcome:
        return AccountBarOutcome(
            cash=0.0,
            quantities=zero.copy(),
            equity=0.0,
            weights=zero.copy(),
            trades=trades,
            funding_rows=funding_rows,
            rejected_orders=rejected,
            termination=AccountTermination(stage, reason, affected),
        )

    valid_open = valid_prices(open_prices)
    missing_open = missing_held_prices(quantities, valid_open)
    if missing_open:
        return terminated("open", "held_position_missing_open", missing_open)

    open_equity = marked_equity(cash, quantities, valid_open)
    if not np.isfinite(open_equity) or open_equity <= 0.0:
        return terminated(
            "open",
            "non_positive_open_equity",
            _position_symbols(quantities),
        )

    if pending_target is not None:
        execution = execute_rebalance_audited(
            timestamp=timestamp,
            current_quantities=quantities,
            target_weights=pending_target,
            equity=open_equity,
            next_open=valid_open,
            costs=costs,
            constraints=pending_constraints,
        )
        quantities = execution.quantities
        trades = execution.trades
        rejected = execution.rejected_orders
        cash = apply_trades_to_cash(cash, trades)

    post_trade_equity = marked_equity(cash, quantities, valid_open)
    if not np.isfinite(post_trade_equity) or post_trade_equity <= 0.0:
        return terminated(
            "post_trade_open",
            "non_positive_post_trade_equity",
            _position_symbols(quantities),
        )

    adverse_equity, missing_range = adverse_intrabar_equity(
        cash,
        quantities,
        high_prices,
        low_prices,
    )
    if missing_range:
        return terminated(
            "intrabar",
            "held_position_missing_intrabar_price",
            missing_range,
        )
    if not np.isfinite(adverse_equity) or adverse_equity <= 0.0:
        return terminated(
            "intrabar",
            "non_positive_intrabar_equity",
            _position_symbols(quantities),
        )

    valid_close = valid_prices(close_prices)
    missing_close = missing_held_prices(quantities, valid_close)
    if missing_close:
        return terminated("close", "held_position_missing_close", missing_close)

    position_values = quantities * valid_close.fillna(0.0)
    equity_before_funding = float(cash + position_values.sum())
    if not np.isfinite(equity_before_funding) or equity_before_funding <= 0.0:
        return terminated(
            "close",
            "non_positive_close_equity",
            _position_symbols(quantities),
        )

    numeric_rates = pd.to_numeric(funding_rates, errors="coerce")
    actual_rates = numeric_rates[numeric_rates.notna() & np.isfinite(numeric_rates)]
    funding_total, funding_ledger = book_funding(
        timestamp,
        position_values,
        equity_before_funding,
        actual_rates,
    )
    funding_rows = tuple(funding_ledger)
    cash += funding_total
    equity = equity_before_funding + funding_total
    if not np.isfinite(equity) or equity <= 0.0:
        return terminated(
            "funding",
            "non_positive_equity_after_funding",
            _position_symbols(quantities),
        )

    return AccountBarOutcome(
        cash=float(cash),
        quantities=quantities,
        equity=float(equity),
        weights=weights_from_values(position_values, equity, symbols),
        trades=trades,
        funding_rows=funding_rows,
        rejected_orders=rejected,
        termination=None,
    )


def weights_from_values(
    position_values: pd.Series,
    equity: float,
    symbols: pd.Index,
) -> pd.Series:
    if not np.isfinite(equity) or equity <= 0.0:
        return pd.Series(0.0, index=symbols, dtype=float)
    return position_values.reindex(symbols, fill_value=0.0).div(equity).astype(float)


def position_sides(quantities: pd.Series) -> dict[str, str]:
    return {
        str(symbol): "long" if value > 1e-12 else "short" if value < -1e-12 else "flat"
        for symbol, value in quantities.items()
    }


def advance_holding_hours(
    holding_hours: pd.Series,
    previous_sides: dict[str, str],
    current_sides: dict[str, str],
) -> pd.Series:
    advanced = pd.Series(0.0, index=holding_hours.index, dtype=float)
    for symbol in advanced.index:
        side = current_sides.get(str(symbol), "flat")
        if side == "flat":
            continue
        advanced[symbol] = (
            holding_hours[symbol] + 1.0 if previous_sides.get(str(symbol), "flat") == side else 1.0
        )
    return advanced


def trade_rows(trades: tuple[Trade, ...]) -> list[dict[str, object]]:
    return [
        {
            "timestamp": pd.Timestamp(trade.timestamp),
            "symbol": trade.symbol,
            "quantity": trade.quantity,
            "execution_price": trade.execution_price,
            "fee": trade.fee,
            "slippage": trade.slippage,
        }
        for trade in trades
    ]


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _finite_positive(value: object) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number > 0.0 else None


def _position_symbols(quantities: pd.Series) -> tuple[str, ...]:
    return tuple(str(symbol) for symbol in held_symbols(quantities))


def _no_increase_quantity(current: float, desired: float) -> float:
    if current > 1e-12:
        return min(max(desired, 0.0), current)
    if current < -1e-12:
        return max(min(desired, 0.0), current)
    return 0.0
