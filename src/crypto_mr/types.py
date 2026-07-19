from dataclasses import dataclass
from datetime import datetime

import pandas as pd


@dataclass(frozen=True)
class UniverseSnapshot:
    timestamp: datetime
    reference: tuple[str, ...]
    active: tuple[str, ...]
    allow_new_entries: bool


@dataclass(frozen=True)
class Trade:
    timestamp: datetime
    symbol: str
    quantity: float
    execution_price: float
    fee: float
    slippage: float


@dataclass(frozen=True)
class MarketData:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    quote_volume: pd.DataFrame
    funding_rate: pd.DataFrame


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    funding: pd.DataFrame
    universe: pd.DataFrame
    cash: pd.Series
    quantities: pd.DataFrame
    target_weights: pd.DataFrame
    rejected_orders: pd.DataFrame
    model_actions: pd.DataFrame
    model_audit: pd.DataFrame
    event_audit: pd.DataFrame
    account_events: pd.DataFrame
    status: str
    bankrupt: bool
    termination_reason: str | None
    termination_timestamp: datetime | None
    pnl: pd.DataFrame
    symbol_pnl: pd.DataFrame
    market_returns: pd.DataFrame
    metadata: dict[str, object]
