import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from crypto_mr.backtest import ACCOUNT_EVENT_COLUMNS
from crypto_mr.event_schedule import EVENT_AUDIT_COLUMNS
from crypto_mr.execution import FUNDING_COLUMNS, REJECTED_ORDER_COLUMNS, TRADE_COLUMNS
from crypto_mr.metrics import compute_metrics
from crypto_mr.model_audit import MODEL_ACTION_COLUMNS, MODEL_AUDIT_COLUMNS
from crypto_mr.result_audit import PNL_COLUMNS
from crypto_mr.types import BacktestResult


BACKTEST_CSV_FILES = (
    "equity.csv",
    "cash.csv",
    "quantities.csv",
    "weights.csv",
    "target_weights.csv",
    "trades.csv",
    "funding.csv",
    "universe.csv",
    "rejected_orders.csv",
    "event_audit.csv",
    "model_actions.csv",
    "model_audit.csv",
    "account_events.csv",
    "pnl.csv",
    "symbol_pnl.csv",
    "market_returns.csv",
)
UNIVERSE_LONG_COLUMNS = (
    "timestamp",
    "snapshot_timestamp",
    "symbol",
    "is_active",
    "is_reference",
    "allow_new_entries",
    "data_healthy",
    "rebuilt",
)
_LEDGER_COLUMNS = {
    "trades.csv": TRADE_COLUMNS,
    "funding.csv": FUNDING_COLUMNS,
    "rejected_orders.csv": REJECTED_ORDER_COLUMNS,
    "event_audit.csv": EVENT_AUDIT_COLUMNS,
    "model_actions.csv": MODEL_ACTION_COLUMNS,
    "model_audit.csv": MODEL_AUDIT_COLUMNS,
    "account_events.csv": ACCOUNT_EVENT_COLUMNS,
    "pnl.csv": PNL_COLUMNS,
}


class AtomicOutputDirectory:
    """Build a run beside its destination and publish it only after success."""

    def __init__(self, destination: Path) -> None:
        self.destination = Path(destination)
        self.temporary: Path | None = None
        self._committed = False

    def __enter__(self) -> Path:
        self._validate_destination()
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{self.destination.name}.",
                dir=self.destination.parent,
            )
        )
        return self.temporary

    def commit(self) -> None:
        if self.temporary is None:
            raise RuntimeError("output transaction has not started")
        if self.destination.exists():
            self.destination.rmdir()
        os.replace(self.temporary, self.destination)
        self._committed = True

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if not self._committed and self.temporary is not None:
            shutil.rmtree(self.temporary, ignore_errors=True)

    def _validate_destination(self) -> None:
        if not self.destination.exists():
            return
        if not self.destination.is_dir():
            raise ValueError(f"输出路径已存在且不是目录: {self.destination}")
        if any(self.destination.iterdir()):
            raise ValueError(f"输出目录已存在且非空: {self.destination}")


def write_backtest_artifacts(
    root: Path,
    result: BacktestResult,
    symbols: Sequence[str],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_frame(root / "equity.csv", _series_frame(result.equity, "equity"))
    write_frame(root / "cash.csv", _series_frame(result.cash, "cash"))
    write_frame(root / "quantities.csv", _matrix_frame(result.quantities))
    write_frame(root / "weights.csv", _matrix_frame(result.weights))
    write_frame(root / "target_weights.csv", _matrix_frame(result.target_weights))
    write_frame(root / "symbol_pnl.csv", _matrix_frame(result.symbol_pnl))
    write_frame(root / "market_returns.csv", _matrix_frame(result.market_returns))

    ledgers = {
        "trades.csv": result.trades,
        "funding.csv": result.funding,
        "rejected_orders.csv": result.rejected_orders,
        "event_audit.csv": result.event_audit,
        "model_actions.csv": result.model_actions,
        "model_audit.csv": result.model_audit,
        "account_events.csv": result.account_events,
        "pnl.csv": result.pnl,
    }
    for file_name, frame in ledgers.items():
        columns = _LEDGER_COLUMNS[file_name]
        normalized = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()
        if normalized.empty and not len(normalized.columns):
            normalized = pd.DataFrame(columns=columns)
        else:
            for column in columns:
                if column not in normalized:
                    normalized[column] = pd.Series(dtype=object)
            normalized = normalized.loc[:, list(columns)]
        write_frame(root / file_name, normalized)

    write_frame(root / "universe.csv", universe_long(result.universe, symbols))
    write_json(root / "metrics.json", compute_metrics(result))


def universe_long(frame: pd.DataFrame, symbols: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    ordered_symbols = tuple(dict.fromkeys(str(symbol) for symbol in symbols))
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame(columns=UNIVERSE_LONG_COLUMNS)
    for item in frame.itertuples(index=False):
        active = _symbol_set(getattr(item, "active", ()))
        reference = _symbol_set(getattr(item, "reference", ()))
        for symbol in ordered_symbols:
            is_active = symbol in active
            rows.append(
                {
                    "timestamp": getattr(item, "timestamp"),
                    "snapshot_timestamp": getattr(item, "snapshot_timestamp"),
                    "symbol": symbol,
                    "is_active": is_active,
                    "is_reference": symbol in reference,
                    "allow_new_entries": bool(
                        getattr(item, "allow_new_entries", False) and is_active
                    ),
                    "data_healthy": bool(getattr(item, "data_healthy", False)),
                    "rebuilt": bool(getattr(item, "rebuilt", False)),
                }
            )
    return pd.DataFrame(rows, columns=UNIVERSE_LONG_COLUMNS)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            json_ready(value),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_yaml(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            json_ready(dict(value)),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def json_ready(value: object) -> object:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON output contains NaN or Infinity")
        return number
    if isinstance(value, (pd.Timestamp, datetime, date)):
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("UTC")
        return timestamp.isoformat()
    if isinstance(value, Enum):
        return json_ready(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if pd.isna(value):
        raise ValueError("JSON output contains a missing value")
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")


def _series_frame(series: pd.Series, default_name: str) -> pd.DataFrame:
    normalized = series.copy()
    normalized.name = normalized.name or default_name
    normalized.index.name = "timestamp"
    return normalized.reset_index()


def _matrix_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized.index.name = "timestamp"
    return normalized.reset_index()


def _symbol_set(value: object) -> set[str]:
    if not isinstance(value, (tuple, list, set)):
        return set()
    return {str(symbol) for symbol in value}
