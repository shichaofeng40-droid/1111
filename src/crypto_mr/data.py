import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from crypto_mr.funding import MAX_FUNDING_OBSERVATION_GAP_HOURS
from crypto_mr.types import MarketData


KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_base",
    "taker_quote",
    "ignore",
]
KLINE_OUTPUT_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume", "trades"]
KLINE_MARKET_COLUMNS = ["open", "high", "low", "close", "quote_volume"]
MARKET_FILES = ("klines.parquet", "funding.parquet")
BINANCE_FUTURES_URL = "https://fapi.binance.com"
HOUR_NANOSECONDS = 60 * 60 * 1_000_000_000
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]+$")
MANIFEST_FIELDS = {"symbol", "file", "sha256", "start", "end", "downloaded_at", "rows"}


class BinancePublicClient:
    def __init__(self, client: httpx.Client | None = None) -> None:
        self.client = client or httpx.Client(
            base_url=BINANCE_FUTURES_URL,
            timeout=20.0,
        )

    def fetch_klines(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        interval: str = "1h",
    ) -> pd.DataFrame:
        rows: list[list[object]] = []
        cursor = start_ms
        while cursor < end_ms:
            response = self.client.get(
                f"{BINANCE_FUTURES_URL}/fapi/v1/klines",
                params={
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms - 1,
                    "limit": 1500,
                },
            )
            response.raise_for_status()
            page = response.json()
            if not page:
                break
            rows.extend(page)
            next_cursor = int(page[-1][6]) + 1
            if next_cursor <= cursor:
                raise RuntimeError("Binance kline pagination did not advance")
            cursor = next_cursor
        return normalize_klines(rows)

    def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        cursor = start_ms
        while cursor < end_ms:
            response = self.client.get(
                f"{BINANCE_FUTURES_URL}/fapi/v1/fundingRate",
                params={
                    "symbol": symbol,
                    "startTime": cursor,
                    "endTime": end_ms - 1,
                    "limit": 1000,
                },
            )
            response.raise_for_status()
            page = response.json()
            if not page:
                break
            rows.extend(page)
            next_cursor = int(page[-1]["fundingTime"]) + 1
            if next_cursor <= cursor:
                raise RuntimeError("Binance funding pagination did not advance")
            cursor = next_cursor
        frame = pd.DataFrame(rows)
        if frame.empty:
            return pd.DataFrame(
                columns=["funding_rate"],
                index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
            )
        frame.index = pd.to_datetime(frame.pop("fundingTime"), unit="ms", utc=True)
        frame.index.name = "timestamp"
        frame["funding_rate"] = pd.to_numeric(frame.pop("fundingRate"))
        return frame[["funding_rate"]].sort_index()


def normalize_klines(rows: list[list[object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    if frame.empty:
        return pd.DataFrame(
            columns=KLINE_OUTPUT_COLUMNS,
            index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
        )
    frame[KLINE_OUTPUT_COLUMNS] = frame[KLINE_OUTPUT_COLUMNS].apply(pd.to_numeric)
    frame.index = pd.to_datetime(frame.pop("open_time"), unit="ms", utc=True)
    frame.index.name = "timestamp"
    return frame[KLINE_OUTPUT_COLUMNS].sort_index()


def validate_hourly_frame(frame: pd.DataFrame) -> None:
    if not _has_utc_index(frame):
        raise ValueError("timestamps must be UTC datetimes")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("timestamps must be unique and increasing")
    if (
        len(frame) > 1
        and not ((frame.index.asi8[1:] - frame.index.asi8[:-1]) == HOUR_NANOSECONDS).all()
    ):
        raise ValueError("hourly gap detected")
    required = ["open", "high", "low", "close"]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"missing OHLC columns: {', '.join(sorted(missing))}")
    if frame[required].isna().any().any():
        raise ValueError("OHLC contains missing values")


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temp = Path(temp_name)
    try:
        frame.to_parquet(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def write_market_directory(
    root: Path,
    symbol: str,
    klines: pd.DataFrame,
    funding: pd.DataFrame,
    *,
    downloaded_at: str | pd.Timestamp,
) -> None:
    _validate_symbol(symbol)
    validate_hourly_frame(klines)
    _require_kline_market_columns(klines, symbol)
    _validate_funding_frame(funding, symbol)
    downloaded_at_value = _parse_utc_timestamp(downloaded_at, "downloaded_at")

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    symbol_dir = _market_symbol_dir(root, symbol)
    kline_path = symbol_dir / "klines.parquet"
    funding_path = symbol_dir / "funding.parquet"
    write_parquet_atomic(klines, kline_path)
    write_parquet_atomic(funding, funding_path)

    manifest_path = root / "manifest.json"
    existing_entries: list[object] = []
    if manifest_path.exists():
        existing_entries = list(_read_manifest(manifest_path)["files"])
    remaining_entries = []
    for entry in existing_entries:
        if not isinstance(entry, dict):
            raise ValueError("market manifest file entries must be objects")
        if entry.get("symbol") != symbol:
            remaining_entries.append(entry)

    entries = remaining_entries + [
        _manifest_entry(symbol, kline_path, klines, downloaded_at_value),
        _manifest_entry(symbol, funding_path, funding, downloaded_at_value),
    ]
    entries.sort(key=lambda entry: (str(entry["symbol"]), str(entry["file"])))
    manifest_path.write_text(json.dumps({"files": entries}, indent=2) + "\n", encoding="utf-8")


def load_market_directory(path: Path) -> MarketData:
    root = Path(path)
    manifest = _read_manifest(root / "manifest.json")
    symbol_files = _verify_manifest_files(root, manifest["files"])

    market_frames: dict[str, dict[str, pd.DataFrame]] = {}
    reference_index: pd.DatetimeIndex | None = None
    for symbol, files in symbol_files.items():
        kline_path, kline_entry = files["klines.parquet"]
        klines = read_parquet(kline_path)
        validate_hourly_frame(klines)
        _require_kline_market_columns(klines, symbol)
        _verify_frame_metadata(klines, kline_entry)
        if reference_index is None:
            reference_index = klines.index
        elif not reference_index.equals(klines.index):
            raise ValueError("kline index mismatch between symbols")

        funding_path, funding_entry = files["funding.parquet"]
        funding = read_parquet(funding_path)
        _validate_funding_frame(funding, symbol)
        _verify_frame_metadata(funding, funding_entry)
        _validate_funding_coverage(funding, klines.index, symbol)
        market_frames[symbol] = {"klines": klines, "funding": funding}

    symbols = sorted(market_frames)
    kline_panels = {
        column: pd.concat(
            {symbol: market_frames[symbol]["klines"][column] for symbol in symbols}, axis=1
        )
        for column in KLINE_MARKET_COLUMNS
    }
    if any(panel.isna().any().any() for panel in kline_panels.values()):
        raise ValueError("market panel contains missing values")
    return MarketData(
        **kline_panels,
        funding_rate=pd.concat(
            {symbol: market_frames[symbol]["funding"]["funding_rate"] for symbol in symbols}, axis=1
        ),
    )


def _read_manifest(path: Path) -> dict[str, object]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError("market manifest is missing") from error
    except json.JSONDecodeError as error:
        raise ValueError("market manifest is not valid JSON") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError("market manifest must contain a files list")
    return manifest


def _verify_manifest_files(
    root: Path, entries: Iterable[object]
) -> dict[str, dict[str, tuple[Path, dict[str, object]]]]:
    symbol_files: dict[str, dict[str, tuple[Path, dict[str, object]]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("market manifest file entries must be objects")
        _validate_manifest_entry(entry)
        symbol = str(entry["symbol"])
        file_name = str(entry["file"])
        file_path = _resolve_market_file(root, symbol, file_name)
        if not file_path.is_file():
            raise ValueError(f"market file is missing: {file_name}")
        actual_sha256 = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if actual_sha256 != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {file_name}")

        files = symbol_files.setdefault(symbol, {})
        name = Path(file_name).name
        if name in files:
            raise ValueError(f"duplicate manifest entry for {file_name}")
        files[name] = (file_path, entry)

    if not symbol_files:
        raise ValueError("market manifest contains no files")
    for symbol, files in symbol_files.items():
        missing = set(MARKET_FILES).difference(files)
        if missing:
            raise ValueError(f"{symbol} missing manifest entries: {', '.join(sorted(missing))}")
    return symbol_files


def _validate_funding_frame(frame: pd.DataFrame, symbol: str) -> None:
    if list(frame.columns) != ["funding_rate"]:
        raise ValueError(f"{symbol} funding must contain only funding_rate")
    if not _has_utc_index(frame):
        raise ValueError(f"{symbol} funding timestamps must be UTC datetimes")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError(f"{symbol} funding timestamps must be unique and increasing")


def _validate_funding_coverage(
    funding: pd.DataFrame,
    kline_index: pd.DatetimeIndex,
    symbol: str,
) -> None:
    rates = pd.to_numeric(funding["funding_rate"], errors="coerce")
    if funding.empty or rates.isna().any() or not np.isfinite(rates).all():
        raise ValueError(f"{symbol} funding observations must be finite")
    if kline_index.empty or not funding.index.isin(kline_index).all():
        raise ValueError(f"{symbol} funding timestamps must lie on the kline index")

    maximum_gap = timedelta(hours=MAX_FUNDING_OBSERVATION_GAP_HOURS)
    if (
        funding.index[0] - kline_index[0] > maximum_gap
        or kline_index[-1] - funding.index[-1] > maximum_gap
    ):
        raise ValueError(
            f"{symbol} funding observations must be within "
            f"{MAX_FUNDING_OBSERVATION_GAP_HOURS} hours of data boundaries"
        )
    if len(funding.index) > 1 and (funding.index[1:] - funding.index[:-1] > maximum_gap).any():
        raise ValueError(
            f"{symbol} funding observation gap exceeds {MAX_FUNDING_OBSERVATION_GAP_HOURS} hours"
        )


def _validate_symbol(symbol: str) -> None:
    if not isinstance(symbol, str) or not SYMBOL_PATTERN.fullmatch(symbol):
        raise ValueError("invalid market symbol")


def _has_utc_index(frame: pd.DataFrame) -> bool:
    return isinstance(frame.index, pd.DatetimeIndex) and str(frame.index.tz) == "UTC"


def _require_kline_market_columns(frame: pd.DataFrame, symbol: str) -> None:
    missing = set(KLINE_MARKET_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{symbol} klines missing columns: {', '.join(sorted(missing))}")


def _manifest_entry(
    symbol: str, path: Path, frame: pd.DataFrame, downloaded_at: pd.Timestamp
) -> dict[str, object]:
    start, end = _frame_bounds(frame)
    return {
        "symbol": symbol,
        "file": f"{symbol}/{path.name}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "start": start,
        "end": end,
        "downloaded_at": _format_utc_timestamp(downloaded_at),
        "rows": len(frame),
    }


def _validate_manifest_entry(entry: dict[str, object]) -> None:
    if set(entry) != MANIFEST_FIELDS:
        raise ValueError("market manifest file entries require complete metadata")
    symbol = entry["symbol"]
    file_name = entry["file"]
    sha256 = entry["sha256"]
    if not all(isinstance(value, str) for value in (symbol, file_name, sha256)):
        raise ValueError("market manifest file entries require symbol, file, and sha256")
    _validate_symbol(symbol)
    if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
        raise ValueError("market manifest SHA-256 is invalid")
    if not isinstance(entry["rows"], int) or isinstance(entry["rows"], bool) or entry["rows"] < 0:
        raise ValueError("market manifest rows must be a non-negative integer")
    for field in ("start", "end"):
        value = entry[field]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"market manifest {field} must be a UTC timestamp or null")
        if value is not None:
            _parse_utc_timestamp(value, field)
    _parse_utc_timestamp(entry["downloaded_at"], "downloaded_at")


def _resolve_market_file(root: Path, symbol: str, file_name: str) -> Path:
    relative_path = Path(file_name)
    expected_name = relative_path.name
    expected_path = f"{symbol}/{expected_name}"
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or expected_name not in MARKET_FILES
        or file_name != expected_path
    ):
        raise ValueError("market manifest file path violates directory contract")

    resolved_root = root.resolve()
    symbol_dir = _market_symbol_dir(resolved_root, symbol)
    file_path = (resolved_root / relative_path).resolve()
    if not file_path.is_relative_to(symbol_dir):
        raise ValueError("market file must resolve within symbol directory")
    return file_path


def _market_symbol_dir(root: Path, symbol: str) -> Path:
    resolved_root = root.resolve()
    symbol_dir = resolved_root / symbol
    if not symbol_dir.resolve().is_relative_to(resolved_root):
        raise ValueError("market symbol directory must resolve within root")
    return symbol_dir


def _verify_frame_metadata(frame: pd.DataFrame, entry: dict[str, object]) -> None:
    start, end = _frame_bounds(frame)
    if entry["rows"] != len(frame) or entry["start"] != start or entry["end"] != end:
        raise ValueError("manifest metadata mismatch for market file")


def _frame_bounds(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    if frame.empty:
        return None, None
    return _format_utc_timestamp(frame.index[0]), _format_utc_timestamp(frame.index[-1])


def _parse_utc_timestamp(value: object, field: str) -> pd.Timestamp:
    if not isinstance(value, (str, pd.Timestamp)):
        raise ValueError(f"market manifest {field} must be a UTC timestamp")
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"market manifest {field} must be a UTC timestamp") from error
    if str(timestamp.tz) != "UTC":
        raise ValueError(f"market manifest {field} must be a UTC timestamp")
    return timestamp


def _format_utc_timestamp(value: pd.Timestamp) -> str:
    timestamp = _parse_utc_timestamp(value, "timestamp")
    return timestamp.isoformat().replace("+00:00", "Z")
