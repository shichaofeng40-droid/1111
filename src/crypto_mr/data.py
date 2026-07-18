import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import httpx
import pandas as pd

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
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("timestamps must be UTC datetimes")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("timestamps must be unique and increasing")
    if len(frame) > 1 and not ((frame.index.asi8[1:] - frame.index.asi8[:-1]) == HOUR_NANOSECONDS).all():
        raise ValueError("hourly gap detected")
    required = ["open", "high", "low", "close"]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"missing OHLC columns: {', '.join(sorted(missing))}")
    if frame[required].isna().any().any():
        raise ValueError("OHLC contains missing values")


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp)
    temp.replace(path)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_market_directory(path: Path) -> MarketData:
    root = Path(path)
    manifest = _read_manifest(root / "manifest.json")
    symbol_files = _verify_manifest_files(root, manifest["files"])

    market_frames: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol, files in symbol_files.items():
        klines = read_parquet(files["klines.parquet"])
        validate_hourly_frame(klines)
        missing = set(KLINE_MARKET_COLUMNS).difference(klines.columns)
        if missing:
            raise ValueError(f"{symbol} klines missing columns: {', '.join(sorted(missing))}")

        funding = read_parquet(files["funding.parquet"])
        _validate_funding_frame(funding, symbol)
        market_frames[symbol] = {"klines": klines, "funding": funding}

    symbols = sorted(market_frames)
    return MarketData(
        **{
            column: pd.concat(
                {symbol: market_frames[symbol]["klines"][column] for symbol in symbols}, axis=1
            )
            for column in KLINE_MARKET_COLUMNS
        },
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
) -> dict[str, dict[str, Path]]:
    symbol_files: dict[str, dict[str, Path]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("market manifest file entries must be objects")
        symbol = entry.get("symbol")
        file_name = entry.get("file")
        sha256 = entry.get("sha256")
        if not all(isinstance(value, str) for value in (symbol, file_name, sha256)):
            raise ValueError("market manifest file entries require symbol, file, and sha256")

        relative_path = Path(file_name)
        if relative_path.name not in MARKET_FILES or relative_path != Path(symbol) / relative_path.name:
            raise ValueError("market manifest file path violates directory contract")

        file_path = root / relative_path
        if not file_path.is_file():
            raise ValueError(f"market file is missing: {file_name}")
        actual_sha256 = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if actual_sha256 != sha256:
            raise ValueError(f"SHA-256 mismatch for {file_name}")

        files = symbol_files.setdefault(symbol, {})
        if relative_path.name in files:
            raise ValueError(f"duplicate manifest entry for {file_name}")
        files[relative_path.name] = file_path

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
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{symbol} funding timestamps must be UTC datetimes")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError(f"{symbol} funding timestamps must be unique and increasing")
