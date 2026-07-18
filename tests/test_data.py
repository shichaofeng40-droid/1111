import hashlib
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from crypto_mr.data import (
    BinancePublicClient,
    load_market_directory,
    read_parquet,
    validate_hourly_frame,
    write_parquet_atomic,
)


def test_fetch_klines_normalizes_utc_columns() -> None:
    payload = [[0, "100", "105", "99", "102", "12", 3_599_999, "1224", 10, "6", "612", "0"]]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    client = BinancePublicClient(httpx.Client(transport=transport))

    frame = client.fetch_klines("BTCUSDT", start_ms=0, end_ms=3_600_000)

    assert list(frame.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trades",
    ]
    assert str(frame.index.tz) == "UTC"
    assert frame.iloc[0]["close"] == 102.0


def test_fetch_funding_paginates_with_explicit_cursor() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        start_time = int(request.url.params["startTime"])
        if start_time == 0:
            return httpx.Response(
                200,
                json=[
                    {"fundingTime": 0, "fundingRate": "0.0001"},
                    {"fundingTime": 28_800_000, "fundingRate": "0.0002"},
                ],
            )
        if start_time == 28_800_001:
            return httpx.Response(
                200,
                json=[{"fundingTime": 57_600_000, "fundingRate": "0.0003"}],
            )
        if start_time == 57_600_001:
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected funding cursor: {start_time}")

    client = BinancePublicClient(httpx.Client(transport=httpx.MockTransport(handler)))

    frame = client.fetch_funding("BTCUSDT", start_ms=0, end_ms=86_400_000)

    assert [request.url.params["startTime"] for request in requests] == [
        "0",
        "28800001",
        "57600001",
    ]
    assert list(frame.columns) == ["funding_rate"]
    assert frame["funding_rate"].tolist() == [0.0001, 0.0002, 0.0003]
    assert str(frame.index.tz) == "UTC"


def test_validate_hourly_frame_rejects_gap() -> None:
    index = pd.to_datetime(["2026-01-01T00:00Z", "2026-01-01T02:00Z"])
    frame = pd.DataFrame({"close": [1.0, 1.1]}, index=index)

    with pytest.raises(ValueError, match="hourly gap"):
        validate_hourly_frame(frame)


def test_atomic_parquet_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "BTCUSDT.parquet"
    frame = pd.DataFrame(
        {"close": [1.0]},
        index=pd.to_datetime(["2026-01-01T00:00Z"]),
    )

    write_parquet_atomic(frame, path)

    assert read_parquet(path).equals(frame)
    assert not path.with_suffix(".parquet.tmp").exists()


def test_load_market_directory_verifies_manifest_and_builds_market_data(tmp_path: Path) -> None:
    root = tmp_path / "market"
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC", name="timestamp")
    files: list[dict[str, object]] = []
    for symbol, close in (("BTCUSDT", [100.0, 101.0]), ("ETHUSDT", [200.0, 201.0])):
        folder = root / symbol
        klines = pd.DataFrame(
            {
                "open": close,
                "high": [value + 1.0 for value in close],
                "low": [value - 1.0 for value in close],
                "close": close,
                "quote_volume": [1_000.0, 1_100.0],
            },
            index=index,
        )
        funding = pd.DataFrame({"funding_rate": [0.0001, 0.0002]}, index=index)
        for name, frame in (("klines.parquet", klines), ("funding.parquet", funding)):
            path = folder / name
            write_parquet_atomic(frame, path)
            files.append(
                {
                    "symbol": symbol,
                    "file": str(path.relative_to(root)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    (root / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    market = load_market_directory(root)

    assert market.close.columns.tolist() == ["BTCUSDT", "ETHUSDT"]
    assert market.close.loc[index[-1], "BTCUSDT"] == 101.0
    assert market.funding_rate.loc[index[0], "ETHUSDT"] == 0.0001


def test_load_market_directory_rejects_manifest_checksum_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "market"
    folder = root / "BTCUSDT"
    frame = pd.DataFrame(
        {
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "quote_volume": [1_000.0],
        },
        index=pd.date_range("2026-01-01", periods=1, freq="h", tz="UTC", name="timestamp"),
    )
    write_parquet_atomic(frame, folder / "klines.parquet")
    write_parquet_atomic(pd.DataFrame({"funding_rate": [0.0001]}, index=frame.index), folder / "funding.parquet")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"symbol": "BTCUSDT", "file": "BTCUSDT/klines.parquet", "sha256": "bad"},
                    {"symbol": "BTCUSDT", "file": "BTCUSDT/funding.parquet", "sha256": "bad"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_market_directory(root)
