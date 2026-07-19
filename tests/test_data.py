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
    write_market_directory,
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


def test_fetch_klines_paginates_with_explicit_cursor() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        start_time = int(request.url.params["startTime"])
        if start_time == 0:
            return httpx.Response(
                200,
                json=[
                    [0, "100", "105", "99", "102", "12", 3_599_999, "1224", 10, "6", "612", "0"],
                    [
                        3_600_000,
                        "102",
                        "106",
                        "101",
                        "104",
                        "11",
                        7_199_999,
                        "1144",
                        9,
                        "5",
                        "520",
                        "0",
                    ],
                ],
            )
        if start_time == 7_200_000:
            return httpx.Response(
                200,
                json=[
                    [
                        7_200_000,
                        "104",
                        "108",
                        "103",
                        "107",
                        "10",
                        10_799_999,
                        "1070",
                        8,
                        "4",
                        "428",
                        "0",
                    ]
                ],
            )
        if start_time == 10_800_000:
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected kline cursor: {start_time}")

    client = BinancePublicClient(httpx.Client(transport=httpx.MockTransport(handler)))

    frame = client.fetch_klines("BTCUSDT", start_ms=0, end_ms=14_400_000)

    assert [request.url.params["startTime"] for request in requests] == ["0", "7200000", "10800000"]
    assert frame.close.tolist() == [102.0, 104.0, 107.0]


def test_fetch_klines_rejects_non_advancing_cursor() -> None:
    payload = [[0, "100", "105", "99", "102", "12", -1, "1224", 10, "6", "612", "0"]]
    client = BinancePublicClient(
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
        )
    )

    with pytest.raises(RuntimeError, match="pagination did not advance"):
        client.fetch_klines("BTCUSDT", start_ms=0, end_ms=3_600_000)


def test_validate_hourly_frame_rejects_gap() -> None:
    index = pd.to_datetime(["2026-01-01T00:00Z", "2026-01-01T02:00Z"])
    frame = pd.DataFrame({"close": [1.0, 1.1]}, index=index)

    with pytest.raises(ValueError, match="hourly gap"):
        validate_hourly_frame(frame)


def test_validate_hourly_frame_rejects_non_utc_timezone() -> None:
    frame = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5]},
        index=pd.date_range("2026-01-01", periods=1, freq="h", tz="Asia/Shanghai"),
    )

    with pytest.raises(ValueError, match="UTC"):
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


def test_atomic_parquet_uses_unique_temps_and_cleans_them_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: list[Path] = []

    def fail_write(self: pd.DataFrame, path: Path, **kwargs: object) -> None:
        paths.append(Path(path))
        raise RuntimeError("parquet failed")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_write)
    frame = pd.DataFrame({"close": [1.0]})

    for _ in range(2):
        with pytest.raises(RuntimeError, match="parquet failed"):
            write_parquet_atomic(frame, tmp_path / "BTCUSDT.parquet")

    assert len(set(paths)) == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_write_market_directory_records_manifest_and_loads_market_data(tmp_path: Path) -> None:
    root = tmp_path / "market"
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC", name="timestamp")
    for symbol, close in (("BTCUSDT", [100.0, 101.0]), ("ETHUSDT", [200.0, 201.0])):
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
        write_market_directory(
            root,
            symbol,
            klines,
            funding,
            downloaded_at="2026-01-03T04:05:06Z",
        )

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"] == [
        {
            "symbol": "BTCUSDT",
            "file": "BTCUSDT/funding.parquet",
            "sha256": hashlib.sha256(
                (root / "BTCUSDT" / "funding.parquet").read_bytes()
            ).hexdigest(),
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-01-01T01:00:00Z",
            "downloaded_at": "2026-01-03T04:05:06Z",
            "rows": 2,
        },
        {
            "symbol": "BTCUSDT",
            "file": "BTCUSDT/klines.parquet",
            "sha256": hashlib.sha256(
                (root / "BTCUSDT" / "klines.parquet").read_bytes()
            ).hexdigest(),
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-01-01T01:00:00Z",
            "downloaded_at": "2026-01-03T04:05:06Z",
            "rows": 2,
        },
        {
            "symbol": "ETHUSDT",
            "file": "ETHUSDT/funding.parquet",
            "sha256": hashlib.sha256(
                (root / "ETHUSDT" / "funding.parquet").read_bytes()
            ).hexdigest(),
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-01-01T01:00:00Z",
            "downloaded_at": "2026-01-03T04:05:06Z",
            "rows": 2,
        },
        {
            "symbol": "ETHUSDT",
            "file": "ETHUSDT/klines.parquet",
            "sha256": hashlib.sha256(
                (root / "ETHUSDT" / "klines.parquet").read_bytes()
            ).hexdigest(),
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-01-01T01:00:00Z",
            "downloaded_at": "2026-01-03T04:05:06Z",
            "rows": 2,
        },
    ]

    market = load_market_directory(root)

    assert market.close.columns.tolist() == ["BTCUSDT", "ETHUSDT"]
    assert market.close.loc[index[-1], "BTCUSDT"] == 101.0
    assert market.funding_rate.loc[index[0], "ETHUSDT"] == 0.0001


def test_load_market_directory_rejects_manifest_checksum_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "market"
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
    write_market_directory(
        root,
        "BTCUSDT",
        frame,
        pd.DataFrame({"funding_rate": [0.0001]}, index=frame.index),
        downloaded_at="2026-01-03T04:05:06Z",
    )
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_market_directory(root)


@pytest.mark.parametrize("symbol", ["", "btcUSDT", "BTC-USDT", "BTC/USDT", "../BTCUSDT"])
def test_write_market_directory_rejects_invalid_symbol(tmp_path: Path, symbol: str) -> None:
    index = pd.date_range("2026-01-01", periods=1, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "quote_volume": [10.0]},
        index=index,
    )
    funding = pd.DataFrame({"funding_rate": [0.0001]}, index=index)

    with pytest.raises(ValueError, match="invalid market symbol"):
        write_market_directory(
            tmp_path / "market", symbol, klines, funding, downloaded_at="2026-01-03T04:05:06Z"
        )


@pytest.mark.parametrize(
    "file_name",
    [
        "/tmp/klines.parquet",
        "../klines.parquet",
        "BTCUSDT/../klines.parquet",
        "BTCUSDT/a/klines.parquet",
    ],
)
def test_load_market_directory_rejects_escaping_manifest_file_path(
    tmp_path: Path, file_name: str
) -> None:
    root = _write_single_market(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][1]["file"] = file_name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="directory contract"):
        load_market_directory(root)


def test_load_market_directory_rejects_file_resolved_outside_symbol_directory(
    tmp_path: Path,
) -> None:
    root = _write_single_market(tmp_path)
    outside = tmp_path / "outside.parquet"
    write_parquet_atomic(pd.DataFrame({"close": [1.0]}), outside)
    linked_path = root / "BTCUSDT" / "klines.parquet"
    linked_path.unlink()
    linked_path.symlink_to(outside)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][1]["sha256"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="within symbol directory"):
        load_market_directory(root)


def test_load_market_directory_rejects_invalid_manifest_symbol(tmp_path: Path) -> None:
    root = _write_single_market(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["symbol"] = "../BTCUSDT"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid market symbol"):
        load_market_directory(root)


@pytest.mark.parametrize(
    "field, value",
    [("rows", 3), ("start", "2026-01-01T01:00:00Z"), ("end", "2026-01-01T02:00:00Z")],
)
def test_load_market_directory_rejects_manifest_frame_metadata_mismatch(
    tmp_path: Path, field: str, value: int | str
) -> None:
    root = _write_single_market(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][1][field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest metadata mismatch"):
        load_market_directory(root)


def test_load_market_directory_rejects_non_utc_manifest_download_time(tmp_path: Path) -> None:
    root = _write_single_market(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["downloaded_at"] = "2026-01-03T12:05:06+08:00"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="downloaded_at must be a UTC timestamp"):
        load_market_directory(root)


def test_load_market_directory_rejects_non_utc_funding_timestamp(tmp_path: Path) -> None:
    root = tmp_path / "market"
    index = pd.date_range("2026-01-01", periods=1, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "quote_volume": [10.0]},
        index=index,
    )
    funding = pd.DataFrame(
        {"funding_rate": [0.0001]},
        index=pd.date_range(
            "2026-01-01", periods=1, freq="h", tz="Asia/Shanghai", name="timestamp"
        ),
    )

    with pytest.raises(ValueError, match="UTC"):
        write_market_directory(
            root, "BTCUSDT", klines, funding, downloaded_at="2026-01-03T04:05:06Z"
        )


@pytest.mark.parametrize(
    "second_index",
    [
        pd.date_range("2026-01-01T01:00:00Z", periods=2, freq="h", name="timestamp"),
        pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="h", name="timestamp"),
    ],
)
def test_load_market_directory_rejects_misaligned_kline_panel(
    tmp_path: Path, second_index: pd.DatetimeIndex
) -> None:
    root = _write_single_market(tmp_path, symbol="BTCUSDT")
    _write_single_market(tmp_path, symbol="ETHUSDT", index=second_index)

    with pytest.raises(ValueError, match="kline index mismatch"):
        load_market_directory(root)


def test_load_market_directory_rejects_quote_volume_nan_in_final_panel(tmp_path: Path) -> None:
    root = _write_single_market(tmp_path, symbol="BTCUSDT")
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {
            "open": [1.0, 1.0],
            "high": [2.0, 2.0],
            "low": [0.5, 0.5],
            "close": [1.5, 1.5],
            "quote_volume": [10.0, float("nan")],
        },
        index=index,
    )
    funding = pd.DataFrame({"funding_rate": [0.0001]}, index=index[:1])
    write_market_directory(root, "ETHUSDT", klines, funding, downloaded_at="2026-01-03T04:05:06Z")

    with pytest.raises(ValueError, match="market panel contains missing values"):
        load_market_directory(root)


def test_load_market_directory_preserves_sparse_funding_timestamps(tmp_path: Path) -> None:
    root = _write_single_market(tmp_path, symbol="BTCUSDT")
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {
            "open": [1.0, 1.0],
            "high": [2.0, 2.0],
            "low": [0.5, 0.5],
            "close": [1.5, 1.5],
            "quote_volume": [10.0, 10.0],
        },
        index=index,
    )
    funding = pd.DataFrame({"funding_rate": [0.0002]}, index=index[1:])
    write_market_directory(root, "ETHUSDT", klines, funding, downloaded_at="2026-01-03T04:05:06Z")

    market = load_market_directory(root)

    assert market.funding_rate.index.equals(index)
    assert pd.isna(market.funding_rate.loc[index[0], "ETHUSDT"])
    assert market.funding_rate.loc[index[1], "ETHUSDT"] == 0.0002


def test_load_market_directory_accepts_complete_eight_hour_funding_schedule(
    tmp_path: Path,
) -> None:
    root = tmp_path / "market"
    index = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC", name="timestamp")
    funding_index = index[::8]
    klines = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "quote_volume": 100_000_000.0,
        },
        index=index,
    )
    write_market_directory(
        root,
        "BTCUSDT",
        klines,
        pd.DataFrame({"funding_rate": 0.0001}, index=funding_index),
        downloaded_at="2026-01-02T00:00:00Z",
    )

    market = load_market_directory(root)

    assert market.funding_rate.index.equals(funding_index)
    assert market.funding_rate["BTCUSDT"].eq(0.0001).all()


@pytest.mark.parametrize(
    ("funding_index", "rates", "message"),
    [
        ([0, 16], [0.0001, 0.0001], "gap"),
        ([13, 16], [0.0001, 0.0001], "boundaries"),
        ([0, 8], [0.0001, 0.0001], "boundaries"),
        ([0, 8, 16], [0.0001, float("inf"), 0.0001], "finite"),
    ],
)
def test_load_market_directory_rejects_incomplete_or_invalid_funding_schedule(
    tmp_path: Path,
    funding_index: list[int],
    rates: list[float],
    message: str,
) -> None:
    root = tmp_path / "market"
    index = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "quote_volume": 100_000_000.0,
        },
        index=index,
    )
    write_market_directory(
        root,
        "BTCUSDT",
        klines,
        pd.DataFrame({"funding_rate": rates}, index=index[funding_index]),
        downloaded_at="2026-01-02T00:00:00Z",
    )

    with pytest.raises(ValueError, match=message):
        load_market_directory(root)


def test_load_market_directory_rejects_funding_timestamp_off_kline_grid(
    tmp_path: Path,
) -> None:
    root = tmp_path / "market"
    index = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "quote_volume": 100_000_000.0,
        },
        index=index,
    )
    funding_index = pd.date_range(index[0], periods=3, freq="8h", name="timestamp")
    funding_index = funding_index.delete(1).insert(
        1,
        pd.Timestamp("2026-01-01T08:30:00Z"),
    )
    write_market_directory(
        root,
        "BTCUSDT",
        klines,
        pd.DataFrame({"funding_rate": 0.0001}, index=funding_index),
        downloaded_at="2026-01-02T00:00:00Z",
    )

    with pytest.raises(ValueError, match="kline index"):
        load_market_directory(root)


def _write_single_market(
    tmp_path: Path, symbol: str = "BTCUSDT", index: pd.DatetimeIndex | None = None
) -> Path:
    root = tmp_path / "market"
    if index is None:
        index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC", name="timestamp")
    klines = pd.DataFrame(
        {
            "open": [1.0] * len(index),
            "high": [2.0] * len(index),
            "low": [0.5] * len(index),
            "close": [1.5] * len(index),
            "quote_volume": [10.0] * len(index),
        },
        index=index,
    )
    funding = pd.DataFrame({"funding_rate": [0.0001]}, index=index[:1])
    write_market_directory(root, symbol, klines, funding, downloaded_at="2026-01-03T04:05:06Z")
    return root
