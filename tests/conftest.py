import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_mr.config import AppConfig, load_config
from crypto_mr.types import MarketData


SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "SUIUSDT",
    "LTCUSDT",
    "SOLUSDT",
    "BNBUSDT",
)


@pytest.fixture
def app_config() -> AppConfig:
    return load_config(Path("configs/research.yaml"))


@pytest.fixture
def small_market_data() -> MarketData:
    hours = 4_400
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    step = np.arange(hours)
    common = np.exp(0.00005 * step + 0.003 * np.sin(step / 48))
    close = pd.DataFrame(
        {
            symbol: (100.0 + rank * 10.0) * common * np.exp(0.01 * np.sin(step / (18 + rank)))
            for rank, symbol in enumerate(SYMBOLS)
        },
        index=index,
    )
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.DataFrame(np.maximum(open_, close) * 1.001, index=index, columns=SYMBOLS)
    low = pd.DataFrame(np.minimum(open_, close) * 0.999, index=index, columns=SYMBOLS)
    quote_volume = pd.DataFrame(100_000_000.0, index=index, columns=SYMBOLS)
    funding = pd.DataFrame(0.0001, index=index, columns=SYMBOLS)
    return MarketData(open_, high, low, close, quote_volume, funding)


@pytest.fixture
def small_market_directory(tmp_path: Path, small_market_data: MarketData) -> Path:
    root = tmp_path / "market"
    files: list[dict[str, object]] = []
    for symbol in SYMBOLS:
        folder = root / symbol
        folder.mkdir(parents=True)
        pd.DataFrame(
            {
                "open": small_market_data.open[symbol],
                "high": small_market_data.high[symbol],
                "low": small_market_data.low[symbol],
                "close": small_market_data.close[symbol],
                "quote_volume": small_market_data.quote_volume[symbol],
            }
        ).to_parquet(folder / "klines.parquet")
        small_market_data.funding_rate[[symbol]].rename(
            columns={symbol: "funding_rate"}
        ).to_parquet(folder / "funding.parquet")
        for name in ("klines.parquet", "funding.parquet"):
            path = folder / name
            files.append(
                {
                    "symbol": symbol,
                    "file": str(path.relative_to(root)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    (root / "manifest.json").write_text(
        json.dumps({"files": files}, sort_keys=True),
        encoding="utf-8",
    )
    return root
