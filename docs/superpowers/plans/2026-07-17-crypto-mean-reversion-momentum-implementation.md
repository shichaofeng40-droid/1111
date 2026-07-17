# 加密货币均值回归 + 趋势动能策略 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个可复现、无未来函数、计入手续费/滑点/资金费率的 Binance USDT 永续多币种回测系统，实现残差均值回归主信号、趋势辅助过滤和可关闭的大模型事件风险层。

**Architecture:** 使用 Python 3.12 小型包，pandas DataFrame 作为模块间的时间序列接口，Pydantic 负责配置和模型输出校验。数据、币池、信号、组合、模型过滤、回测和报告保持单向依赖；第一版只有研究与回测命令，不包含交易所私有接口和实盘下单。

**Tech Stack:** Python 3.12、NumPy、pandas、httpx、Pydantic 2、PyYAML、PyArrow、pytest、Ruff

## Global Constraints

- 设计规格以 `docs/superpowers/specs/2026-07-17-crypto-mean-reversion-momentum-design.md` 为唯一业务事实来源。
- 核心候选固定为 `BTCUSDT, ETHUSDT, XRPUSDT, DOGEUSDT, LINKUSDT, SUIUSDT, LTCUSDT`。
- 条件候选固定为 `SOLUSDT, BNBUSDT`；`1000PEPEUSDT` 默认关闭。
- 活跃交易币池最多 7 个，少于 6 个时停止新开仓。
- 所有标的共用同一组信号、币池和风险参数，禁止单币种调参。
- 信号只读取已收盘 1h K 线，订单只能在下一根 1h K 线开盘成交。
- 第一版不使用 KDJ、RSI、MACD、机器学习价格预测、自动调参或在线自我进化。
- 回测必须计入每边 5 bps taker 手续费、默认每边 2 bps 滑点和实际时间戳资金费率。
- `model.mode` 支持 `cloud | local | off`，默认 `cloud/deepseek`；任何模型故障回退为纯规则结果。
- 大模型只能保持、缩减或阻止核心候选仓位，不能新建、放大或反转交易。
- 不读取、不修改 `sources/` 下的任何文件。
- 每个任务采用测试先行，并在任务通过后单独提交。

---

## File Structure

```text
pyproject.toml
configs/research.yaml
src/crypto_mr/__init__.py
src/crypto_mr/config.py
src/crypto_mr/types.py
src/crypto_mr/data.py
src/crypto_mr/universe.py
src/crypto_mr/signals.py
src/crypto_mr/portfolio.py
src/crypto_mr/model_filter/__init__.py
src/crypto_mr/model_filter/schema.py
src/crypto_mr/model_filter/providers.py
src/crypto_mr/model_filter/service.py
src/crypto_mr/backtest.py
src/crypto_mr/metrics.py
src/crypto_mr/walk_forward.py
src/crypto_mr/cli.py
tests/conftest.py
tests/test_config.py
tests/test_data.py
tests/test_universe.py
tests/test_signals.py
tests/test_portfolio.py
tests/test_model_filter.py
tests/test_backtest.py
tests/test_metrics.py
tests/test_walk_forward.py
tests/test_cli.py
```

职责边界：

- `config.py` 只做配置解析和交叉字段校验。
- `types.py` 只保存跨模块不可变数据结构。
- `data.py` 只负责公开市场数据、缓存和数据质量。
- `universe.py` 只决定某一时点哪些标的可作为参考或交易对象。
- `signals.py` 只产生连续信号和趋势缩放，不决定最终仓位。
- `portfolio.py` 只把信号转换为受限目标权重。
- `model_filter/` 只处理事件风险动作，不能依赖信号内部实现。
- `backtest.py` 只推进时间、执行上一周期订单和记账。
- `metrics.py` 与 `walk_forward.py` 只读取回测结果，不反向影响策略。
- `cli.py` 只组装上述模块，不承载业务公式。

### Task 1: 项目骨架、配置与共享类型

**Files:**
- Create: `pyproject.toml`
- Create: `configs/research.yaml`
- Create: `src/crypto_mr/__init__.py`
- Create: `src/crypto_mr/config.py`
- Create: `src/crypto_mr/types.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Produces: `load_config(path: Path) -> AppConfig`
- Produces: `UniverseSnapshot`, `Trade`, `MarketData`, `BacktestResult`
- Consumes: 无

- [ ] **Step 1: 写配置失败测试**

```python
# tests/test_config.py
from pathlib import Path

import pytest

from crypto_mr.config import load_config


def test_research_config_freezes_confirmed_boundaries() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    assert cfg.universe.core == (
        "BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT",
        "LINKUSDT", "SUIUSDT", "LTCUSDT",
    )
    assert cfg.universe.conditional == ("SOLUSDT", "BNBUSDT")
    assert cfg.universe.experimental == ("1000PEPEUSDT",)
    assert cfg.universe.experimental_enabled is False
    assert cfg.universe.max_active == 7
    assert cfg.universe.min_active == 6
    assert cfg.model.mode == "cloud"
    assert cfg.model.cloud_provider == "deepseek"


def test_rejects_per_symbol_parameters(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("per_symbol:\\n  BTCUSDT:\\n    entry_z: 2.0\\n", encoding="utf-8")
    with pytest.raises(ValueError, match="per_symbol"):
        load_config(path)
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_config.py -v`

Expected: collection fails with `ModuleNotFoundError: No module named 'crypto_mr'`.

- [ ] **Step 3: 创建最小包、类型和严格配置模型**

`pyproject.toml` 使用以下完整内容：

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "crypto-mr"
version = "0.1.0"
description = "Cost-aware Binance perpetual mean reversion research"
requires-python = ">=3.12"
dependencies = [
  "httpx>=0.27,<1",
  "numpy>=2,<3",
  "pandas>=2.2,<3",
  "pydantic>=2.8,<3",
  "pyarrow>=17,<20",
  "PyYAML>=6,<7",
]

[project.optional-dependencies]
dev = [
  "pytest>=8,<9",
  "ruff>=0.6,<1",
]

[project.scripts]
crypto-mr = "crypto_mr.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src/crypto_mr"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py312"
```

`src/crypto_mr/config.py` 使用以下公开模型和加载入口：

```python
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class UniverseConfig(StrictModel):
    core: tuple[str, ...]
    conditional: tuple[str, ...]
    experimental: tuple[str, ...]
    experimental_enabled: bool = False
    max_active: int = 7
    min_active: int = 6
    reference_limit: int = 15
    reference_minimum: int = 8
    listing_days: int = 180
    median_daily_quote_volume: float = 50_000_000
    p10_daily_quote_volume: float = 20_000_000
    max_missing_rate: float = 0.005
    min_market_correlation: float = 0.75
    max_vr24: float = 1.0
    min_reverting_window_share: float = 0.60


class SignalConfig(StrictModel):
    beta_hours: int = 720
    residual_hours: int = 24
    scale_hours: int = 72
    entry_z: float = 1.5
    exit_z: float = 0.3
    max_holding_hours: int = 48
    fast_ma_hours: int = 24
    slow_ma_hours: int = 96


class RiskConfig(StrictModel):
    max_positions_per_side: int = 3
    min_positions_per_side: int = 2
    max_symbol_weight: float = 0.15
    max_gross_exposure: float = 1.50
    stressed_gross_exposure: float = 0.75
    max_net_exposure: float = 0.10
    meme_cluster_weight: float = 0.15
    jump_sigma: float = 6.0
    jump_block_hours: int = 24


class CostConfig(StrictModel):
    taker_bps: float = 5.0
    slippage_bps: float = 2.0
    funding_reduce_bps: float = 2.0
    funding_block_bps: float = 5.0


class ModelConfig(StrictModel):
    mode: Literal["cloud", "local", "off"] = "cloud"
    cloud_provider: Literal["deepseek", "qwen", "openai"] = "deepseek"
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    openai_base_url: str = "https://api.openai.com/v1"
    local_base_url: str = "http://127.0.0.1:8080/v1"
    deepseek_fast_model: str = "deepseek-v4-flash"
    deepseek_review_model: str = "deepseek-v4-pro"
    qwen_model: str = "qwen3.7-plus"
    local_model: str = "Qwen3.5-9B-MLX-4bit"
    timeout_seconds: float = 15.0


class AppConfig(StrictModel):
    universe: UniverseConfig
    signal: SignalConfig
    risk: RiskConfig
    costs: CostConfig
    model: ModelConfig

    @model_validator(mode="after")
    def validate_boundaries(self) -> "AppConfig":
        if self.universe.min_active > self.universe.max_active:
            raise ValueError("min_active cannot exceed max_active")
        return self


def load_config(path: Path) -> AppConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "per_symbol" in raw:
        raise ValueError("per_symbol parameters are forbidden")
    return AppConfig.model_validate(raw)
```

`src/crypto_mr/types.py` 定义冻结 dataclass：

```python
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
```

创建 `configs/research.yaml`：

```yaml
universe:
  core:
    - BTCUSDT
    - ETHUSDT
    - XRPUSDT
    - DOGEUSDT
    - LINKUSDT
    - SUIUSDT
    - LTCUSDT
  conditional:
    - SOLUSDT
    - BNBUSDT
  experimental:
    - 1000PEPEUSDT
  experimental_enabled: false
  max_active: 7
  min_active: 6
  reference_limit: 15
  reference_minimum: 8
  listing_days: 180
  median_daily_quote_volume: 50000000
  p10_daily_quote_volume: 20000000
  max_missing_rate: 0.005
  min_market_correlation: 0.75
  max_vr24: 1.0
  min_reverting_window_share: 0.60
signal:
  beta_hours: 720
  residual_hours: 24
  scale_hours: 72
  entry_z: 1.5
  exit_z: 0.3
  max_holding_hours: 48
  fast_ma_hours: 24
  slow_ma_hours: 96
risk:
  max_positions_per_side: 3
  min_positions_per_side: 2
  max_symbol_weight: 0.15
  max_gross_exposure: 1.50
  stressed_gross_exposure: 0.75
  max_net_exposure: 0.10
  meme_cluster_weight: 0.15
  jump_sigma: 6.0
  jump_block_hours: 24
costs:
  taker_bps: 5.0
  slippage_bps: 2.0
  funding_reduce_bps: 2.0
  funding_block_bps: 5.0
model:
  mode: cloud
  cloud_provider: deepseek
  deepseek_base_url: https://api.deepseek.com/v1
  qwen_base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  openai_base_url: https://api.openai.com/v1
  local_base_url: http://127.0.0.1:8080/v1
  deepseek_fast_model: deepseek-v4-flash
  deepseek_review_model: deepseek-v4-pro
  qwen_model: qwen3.7-plus
  local_model: Qwen3.5-9B-MLX-4bit
  timeout_seconds: 15.0
```

- [ ] **Step 4: 运行测试和静态检查**

Run: `python -m pytest tests/test_config.py -v`

Expected: `2 passed`.

Run: `python -m ruff check src tests`

Expected: `All checks passed!`

- [ ] **Step 5: 提交**

```bash
git add pyproject.toml configs/research.yaml src/crypto_mr tests/test_config.py
git commit -m "feat: add strategy configuration foundation"
```

### Task 2: Binance 公开数据、缓存与完整性校验

**Files:**
- Create: `src/crypto_mr/data.py`
- Create: `tests/test_data.py`

**Interfaces:**
- Consumes: `AppConfig`
- Produces: `BinancePublicClient.fetch_klines(...) -> pd.DataFrame`
- Produces: `BinancePublicClient.fetch_funding(...) -> pd.DataFrame`
- Produces: `write_parquet_atomic(frame, path)`, `read_parquet(path)`
- Produces: `validate_hourly_frame(frame) -> None`

- [ ] **Step 1: 写分页、字段和缺口测试**

```python
# tests/test_data.py
from pathlib import Path

import httpx
import pandas as pd
import pytest

from crypto_mr.data import BinancePublicClient, validate_hourly_frame, write_parquet_atomic


def test_fetch_klines_normalizes_utc_columns() -> None:
    payload = [[0, "100", "105", "99", "102", "12", 3_599_999, "1224", 10, "6", "612", "0"]]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    client = BinancePublicClient(httpx.Client(transport=transport))
    frame = client.fetch_klines("BTCUSDT", start_ms=0, end_ms=3_600_000)
    assert list(frame.columns) == [
        "open", "high", "low", "close", "volume", "quote_volume", "trades"
    ]
    assert str(frame.index.tz) == "UTC"
    assert frame.iloc[0]["close"] == 102.0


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
    assert pd.read_parquet(path).equals(frame)
    assert not path.with_suffix(".parquet.tmp").exists()
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_data.py -v`

Expected: fails with `ModuleNotFoundError: No module named 'crypto_mr.data'`.

- [ ] **Step 3: 实现公开客户端和缓存**

`src/crypto_mr/data.py` 必须满足以下约束：

```python
from pathlib import Path

import httpx
import pandas as pd

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_base",
    "taker_quote", "ignore",
]


class BinancePublicClient:
    def __init__(self, client: httpx.Client | None = None) -> None:
        self.client = client or httpx.Client(
            base_url="https://fapi.binance.com",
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
                "/fapi/v1/klines",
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
                "/fapi/v1/fundingRate",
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
            columns=["open", "high", "low", "close", "volume", "quote_volume", "trades"],
            index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
        )
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "trades"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric)
    frame.index = pd.to_datetime(frame.pop("open_time"), unit="ms", utc=True)
    frame.index.name = "timestamp"
    return frame[numeric].sort_index()


def validate_hourly_frame(frame: pd.DataFrame) -> None:
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("timestamps must be unique and increasing")
    if len(frame) > 1 and not frame.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("hourly gap detected")
    if frame[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("OHLC contains missing values")


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp)
    temp.replace(path)
```

`fetch_funding` 与 K 线一样使用显式游标分页，游标始终设为最后一条 `fundingTime + 1`；禁止递归和隐式无限重试。HTTP 429/5xx 只在 CLI 组装层重试一次，数据函数本身抛出异常。

本地目录格式固定为 `data/raw/<SYMBOL>/klines.parquet`、`data/raw/<SYMBOL>/funding.parquet` 和 `data/raw/manifest.json`。manifest 记录标的、起止时间、下载时间、行数和 SHA-256；后续模块只能通过 `load_market_directory(path) -> MarketData` 读取。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/test_data.py -v`

Expected: `3 passed`.

- [ ] **Step 5: 提交**

```bash
git add src/crypto_mr/data.py tests/test_data.py
git commit -m "feat: add Binance public market data"
```

### Task 3: 参考币池与动态交易币池

**Files:**
- Create: `src/crypto_mr/universe.py`
- Create: `tests/test_universe.py`

**Interfaces:**
- Consumes: `UniverseConfig`, 30 日流动性表、每小时收益表
- Produces: `select_reference_universe(stats, cfg) -> tuple[str, ...]`
- Produces: `compute_candidate_diagnostics(returns, reference, candidates) -> pd.DataFrame`
- Produces: `select_trade_universe(timestamp, diagnostics, cfg) -> UniverseSnapshot`

- [ ] **Step 1: 写参考池、条件补位和停手机制测试**

```python
# tests/test_universe.py
from datetime import datetime, timezone

import pandas as pd

from crypto_mr.config import load_config
from crypto_mr.universe import select_reference_universe, select_trade_universe


def test_reference_pool_uses_liquidity_and_quality() -> None:
    cfg = load_config(__import__("pathlib").Path("configs/research.yaml")).universe
    stats = pd.DataFrame(
        {
            "listing_days": [300, 300, 300],
            "median_quote_volume": [90e6, 80e6, 40e6],
            "p10_quote_volume": [40e6, 30e6, 30e6],
            "missing_rate": [0.0, 0.0, 0.0],
        },
        index=["BTCUSDT", "ETHUSDT", "LOWUSDT"],
    )
    assert select_reference_universe(stats, cfg) == ("BTCUSDT", "ETHUSDT")


def test_conditionals_fill_failed_core_up_to_seven() -> None:
    cfg = load_config(__import__("pathlib").Path("configs/research.yaml")).universe
    symbols = list(cfg.core) + list(cfg.conditional)
    diagnostics = pd.DataFrame(
        {
            "eligible": [True, True, True, True, True, False, False, True, True],
            "median_quote_volume": [9, 8, 7, 6, 5, 4, 3, 11, 10],
        },
        index=symbols,
    )
    snapshot = select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    )
    assert snapshot.active == (
        "BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT",
        "LINKUSDT", "SOLUSDT", "BNBUSDT",
    )
    assert snapshot.allow_new_entries is True


def test_fewer_than_six_disables_new_entries() -> None:
    cfg = load_config(__import__("pathlib").Path("configs/research.yaml")).universe
    diagnostics = pd.DataFrame(
        {"eligible": [True, True, True, True, True], "median_quote_volume": [5, 4, 3, 2, 1]},
        index=cfg.core[:5],
    )
    snapshot = select_trade_universe(
        datetime(2026, 7, 13, tzinfo=timezone.utc), diagnostics, cfg
    )
    assert len(snapshot.active) == 5
    assert snapshot.allow_new_entries is False
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_universe.py -v`

Expected: fails with `ModuleNotFoundError: No module named 'crypto_mr.universe'`.

- [ ] **Step 3: 实现统一准入规则**

核心选择代码采用可审计的布尔表达式：

```python
def eligible_mask(diagnostics: pd.DataFrame, cfg: UniverseConfig) -> pd.Series:
    return (
        (diagnostics["market_correlation"] >= cfg.min_market_correlation)
        & (diagnostics["vr24"] <= cfg.max_vr24)
        & (diagnostics["reverting_window_share"] >= cfg.min_reverting_window_share)
        & diagnostics["liquid"]
        & diagnostics["data_ok"]
    )


def select_trade_universe(
    timestamp: datetime,
    diagnostics: pd.DataFrame,
    cfg: UniverseConfig,
) -> UniverseSnapshot:
    passed = set(diagnostics.index[diagnostics["eligible"]])
    reference = tuple(diagnostics.attrs.get("reference", tuple(diagnostics.index)))
    active = [symbol for symbol in cfg.core if symbol in passed]
    conditional = sorted(
        (symbol for symbol in cfg.conditional if symbol in passed),
        key=lambda symbol: float(diagnostics.loc[symbol, "median_quote_volume"]),
        reverse=True,
    )
    for symbol in conditional:
        if len(active) >= cfg.max_active:
            break
        active.append(symbol)
    if cfg.experimental_enabled:
        for symbol in cfg.experimental:
            if symbol in passed and len(active) < cfg.max_active:
                active.append(symbol)
    return UniverseSnapshot(
        timestamp=timestamp,
        reference=reference,
        active=tuple(active[: cfg.max_active]),
        allow_new_entries=(
            len(active) >= cfg.min_active
            and len(reference) >= cfg.reference_minimum
        ),
    )
```

`variance_ratio(values, q=24)` 使用 `Var(sum of q consecutive residuals) / (q * Var(residuals))`；`compute_candidate_diagnostics` 使用过去 30 日计算相关性和流动性状态，过去 60 日计算 `VR24` 与 14 日滚动窗口占比。输入不足时指标为 `NaN` 且 `eligible=False`。参考池只按流动性、上市时长和数据质量筛选，排序后截取 `reference_limit`。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/test_universe.py -v`

Expected: `3 passed`.

- [ ] **Step 5: 提交**

```bash
git add src/crypto_mr/universe.py tests/test_universe.py
git commit -m "feat: add dynamic trading universe"
```

### Task 4: 残差均值回归信号与趋势过滤

**Files:**
- Create: `src/crypto_mr/signals.py`
- Create: `tests/test_signals.py`

**Interfaces:**
- Consumes: 收盘价宽表、`SignalConfig`、参考币池
- Produces: `market_factor(close, reference) -> pd.Series`
- Produces: `residual_zscore(close, reference, cfg) -> pd.DataFrame`
- Produces: `trend_scale(close, cfg) -> pd.DataFrame`
- Produces: `market_stress(close, cfg) -> pd.Series`

- [ ] **Step 1: 写因子、残差方向和趋势缩放测试**

```python
# tests/test_signals.py
import numpy as np
import pandas as pd

from crypto_mr.config import SignalConfig
from crypto_mr.signals import market_factor, residual_zscore, trend_scale


def price_frame(hours: int = 900) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    market = np.exp(np.arange(hours) * 0.0002)
    frame = pd.DataFrame(
        {
            "BTCUSDT": 100 * market,
            "ETHUSDT": 50 * market,
            "XRPUSDT": 2 * market,
            "DOGEUSDT": 1 * market,
            "LINKUSDT": 10 * market,
            "SUIUSDT": 3 * market,
        },
        index=index,
    )
    frame.loc[frame.index[-24]:, "DOGEUSDT"] *= np.linspace(1.0, 0.75, 24)
    return frame


def test_market_factor_is_cross_sectional_median_return() -> None:
    close = price_frame()
    factor = market_factor(close, tuple(close.columns))
    expected = np.log(close).diff().median(axis=1)
    pd.testing.assert_series_equal(factor, expected, check_names=False)


def test_negative_residual_produces_negative_zscore() -> None:
    close = price_frame()
    z = residual_zscore(close, tuple(close.columns), SignalConfig())
    assert z.iloc[-1]["DOGEUSDT"] < -1.5


def test_uptrend_reduces_short_scale() -> None:
    close = price_frame()
    close["BTCUSDT"] *= np.exp(np.arange(len(close)) * 0.001)
    scale = trend_scale(close, SignalConfig())
    assert scale.iloc[-1]["BTCUSDT_short"] in {0.0, 0.5}
    assert scale.iloc[-1]["BTCUSDT_long"] == 1.0
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_signals.py -v`

Expected: fails with `ModuleNotFoundError: No module named 'crypto_mr.signals'`.

- [ ] **Step 3: 实现信号公式**

`src/crypto_mr/signals.py` 使用向量化 pandas 运算：

```python
import numpy as np
import pandas as pd

from crypto_mr.config import SignalConfig


def market_factor(close: pd.DataFrame, reference: tuple[str, ...]) -> pd.Series:
    returns = np.log(close.loc[:, list(reference)]).diff()
    return returns.median(axis=1).rename("market_factor")


def residual_returns(
    close: pd.DataFrame,
    reference: tuple[str, ...],
    beta_hours: int,
) -> pd.DataFrame:
    returns = np.log(close).diff()
    factor = market_factor(close, reference)
    factor_var = factor.rolling(beta_hours, min_periods=beta_hours).var()
    beta = returns.rolling(beta_hours, min_periods=beta_hours).cov(factor).div(
        factor_var, axis=0
    )
    return returns.sub(beta.mul(factor, axis=0))


def residual_zscore(
    close: pd.DataFrame,
    reference: tuple[str, ...],
    cfg: SignalConfig,
) -> pd.DataFrame:
    residual = residual_returns(close, reference, cfg.beta_hours)
    deviation = residual.rolling(
        cfg.residual_hours, min_periods=cfg.residual_hours
    ).sum()
    scale = deviation.rolling(
        cfg.scale_hours, min_periods=cfg.scale_hours
    ).std(ddof=1)
    return deviation.div(scale.replace(0.0, np.nan))


def trend_scale(close: pd.DataFrame, cfg: SignalConfig) -> pd.DataFrame:
    fast = close.rolling(cfg.fast_ma_hours, min_periods=cfg.fast_ma_hours).mean()
    slow = close.rolling(cfg.slow_ma_hours, min_periods=cfg.slow_ma_hours).mean()
    returns_24h = np.log(close).diff(cfg.residual_hours)
    hourly_vol = np.log(close).diff().rolling(cfg.scale_hours).std(ddof=1)
    threshold = 1.5 * hourly_vol * np.sqrt(cfg.residual_hours)
    strong_up = (close > slow) & (fast > slow)
    strong_down = (close < slow) & (fast < slow)
    extreme_up = strong_up & (returns_24h > threshold)
    extreme_down = strong_down & (returns_24h < -threshold)

    result: dict[str, pd.Series] = {}
    for symbol in close.columns:
        result[f"{symbol}_long"] = (
            pd.Series(1.0, index=close.index)
            .mask(strong_down[symbol], 0.5)
            .mask(extreme_down[symbol], 0.0)
        )
        result[f"{symbol}_short"] = (
            pd.Series(1.0, index=close.index)
            .mask(strong_up[symbol], 0.5)
            .mask(extreme_up[symbol], 0.0)
        )
    return pd.DataFrame(result, index=close.index)
```

`market_stress` 只检查 BTC 与 ETH 是否同方向极端趋势，并返回总敞口乘数 `0.5` 或 `1.0`。禁止在本任务加入额外技术指标。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/test_signals.py -v`

Expected: `3 passed`.

- [ ] **Step 5: 提交**

```bash
git add src/crypto_mr/signals.py tests/test_signals.py
git commit -m "feat: add residual mean reversion signals"
```

### Task 5: 组合构建、资金费率和风险上限

**Files:**
- Create: `src/crypto_mr/portfolio.py`
- Create: `tests/test_portfolio.py`

**Interfaces:**
- Consumes: 单时点 z-score、波动率、趋势缩放、资金费率、跳跃状态、`UniverseSnapshot`
- Produces: `update_position_intents(z, current_sides, holding_hours, cfg) -> dict[str, str]`
- Produces: `build_target_weights(...) -> pd.Series`
- Produces: `apply_event_actions(weights, actions) -> pd.Series`

- [ ] **Step 1: 写双边、资金费率、仓位上限和停机测试**

```python
# tests/test_portfolio.py
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from crypto_mr.config import load_config
from crypto_mr.portfolio import build_target_weights
from crypto_mr.types import UniverseSnapshot

SYMBOLS = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "SUIUSDT")


def snapshot(allow: bool = True) -> UniverseSnapshot:
    return UniverseSnapshot(
        timestamp=datetime(2026, 7, 17, tzinfo=timezone.utc),
        reference=SYMBOLS,
        active=SYMBOLS,
        allow_new_entries=allow,
    )


def test_builds_dollar_neutral_three_by_three_book() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    z = pd.Series([-3.0, -2.5, -2.0, 2.0, 2.5, 3.0], index=SYMBOLS)
    weights = build_target_weights(
        z=z,
        annualized_vol=pd.Series(1.0, index=SYMBOLS),
        long_scale=pd.Series(1.0, index=SYMBOLS),
        short_scale=pd.Series(1.0, index=SYMBOLS),
        funding_bps=pd.Series(0.0, index=SYMBOLS),
        jump_blocked=pd.Series(False, index=SYMBOLS),
        universe=snapshot(),
        cfg=cfg,
    )
    assert (weights.iloc[:3] > 0).all()
    assert (weights.iloc[3:] < 0).all()
    assert abs(weights.sum()) <= cfg.risk.max_net_exposure
    assert weights.abs().max() <= cfg.risk.max_symbol_weight


def test_expensive_funding_blocks_paying_direction() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    z = pd.Series([-3.0, -2.5, -2.0, 2.0, 2.5, 3.0], index=SYMBOLS)
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["BTCUSDT"] = 6.0
    weights = build_target_weights(
        z, pd.Series(1.0, index=SYMBOLS), pd.Series(1.0, index=SYMBOLS),
        pd.Series(1.0, index=SYMBOLS), funding,
        pd.Series(False, index=SYMBOLS), snapshot(), cfg,
    )
    assert weights["BTCUSDT"] == 0.0


def test_universe_pause_returns_zero_new_targets() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    weights = build_target_weights(
        pd.Series([-3, -2, -1.6, 1.6, 2, 3], index=SYMBOLS, dtype=float),
        pd.Series(1.0, index=SYMBOLS),
        pd.Series(1.0, index=SYMBOLS),
        pd.Series(1.0, index=SYMBOLS),
        pd.Series(0.0, index=SYMBOLS),
        pd.Series(False, index=SYMBOLS),
        snapshot(False),
        cfg,
    )
    assert weights.eq(0.0).all()
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_portfolio.py -v`

Expected: fails with `ModuleNotFoundError: No module named 'crypto_mr.portfolio'`.

- [ ] **Step 3: 实现候选选择和权重归一化**

实现顺序必须固定：

```python
def build_target_weights(
    z: pd.Series,
    annualized_vol: pd.Series,
    long_scale: pd.Series,
    short_scale: pd.Series,
    funding_bps: pd.Series,
    jump_blocked: pd.Series,
    universe: UniverseSnapshot,
    cfg: AppConfig,
) -> pd.Series:
    weights = pd.Series(0.0, index=z.index, dtype=float)
    if not universe.allow_new_entries:
        return weights

    active = z.reindex(universe.active).dropna()
    longs = active[active <= -cfg.signal.entry_z].sort_values().head(
        cfg.risk.max_positions_per_side
    )
    shorts = active[active >= cfg.signal.entry_z].sort_values(
        ascending=False
    ).head(cfg.risk.max_positions_per_side)
    if (
        len(longs) < cfg.risk.min_positions_per_side
        or len(shorts) < cfg.risk.min_positions_per_side
    ):
        return weights

    long_raw = (1.0 / annualized_vol[longs.index]).replace([float("inf")], 0.0)
    short_raw = (1.0 / annualized_vol[shorts.index]).replace([float("inf")], 0.0)
    long_raw *= long_scale[longs.index]
    short_raw *= short_scale[shorts.index]

    for symbol in longs.index:
        rate = funding_bps.get(symbol, 0.0)
        if rate > cfg.costs.funding_block_bps or jump_blocked.get(symbol, False):
            long_raw[symbol] = 0.0
        elif rate > cfg.costs.funding_reduce_bps:
            long_raw[symbol] *= 0.5
    for symbol in shorts.index:
        rate = -funding_bps.get(symbol, 0.0)
        if rate > cfg.costs.funding_block_bps or jump_blocked.get(symbol, False):
            short_raw[symbol] = 0.0
        elif rate > cfg.costs.funding_reduce_bps:
            short_raw[symbol] *= 0.5

    side_gross = cfg.risk.max_gross_exposure / 2.0
    if long_raw.sum() > 0:
        weights[long_raw.index] = side_gross * long_raw / long_raw.sum()
    if short_raw.sum() > 0:
        weights[short_raw.index] = -side_gross * short_raw / short_raw.sum()
    weights = weights.clip(-cfg.risk.max_symbol_weight, cfg.risk.max_symbol_weight)
    return rebalance_neutral(weights, cfg.risk.max_net_exposure)
```

`rebalance_neutral` 在单标的上限之后按较大一侧缩小到较小一侧，不放大任何仓位。`apply_event_actions` 只允许乘以 `1.0`、`0.5` 或 `0.0`。实验模式同时出现 DOGE 与 PEPE 同方向仓位时，按比例缩小该风险簇至 `meme_cluster_weight`。

`update_position_intents` 必须先处理已有仓位：多头在 `z >= -exit_z` 或持仓达到 48 小时时退出，空头在 `z <= exit_z` 或持仓达到 48 小时时退出。只有 `allow_new_entries=True` 时才把 `z <= -entry_z` 的空仓标记为新多头，把 `z >= entry_z` 的空仓标记为新空头。这个函数不读取价格未来值。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/test_portfolio.py -v`

Expected: `3 passed`.

- [ ] **Step 5: 提交**

```bash
git add src/crypto_mr/portfolio.py tests/test_portfolio.py
git commit -m "feat: add market neutral portfolio construction"
```

### Task 6: 云端、本地与关闭模式的事件风险过滤

**Files:**
- Create: `src/crypto_mr/model_filter/__init__.py`
- Create: `src/crypto_mr/model_filter/schema.py`
- Create: `src/crypto_mr/model_filter/providers.py`
- Create: `src/crypto_mr/model_filter/service.py`
- Create: `tests/test_model_filter.py`

**Interfaces:**
- Produces: `RiskAction`
- Produces: `ModelProvider.analyze(events) -> list[RiskAction]`
- Produces: `ModelRiskService.evaluate(events, candidates, as_of) -> list[RiskAction]`
- Consumes: `ModelConfig`、公开事件列表、核心策略候选方向

- [ ] **Step 1: 写关闭模式、非法输出和降级动作测试**

```python
# tests/test_model_filter.py
from datetime import datetime, timezone

from crypto_mr.config import ModelConfig
from crypto_mr.model_filter.schema import RiskAction
from crypto_mr.model_filter.service import ModelRiskService


class FakeProvider:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls = 0

    def analyze(self, events: list[dict[str, object]]) -> object:
        self.calls += 1
        return self.response


AS_OF = datetime(2026, 7, 17, tzinfo=timezone.utc)


def test_off_mode_never_calls_provider() -> None:
    provider = FakeProvider([])
    service = ModelRiskService(ModelConfig(mode="off"), [provider])
    assert service.evaluate(
        [{"headline": "exchange notice"}], {"BTCUSDT": "long"}, AS_OF
    ) == []
    assert provider.calls == 0


def test_invalid_provider_output_falls_back_to_neutral() -> None:
    provider = FakeProvider([{"symbol": "BTCUSDT", "action": "increase_long"}])
    service = ModelRiskService(ModelConfig(), [provider])
    assert service.evaluate([{"headline": "notice"}], {"BTCUSDT": "long"}, AS_OF) == []


def test_reduce_long_is_accepted_for_existing_long_candidate() -> None:
    action = RiskAction(
        symbol="BTCUSDT",
        action="reduce_long",
        event_type="exchange",
        severity="high",
        confidence=0.9,
        valid_until="2026-07-18T00:00:00Z",
        reason="withdrawals suspended",
    )
    provider = FakeProvider([action.model_dump(mode="json")])
    service = ModelRiskService(ModelConfig(), [provider])
    result = service.evaluate([{"headline": "notice"}], {"BTCUSDT": "long"}, AS_OF)
    assert result == [action]
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_model_filter.py -v`

Expected: fails because `crypto_mr.model_filter` does not exist.

- [ ] **Step 3: 实现严格 Schema、通用兼容提供商和回退服务**

`schema.py` 的动作集合只能是：

```python
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RiskAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    symbol: str = Field(pattern=r"^[A-Z0-9]+USDT$")
    action: Literal["neutral", "reduce_long", "reduce_short", "block_new"]
    event_type: str
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(ge=0.0, le=1.0)
    valid_until: datetime
    reason: str = Field(min_length=1, max_length=240)
```

`providers.py` 先定义协议，再实现通用适配器：

```python
from typing import Protocol


class ModelProvider(Protocol):
    def analyze(
        self,
        events: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raise NotImplementedError
```

`OpenAICompatibleProvider` 构造参数为 `base_url, api_key_env: str | None, model, timeout_seconds`。它只向 `/chat/completions` 发送事件批次和固定 JSON Schema；云端密钥用 `os.environ[api_key_env]` 读取，本地适配器的 `api_key_env=None` 且不得读取云端环境变量。DeepSeek、千问和本地 MLX 服务都通过配置创建这个适配器；仓库中不保存密钥。

`service.py` 使用以下安全边界：

```python
class ModelRiskService:
    def __init__(self, config: ModelConfig, providers: list[ModelProvider]) -> None:
        self.config = config
        self.providers = providers

    def evaluate(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        if self.config.mode == "off" or not events:
            return []
        for provider in self.providers:
            try:
                raw = provider.analyze(events)
                actions = [RiskAction.model_validate(item) for item in raw]
                return [
                    action
                    for action in actions
                    if action.valid_until > as_of
                    and self._allowed_for_candidate(action, candidates)
                ]
            except (KeyError, TypeError, ValueError, TimeoutError):
                continue
        return []

    @staticmethod
    def _allowed_for_candidate(
        action: RiskAction,
        candidates: dict[str, str],
    ) -> bool:
        side = candidates.get(action.symbol)
        if action.action == "neutral":
            return True
        if action.action == "block_new":
            return side in {"long", "short"}
        if action.action == "reduce_long":
            return side == "long"
        return action.action == "reduce_short" and side == "short"
```

提供商创建顺序：

- `cloud/deepseek`：DeepSeek Flash，重大关键词或置信度低于 0.7 时由 Pro 复核；故障后千问，再本地。
- `cloud/qwen`：千问，再本地。
- `cloud/openai`：仅在 CLI 环境参数为 `research` 时允许，再本地。
- `local`：只创建本地 MLX OpenAI-compatible 提供商。
- `off`：提供商列表为空。

相同事件批次使用 SHA-256 内容哈希缓存到 `data/model_cache.jsonl`；缓存记录不含密钥。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/test_model_filter.py -v`

Expected: `3 passed`.

- [ ] **Step 5: 提交**

```bash
git add src/crypto_mr/model_filter tests/test_model_filter.py
git commit -m "feat: add optional model risk filter"
```

### Task 7: 逐小时回测、下一根 K 线成交与成本记账

**Files:**
- Create: `src/crypto_mr/backtest.py`
- Create: `tests/test_backtest.py`

**Interfaces:**
- Consumes: OHLCV、资金费率、币池快照、信号、目标权重、`AppConfig`
- Produces: `execute_rebalance(...) -> tuple[pd.Series, list[Trade]]`
- Produces: `funding_cashflow(weights, equity, rates) -> float`
- Produces: `run_backtest(...) -> BacktestResult`

- [ ] **Step 1: 写下一根开盘成交、费用、资金费率和确定性测试**

```python
# tests/test_backtest.py
from pathlib import Path

import pandas as pd
import pytest

from crypto_mr.backtest import execute_rebalance, funding_cashflow
from crypto_mr.config import load_config


def test_rebalance_uses_next_open_with_adverse_slippage() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    current = pd.Series({"BTCUSDT": 0.0})
    targets = pd.Series({"BTCUSDT": 0.10})
    next_open = pd.Series({"BTCUSDT": 100.0})
    quantities, trades = execute_rebalance(
        timestamp=pd.Timestamp("2026-01-01T01:00Z"),
        current_quantities=current,
        target_weights=targets,
        equity=10_000.0,
        next_open=next_open,
        costs=cfg.costs,
    )
    trade = trades[0]
    assert trade.execution_price == pytest.approx(100.02)
    assert trade.fee == pytest.approx(0.50)
    assert trade.slippage == pytest.approx(0.20)
    assert quantities["BTCUSDT"] > 0


def test_positive_funding_is_paid_by_longs_and_received_by_shorts() -> None:
    weights = pd.Series({"BTCUSDT": 0.2, "ETHUSDT": -0.1})
    rates = pd.Series({"BTCUSDT": 0.0001, "ETHUSDT": 0.0001})
    assert funding_cashflow(weights, 10_000.0, rates) == pytest.approx(-0.10)


def test_identical_inputs_produce_identical_ledger(small_market_data, app_config) -> None:
    from crypto_mr.backtest import run_backtest

    first = run_backtest(small_market_data, app_config)
    second = run_backtest(small_market_data, app_config)
    pd.testing.assert_series_equal(first.equity, second.equity)
    pd.testing.assert_frame_equal(first.trades, second.trades)
```

在 `tests/conftest.py` 创建固定 4,400 小时夹具；价格由确定性 NumPy 序列生成，不使用随机数，不请求网络：

```python
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_mr.config import AppConfig, load_config
from crypto_mr.types import MarketData

SYMBOLS = (
    "BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT",
    "SUIUSDT", "LTCUSDT", "SOLUSDT", "BNBUSDT",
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
            symbol: (100.0 + rank * 10.0)
            * common
            * np.exp(0.01 * np.sin(step / (18 + rank)))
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
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_backtest.py -v`

Expected: fails with `ModuleNotFoundError: No module named 'crypto_mr.backtest'`.

- [ ] **Step 3: 实现执行和资金费率账本**

`execute_rebalance` 的唯一成交模型：

```python
def execute_rebalance(
    timestamp: pd.Timestamp,
    current_quantities: pd.Series,
    target_weights: pd.Series,
    equity: float,
    next_open: pd.Series,
    costs: CostConfig,
) -> tuple[pd.Series, list[Trade]]:
    quantities = current_quantities.reindex(target_weights.index, fill_value=0.0).copy()
    trades: list[Trade] = []
    slip = costs.slippage_bps / 10_000.0
    fee_rate = costs.taker_bps / 10_000.0
    for symbol, target_weight in target_weights.items():
        raw_price = float(next_open[symbol])
        current_notional = quantities[symbol] * raw_price
        target_notional = float(target_weight) * equity
        delta_notional = target_notional - current_notional
        if abs(delta_notional) < 1e-10:
            continue
        execution_price = raw_price * (1.0 + slip if delta_notional > 0 else 1.0 - slip)
        quantity_delta = delta_notional / execution_price
        executed_notional = abs(quantity_delta * execution_price)
        trades.append(
            Trade(
                timestamp=timestamp.to_pydatetime(),
                symbol=symbol,
                quantity=quantity_delta,
                execution_price=execution_price,
                fee=executed_notional * fee_rate,
                slippage=abs(quantity_delta) * abs(execution_price - raw_price),
            )
        )
        quantities[symbol] += quantity_delta
    return quantities, trades


def funding_cashflow(weights: pd.Series, equity: float, rates: pd.Series) -> float:
    aligned = rates.reindex(weights.index).fillna(0.0)
    return float(-(weights * aligned).sum() * equity)
```

- [ ] **Step 4: 实现无未来函数事件循环**

`run_backtest` 的循环顺序固定为：

1. 在时间 `t` 开盘执行 `t-1` 收盘后产生的目标权重。
2. 按不利成交价更新现金并扣除手续费；滑点已经包含在成交价中，只在账本单列，不能再次扣减。
3. 使用 `t` 的开盘到收盘价格变化更新持仓市值。
4. 如果 `t` 是资金费率时间戳，按当时持仓计入资金费率。
5. 只用截至 `t` 收盘的数据更新币池、z-score、趋势、事件动作和目标权重。
6. 将目标权重排队到 `t+1` 开盘，不允许同一根 K 线成交。

每周一 00:00 UTC 用截至上一小时的数据重建币池；其他小时复用上一个 `UniverseSnapshot` 并检查数据健康。被移出交易池的已有仓位在下一根开盘目标归零。`update_position_intents` 维护退出阈值和最长 48 小时持仓。

- [ ] **Step 5: 运行回测测试**

Run: `python -m pytest tests/test_backtest.py -v`

Expected: `3 passed`.

- [ ] **Step 6: 提交**

```bash
git add src/crypto_mr/backtest.py tests/conftest.py tests/test_backtest.py
git commit -m "feat: add cost aware hourly backtest"
```

### Task 8: 绩效指标、基准与滚动样本外验证

**Files:**
- Create: `src/crypto_mr/metrics.py`
- Create: `src/crypto_mr/walk_forward.py`
- Create: `tests/test_metrics.py`
- Create: `tests/test_walk_forward.py`

**Interfaces:**
- Consumes: `BacktestResult`
- Produces: `compute_metrics(result) -> dict[str, float]`
- Produces: `parameter_grid() -> tuple[dict[str, float | int], ...]`
- Produces: `make_walk_forward_splits(index) -> tuple[WalkForwardSplit, ...]`
- Produces: `run_baselines(...) -> dict[str, BacktestResult]`

- [ ] **Step 1: 写指标和时间切分测试**

```python
# tests/test_metrics.py
import pandas as pd
import pytest

from crypto_mr.metrics import max_drawdown, sharpe_ratio


def test_max_drawdown_uses_running_peak() -> None:
    equity = pd.Series([100.0, 120.0, 90.0, 108.0])
    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_hourly_sharpe_annualizes_with_8760() -> None:
    returns = pd.Series([0.001, 0.002, -0.001, 0.003])
    expected = returns.mean() / returns.std(ddof=1) * (8760 ** 0.5)
    assert sharpe_ratio(returns) == pytest.approx(expected)
```

```python
# tests/test_walk_forward.py
import pandas as pd

from crypto_mr.walk_forward import make_walk_forward_splits, parameter_grid


def test_parameter_grid_is_pre_registered_27_combinations() -> None:
    grid = parameter_grid()
    assert len(grid) == 27
    assert {item["residual_hours"] for item in grid} == {12, 24, 36}
    assert {item["scale_hours"] for item in grid} == {48, 72, 96}
    assert {item["entry_z"] for item in grid} == {1.25, 1.5, 1.75}


def test_walk_forward_uses_ordered_non_overlapping_periods() -> None:
    index = pd.date_range("2023-01-01", "2026-07-01", freq="h", tz="UTC")
    splits = make_walk_forward_splits(index)
    assert splits
    for split in splits:
        assert split.train_end < split.validation_start
        assert split.validation_end < split.test_start
        assert split.test_end <= index[-1]
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_metrics.py tests/test_walk_forward.py -v`

Expected: fails because `metrics.py` and `walk_forward.py` do not exist.

- [ ] **Step 3: 实现指标与成本拆分**

`compute_metrics` 至少输出以下固定键：

```python
METRIC_KEYS = (
    "annual_return",
    "annual_volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "turnover",
    "average_holding_hours",
    "win_rate",
    "net_profit_per_trade",
    "long_pnl",
    "short_pnl",
    "fees",
    "slippage",
    "funding",
)


def sharpe_ratio(returns: pd.Series) -> float:
    clean = returns.dropna()
    std = clean.std(ddof=1)
    return 0.0 if clean.empty or std == 0 else float(clean.mean() / std * np.sqrt(8760))


def max_drawdown(equity: pd.Series) -> float:
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())
```

报告同时输出分标的 PnL 贡献和 BTC/ETH beta。若单一标的贡献超过总正利润 35%，在 JSON 中写入 `concentration_warning=true`。

- [ ] **Step 4: 实现预登记网格、基准和 walk-forward**

`parameter_grid` 只返回规格中的 27 种组合。`make_walk_forward_splits` 生成 12 个月研究、3 个月验证、3 个月测试的时间顺序切分，并按 3 个月向前滚动。最近一段最终测试集不参与参数排序。

`run_baselines` 必须运行五个独立基准：

```python
BASELINES = (
    "equal_weight_buy_hold",
    "btc_eth_buy_hold",
    "random_long_short_same_turnover",
    "mean_reversion_without_trend_filter",
    "trend_filter_without_mean_reversion",
)
```

随机多空基准使用配置中的固定种子 `20260717`，并在结果元数据中记录种子。参数选择以验证集扣成本 Sharpe 为主，但要求相邻网格稳定；测试集只报告一次，不回填参数。

- [ ] **Step 5: 运行测试**

Run: `python -m pytest tests/test_metrics.py tests/test_walk_forward.py -v`

Expected: `4 passed`.

- [ ] **Step 6: 提交**

```bash
git add src/crypto_mr/metrics.py src/crypto_mr/walk_forward.py tests/test_metrics.py tests/test_walk_forward.py
git commit -m "feat: add walk forward strategy evaluation"
```

### Task 9: CLI、端到端夹具和使用文档

**Files:**
- Create: `src/crypto_mr/cli.py`
- Create: `tests/test_cli.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: Tasks 1-8 的公开接口
- Produces: `crypto-mr download`
- Produces: `crypto-mr backtest`
- Produces: `crypto-mr walk-forward`

- [ ] **Step 1: 写离线端到端 CLI 测试**

```python
# tests/test_cli.py
import json
from pathlib import Path

import pandas as pd

from crypto_mr.cli import main


def test_backtest_command_writes_auditable_outputs(
    tmp_path: Path,
    small_market_directory: Path,
    monkeypatch,
) -> None:
    output = tmp_path / "run"
    monkeypatch.setattr(
        "sys.argv",
        [
            "crypto-mr",
            "backtest",
            "--config", "configs/research.yaml",
            "--data", str(small_market_directory),
            "--output", str(output),
            "--model-mode", "off",
        ],
    )
    assert main() == 0
    assert (output / "equity.csv").exists()
    assert (output / "weights.csv").exists()
    assert (output / "trades.csv").exists()
    assert (output / "funding.csv").exists()
    assert (output / "universe.csv").exists()
    assert (output / "metrics.json").exists()
    assert (output / "resolved_config.yaml").exists()
    json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    universe = pd.read_csv(output / "universe.csv")
    assert universe.groupby("timestamp")["symbol"].nunique().max() <= 7
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `python -m pytest tests/test_cli.py -v`

Expected: fails with `ModuleNotFoundError: No module named 'crypto_mr.cli'`.

- [ ] **Step 3: 实现薄 CLI**

使用标准库 `argparse`，不增加 CLI 框架。命令行为：

```text
crypto-mr download --config configs/research.yaml --start 2024-01-01 --end 2026-07-01 --output data/raw
crypto-mr backtest --config configs/research.yaml --data data/raw --output runs/baseline --model-mode off
crypto-mr backtest --config configs/research.yaml --data data/raw --events data/events.jsonl --output runs/model --model-mode cloud
crypto-mr walk-forward --config configs/research.yaml --data data/raw --output runs/walk-forward --model-mode off
```

`backtest` 每次创建新输出目录，写入 `equity.csv, weights.csv, trades.csv, funding.csv, universe.csv, metrics.json, resolved_config.yaml`。输出目录已存在且非空时直接报错，避免覆盖历史结果。`download` 只调用公开 API，不读取 Binance API key。

- [ ] **Step 4: 更新 README**

README 必须包含：

- Python 3.12 安装和 `python -m pip install -e ".[dev]"`。
- 上述四条可直接运行的命令。
- 核心候选、条件候选、实验候选和动态准入说明。
- `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY`、`OPENAI_API_KEY` 只作为可选环境变量列出。
- 本地模式要求用户自行启动 OpenAI-compatible MLX 服务，默认地址从配置读取。
- 结果文件字段说明、无未来函数说明和风险声明。
- 明确写出“样本外目标夏普接近 1.4，不构成收益保证”。
- 明确写出第一版没有实盘下单入口。

- [ ] **Step 5: 运行完整验证**

Run: `python -m pytest -q`

Expected: all tests pass.

Run: `python -m ruff check src tests`

Expected: `All checks passed!`

Run: `python -m pytest tests/test_cli.py::test_backtest_command_writes_auditable_outputs -v`

Expected: `1 passed`；测试内部确认七个审计文件存在。再读取 `universe.csv` 断言任一时点的活跃标的不超过 7，并读取 `metrics.json` 确认 JSON 可解析。

Run: `crypto-mr --help`

Expected: exit code `0`，并显示 `download`、`backtest`、`walk-forward` 三个子命令。

- [ ] **Step 6: 检查范围和密钥**

Run: `rg -n "api[_-]?key|secret|private[_-]?key" . -g '!sources/**' -g '!*.md'`

Expected: 只允许出现环境变量名称，不允许出现任何密钥值。

Run: `rg -n "place_order|new_order|fapi/v1/order" src tests`

Expected: no matches，证明第一版没有实盘下单路径。

- [ ] **Step 7: 提交**

```bash
git add src/crypto_mr/cli.py tests/test_cli.py README.md
git commit -m "feat: add reproducible research CLI"
```

## Final Review Gate

执行者在准备合并前必须使用 `superpowers:verification-before-completion`，重新运行 Task 9 的完整验证，并逐项对照设计文档的“第一版交付物与验收”。随后使用 `superpowers:requesting-code-review` 做规格符合性和代码质量两轮检查。只有实际命令输出证明测试与检查通过时，才能声称实现完成。
