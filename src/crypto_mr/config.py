import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator


FIXED_CORE = (
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "SUIUSDT",
    "LTCUSDT",
)
FIXED_CONDITIONAL = ("SOLUSDT", "BNBUSDT")
FIXED_EXPERIMENTAL = ("1000PEPEUSDT",)
DEFAULT_REFERENCE_CANDIDATES = (
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "TRXUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "BCHUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "ETCUSDT",
    "NEARUSDT",
    "SUIUSDT",
)
REFERENCE_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]+USDT$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class UniverseConfig(StrictModel):
    core: tuple[str, ...]
    conditional: tuple[str, ...]
    experimental: tuple[str, ...]
    reference_candidates: tuple[str, ...] = DEFAULT_REFERENCE_CANDIDATES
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

    @model_validator(mode="after")
    def validate_confirmed_boundaries(self) -> "UniverseConfig":
        if self.core != FIXED_CORE:
            raise ValueError("core universe is fixed")
        if self.conditional != FIXED_CONDITIONAL:
            raise ValueError("conditional universe is fixed")
        if self.experimental != FIXED_EXPERIMENTAL:
            raise ValueError("experimental universe is fixed")
        if any(
            REFERENCE_SYMBOL_PATTERN.fullmatch(symbol) is None
            for symbol in self.reference_candidates
        ):
            raise ValueError("reference_candidates must contain uppercase USDT perpetual symbols")
        if len(set(self.reference_candidates)) != len(self.reference_candidates):
            raise ValueError("reference_candidates must be unique")
        if len(self.reference_candidates) < self.reference_minimum:
            raise ValueError("reference_candidates must contain at least reference_minimum symbols")
        trading_candidates = set(self.core).union(self.conditional)
        if not trading_candidates.issubset(self.reference_candidates):
            raise ValueError(
                "reference_candidates must include all core and conditional candidates"
            )
        if self.max_active != 7:
            raise ValueError("max_active is fixed at 7")
        if self.min_active != 6:
            raise ValueError("min_active is fixed at 6")
        return self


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
