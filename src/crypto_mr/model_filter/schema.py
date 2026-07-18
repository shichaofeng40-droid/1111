from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class RiskAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(pattern=r"^[A-Z0-9]+USDT$")
    action: Literal["neutral", "reduce_long", "reduce_short", "block_new"]
    event_type: str
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(strict=True, ge=0.0, le=1.0)
    valid_until: AwareDatetime
    reason: str = Field(min_length=1, max_length=240)
