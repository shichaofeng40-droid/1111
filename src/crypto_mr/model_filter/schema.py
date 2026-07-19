import hashlib
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


PROVIDER_REASON_PREFIX = "provider_reason_sha256:"
RISK_ACTION_SCHEMA_VERSION = "risk-action-v2"
EventType = Literal[
    "exchange",
    "regulatory",
    "security",
    "unlock",
    "project",
    "market",
    "other",
]


class RiskAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(pattern=r"^[A-Z0-9]+USDT$")
    action: Literal["neutral", "reduce_long", "reduce_short", "block_new"]
    event_type: EventType
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(strict=True, ge=0.0, le=1.0)
    valid_until: AwareDatetime
    reason: str = Field(min_length=1, max_length=240)

    @field_validator("reason")
    @classmethod
    def redact_provider_reason(cls, value: str) -> str:
        if _is_reason_fingerprint(value):
            return value
        fingerprint = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return f"{PROVIDER_REASON_PREFIX}{fingerprint}"


def _is_reason_fingerprint(value: str) -> bool:
    fingerprint = value.removeprefix(PROVIDER_REASON_PREFIX)
    return (
        value.startswith(PROVIDER_REASON_PREFIX)
        and len(fingerprint) == 64
        and all(character in "0123456789abcdef" for character in fingerprint)
    )
