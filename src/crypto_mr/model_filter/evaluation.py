from dataclasses import dataclass
from datetime import datetime

from crypto_mr.model_filter.schema import RiskAction


ActionKey = tuple[str, str, str]
UNKNOWN_PROVIDER = "unknown-provider"
UNKNOWN_MODEL = "unknown-model"
UNKNOWN_PROMPT_VERSION = "unknown-prompt-version"


@dataclass(frozen=True)
class ModelProvenance:
    provider: str
    model: str
    prompt_version: str

    @classmethod
    def unknown(cls) -> "ModelProvenance":
        return cls(
            provider=UNKNOWN_PROVIDER,
            model=UNKNOWN_MODEL,
            prompt_version=UNKNOWN_PROMPT_VERSION,
        )

    def as_json(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
        }


@dataclass(frozen=True)
class CachedEvaluation:
    actions: tuple[RiskAction, ...]
    expires_at: datetime
    provenance: ModelProvenance


@dataclass(frozen=True)
class ActiveRiskAction:
    action: RiskAction
    provenance: ModelProvenance


def action_key(action: RiskAction) -> ActionKey:
    return (action.symbol, action.action, action.valid_until.isoformat())
