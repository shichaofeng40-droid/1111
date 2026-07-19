from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from crypto_mr.model_filter.evaluation import ActionKey, ModelProvenance


AttemptStatus = Literal["success", "error", "invalid", "cache", "active", "skipped"]


@dataclass(frozen=True)
class ProviderAttempt:
    provider: str
    model: str
    status: AttemptStatus
    reason: str
    error: str = ""
    prompt_version: str = "unknown-prompt-version"


def normalized_attempt_trace(service: object) -> tuple[ProviderAttempt, ...]:
    trace_method = getattr(service, "attempt_trace", None)
    if not callable(trace_method):
        return ()
    try:
        trace = trace_method()
    except Exception:
        return ()
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes, bytearray)):
        return ()

    return tuple(
        ProviderAttempt(
            provider=_safe_metadata(_field(attempt, "provider"), "unknown-provider"),
            model=_safe_metadata(_field(attempt, "model"), "unknown-model"),
            status=_safe_status(_field(attempt, "status")),
            reason=_safe_reason(_field(attempt, "reason")),
            error=_safe_error_type(_field(attempt, "error")),
            prompt_version=_safe_metadata(
                _field(attempt, "prompt_version"),
                "unknown-prompt-version",
            ),
        )
        for attempt in trace
    )


def normalized_action_provenance(
    service: object,
) -> dict[ActionKey, ModelProvenance]:
    provenance_method = getattr(service, "action_provenance", None)
    if not callable(provenance_method):
        return {}
    try:
        supplied = provenance_method()
    except Exception:
        return {}
    if not isinstance(supplied, Mapping):
        return {}

    normalized: dict[ActionKey, ModelProvenance] = {}
    for raw_key, raw_provenance in supplied.items():
        key = _safe_action_key(raw_key)
        if key is None:
            continue
        normalized[key] = _safe_provenance(raw_provenance)
    return normalized


def normalized_action_provenance_sequence(
    service: object,
) -> tuple[ModelProvenance, ...]:
    provenance_method = getattr(service, "action_provenance_sequence", None)
    if not callable(provenance_method):
        return ()
    try:
        supplied = provenance_method()
    except Exception:
        return ()
    if not isinstance(supplied, Sequence) or isinstance(
        supplied,
        (str, bytes, bytearray),
    ):
        return ()
    return tuple(_safe_provenance(item) for item in supplied)


def _field(item: object, field: str) -> object:
    if isinstance(item, Mapping):
        return item.get(field)
    return getattr(item, field, None)


def _safe_provenance(value: object) -> ModelProvenance:
    return ModelProvenance(
        provider=_safe_metadata(_field(value, "provider"), "unknown-provider"),
        model=_safe_metadata(_field(value, "model"), "unknown-model"),
        prompt_version=_safe_metadata(
            _field(value, "prompt_version"),
            "unknown-prompt-version",
        ),
    )


def _safe_action_key(value: object) -> ActionKey | None:
    if not isinstance(value, tuple) or len(value) != 3:
        return None
    if not all(isinstance(part, str) and 0 < len(part) <= 240 for part in value):
        return None
    return value


def _safe_metadata(value: object, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    normalized = value.strip()
    return normalized[:240] if normalized else fallback


def _safe_status(value: object) -> AttemptStatus:
    allowed: set[AttemptStatus] = {
        "success",
        "error",
        "invalid",
        "cache",
        "active",
        "skipped",
    }
    return value if isinstance(value, str) and value in allowed else "invalid"


def _safe_reason(value: object) -> str:
    allowed = {
        "provider_error",
        "provider_success",
        "schema_validation_failed",
        "response_not_list",
        "memory_cache_hit",
        "disk_cache_hit",
        "no_provider",
        "model_mode_off",
        "empty_events",
        "active_action_replay",
        "active_action_expired",
    }
    return value if isinstance(value, str) and value in allowed else "invalid_attempt_trace"


def _safe_error_type(value: object) -> str:
    if not isinstance(value, str) or not value:
        return ""
    compact = value.replace("_", "").replace(".", "")
    return value[:120] if compact.isalnum() else "UnknownError"
