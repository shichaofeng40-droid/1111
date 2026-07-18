import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol

import pandas as pd


MODEL_ACTION_COLUMNS = (
    "timestamp",
    "symbol",
    "action",
    "event_type",
    "severity",
    "confidence",
    "valid_until",
    "reason",
)
MODEL_AUDIT_COLUMNS = (
    "timestamp",
    "provider",
    "model",
    "input_hash",
    "prompt_version",
    "latency_ms",
    "raw_action",
    "validated_action",
    "status",
    "reason",
    "error",
)
HASH_EVENT_FIELDS = (
    "headline",
    "summary",
    "source",
    "published_at",
    "symbols",
    "url",
)


class ModelService(Protocol):
    def evaluate(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> Sequence[Any]: ...


def model_actions(
    events: list[dict[str, object]],
    intents: Mapping[str, str],
    timestamp: pd.Timestamp,
    model_service: ModelService | None,
) -> tuple[
    dict[str, str],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    if not events or model_service is None:
        return {}, [], []
    candidates = {symbol: side for symbol, side in intents.items() if side != "flat"}
    metadata = _model_metadata(model_service)
    input_hash = model_input_hash(events, candidates, timestamp)
    started_at = time.monotonic()
    try:
        evaluated = model_service.evaluate(events, candidates, timestamp.to_pydatetime())
    except Exception as exc:
        latency_ms = max(0.0, (time.monotonic() - started_at) * 1_000.0)
        return (
            {},
            [],
            [
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action="",
                    validated_action="",
                    status="error",
                    reason="model_call_error",
                    error=type(exc).__name__,
                )
            ],
        )

    latency_ms = max(0.0, (time.monotonic() - started_at) * 1_000.0)
    if not isinstance(evaluated, Sequence) or isinstance(
        evaluated,
        (str, bytes, bytearray),
    ):
        return (
            {},
            [],
            [
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action=_safe_raw_action(evaluated),
                    validated_action="",
                    status="invalid",
                    reason="invalid_model_response",
                    error="",
                )
            ],
        )
    if not evaluated:
        return (
            {},
            [],
            [
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action="[]",
                    validated_action="",
                    status="validated_empty",
                    reason="no_actions",
                    error="",
                )
            ],
        )

    actions: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    valid_actions = {"neutral", "reduce_long", "reduce_short", "block_new"}
    for item in evaluated:
        symbol = _action_field(item, "symbol")
        action = _action_field(item, "action")
        raw_action = _safe_raw_action(item)
        if not isinstance(symbol, str) or not symbol:
            audit_rows.append(
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action=raw_action,
                    validated_action="",
                    status="invalid",
                    reason="invalid_symbol",
                    error="",
                )
            )
            continue
        if action not in valid_actions:
            audit_rows.append(
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action=raw_action,
                    validated_action="",
                    status="invalid",
                    reason="invalid_action",
                    error="",
                )
            )
            continue
        actions[symbol] = str(action)
        rows.append(
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "action": str(action),
                "event_type": _action_field(item, "event_type"),
                "severity": _action_field(item, "severity"),
                "confidence": _action_field(item, "confidence"),
                "valid_until": _action_field(item, "valid_until"),
                "reason": _action_field(item, "reason"),
            }
        )
        audit_rows.append(
            _model_audit_row(
                timestamp=timestamp,
                metadata=metadata,
                input_hash=input_hash,
                latency_ms=latency_ms,
                raw_action=raw_action,
                validated_action=str(action),
                status="validated",
                reason="",
                error="",
            )
        )
    return actions, rows, audit_rows


def model_input_hash(
    events: list[dict[str, object]],
    candidates: Mapping[str, str],
    as_of: object,
) -> str:
    timestamp = pd.Timestamp(as_of)
    if timestamp.tzinfo is None:
        raise ValueError("model audit as_of must be timezone-aware")
    normalized_events = [_normalized_hash_event(event) for event in events]
    normalized_events.sort(
        key=lambda event: json.dumps(
            event,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    payload = {
        "events": normalized_events,
        "candidates": sorted((str(symbol), str(side)) for symbol, side in candidates.items()),
        "as_of": timestamp.tz_convert("UTC").isoformat(),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _model_metadata(model_service: ModelService) -> dict[str, str]:
    supplied: Mapping[str, object] = {}
    metadata_method = getattr(model_service, "audit_metadata", None)
    if callable(metadata_method):
        try:
            candidate = metadata_method()
        except Exception:
            candidate = {}
        if isinstance(candidate, Mapping):
            supplied = candidate
    return {
        "provider": _safe_metadata(
            supplied.get(
                "provider",
                getattr(
                    model_service,
                    "provider",
                    getattr(model_service, "provider_name", None),
                ),
            ),
            "unknown-provider",
        ),
        "model": _safe_metadata(
            supplied.get(
                "model",
                getattr(
                    model_service,
                    "model",
                    getattr(model_service, "model_name", None),
                ),
            ),
            "unknown-model",
        ),
        "prompt_version": _safe_metadata(
            supplied.get(
                "prompt_version",
                getattr(model_service, "prompt_version", None),
            ),
            "unknown-prompt-version",
        ),
    }


def _safe_metadata(value: object, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    normalized = value.strip()
    return normalized[:240] if normalized else fallback


def _action_field(item: object, field: str) -> object:
    if isinstance(item, Mapping):
        return item.get(field)
    return getattr(item, field, None)


def _safe_raw_action(item: object) -> str:
    payload = {
        "item_type": type(item).__name__,
        "symbol": _safe_action_text(_action_field(item, "symbol")),
        "action": _safe_action_text(_action_field(item, "action")),
    }
    return json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def _safe_action_text(value: object) -> str:
    return value[:80] if isinstance(value, str) else ""


def _normalized_hash_event(event: object) -> dict[str, object]:
    if not isinstance(event, Mapping):
        return {"event_type": type(event).__name__}
    normalized: dict[str, object] = {}
    for field in HASH_EVENT_FIELDS:
        if field not in event:
            continue
        normalized[field] = _normalized_hash_value(event[field])
    return normalized


def _normalized_hash_value(value: object) -> object:
    if isinstance(value, (datetime, pd.Timestamp)):
        timestamp = pd.Timestamp(value)
        return (
            timestamp.tz_convert("UTC").isoformat()
            if timestamp.tzinfo is not None
            else "naive-timestamp"
        )
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_normalized_hash_value(item) for item in value]
    return f"<{type(value).__name__}>"


def _model_audit_row(
    *,
    timestamp: pd.Timestamp,
    metadata: Mapping[str, str],
    input_hash: str,
    latency_ms: float,
    raw_action: str,
    validated_action: str,
    status: str,
    reason: str,
    error: str,
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "provider": metadata["provider"],
        "model": metadata["model"],
        "input_hash": input_hash,
        "prompt_version": metadata["prompt_version"],
        "latency_ms": latency_ms,
        "raw_action": raw_action,
        "validated_action": validated_action,
        "status": status,
        "reason": reason,
        "error": error,
    }
