import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol

import pandas as pd

from crypto_mr.model_action_validation import safe_raw_action, validate_model_action
from crypto_mr.model_filter.audit import (
    normalized_action_provenance,
    normalized_action_provenance_sequence,
    normalized_attempt_trace,
)
from crypto_mr.model_filter.evaluation import (
    ActionKey,
    ModelProvenance,
    action_key,
)
from crypto_mr.model_filter.schema import RiskAction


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
    if model_service is None:
        return {}, [], []
    audit_evaluator = getattr(model_service, "evaluate_for_audit", None)
    uses_audit_evaluator = callable(audit_evaluator)
    if not events and not uses_audit_evaluator:
        return {}, [], []
    candidates = {symbol: side for symbol, side in intents.items() if side != "flat"}
    metadata = _model_metadata(model_service)
    input_hash = model_input_hash(events, candidates, timestamp)
    started_at = time.monotonic()
    try:
        evaluator = audit_evaluator if uses_audit_evaluator else model_service.evaluate
        evaluated = evaluator(events, candidates, timestamp.to_pydatetime())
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
    action_provenance = normalized_action_provenance(model_service)
    occurrence_provenance = normalized_action_provenance_sequence(model_service)
    trace_rows = _attempt_audit_rows(
        model_service,
        timestamp=timestamp,
        metadata=metadata,
        input_hash=input_hash,
        latency_ms=latency_ms,
    )
    result_metadata = _result_metadata(metadata, trace_rows)
    if not isinstance(evaluated, Sequence) or isinstance(
        evaluated,
        (str, bytes, bytearray),
    ):
        return (
            {},
            [],
            [
                *trace_rows,
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=result_metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action=safe_raw_action(evaluated),
                    validated_action="",
                    status="invalid",
                    reason="invalid_model_response",
                    error="",
                ),
            ],
        )
    if not evaluated:
        if trace_rows:
            return {}, [], trace_rows
        if not events and uses_audit_evaluator:
            return {}, [], []
        return (
            {},
            [],
            [
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=result_metadata,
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
    audit_rows: list[dict[str, object]] = list(trace_rows)
    row_actions: set[tuple[str, str]] = set()
    for index, item in enumerate(evaluated):
        validation = validate_model_action(item, candidates, timestamp)
        action_metadata = _action_metadata(
            validation.parsed_action,
            action_provenance,
            result_metadata,
            occurrence=(
                occurrence_provenance[index] if index < len(occurrence_provenance) else None
            ),
        )
        if validation.action is None:
            audit_rows.append(
                _model_audit_row(
                    timestamp=timestamp,
                    metadata=action_metadata,
                    input_hash=input_hash,
                    latency_ms=latency_ms,
                    raw_action=validation.raw_action,
                    validated_action="",
                    status="invalid",
                    reason=validation.reason,
                    error=validation.error,
                )
            )
            continue
        validated = validation.action
        current = actions.get(validated.symbol)
        if current is None or _action_priority(validated.action) > _action_priority(current):
            actions[validated.symbol] = validated.action
        row_key = (validated.symbol, validated.action)
        if row_key not in row_actions:
            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": validated.symbol,
                    "action": validated.action,
                    "event_type": validated.event_type,
                    "severity": validated.severity,
                    "confidence": validated.confidence,
                    "valid_until": validated.valid_until,
                    "reason": validated.reason,
                }
            )
            row_actions.add(row_key)
        audit_rows.append(
            _model_audit_row(
                timestamp=timestamp,
                metadata=action_metadata,
                input_hash=input_hash,
                latency_ms=latency_ms,
                raw_action=validation.raw_action,
                validated_action=validated.action,
                status="validated",
                reason="",
                error="",
            )
        )
    return actions, rows, audit_rows


def _action_priority(action: str) -> int:
    if action == "block_new":
        return 3
    if action in {"reduce_long", "reduce_short"}:
        return 2
    return 1


def _action_metadata(
    action: RiskAction | None,
    provenance: Mapping[ActionKey, ModelProvenance],
    fallback: Mapping[str, str],
    *,
    occurrence: ModelProvenance | None,
) -> dict[str, str]:
    if occurrence is not None:
        return {
            "provider": occurrence.provider,
            "model": occurrence.model,
            "prompt_version": occurrence.prompt_version,
        }
    if action is None:
        return dict(fallback)
    supplied = provenance.get(action_key(action))
    if supplied is None:
        return dict(fallback)
    return {
        "provider": supplied.provider,
        "model": supplied.model,
        "prompt_version": supplied.prompt_version,
    }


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


def _attempt_audit_rows(
    model_service: ModelService,
    *,
    timestamp: pd.Timestamp,
    metadata: Mapping[str, str],
    input_hash: str,
    latency_ms: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for attempt in normalized_attempt_trace(model_service):
        attempt_metadata = {
            "provider": attempt.provider,
            "model": attempt.model,
            "prompt_version": attempt.prompt_version,
        }
        rows.append(
            _model_audit_row(
                timestamp=timestamp,
                metadata=attempt_metadata,
                input_hash=input_hash,
                latency_ms=latency_ms,
                raw_action="",
                validated_action="",
                status=attempt.status,
                reason=attempt.reason,
                error=attempt.error,
            )
        )
    return rows


def _result_metadata(
    fallback: Mapping[str, str],
    trace_rows: Sequence[Mapping[str, object]],
) -> dict[str, str]:
    for row in reversed(trace_rows):
        if row.get("status") not in {"success", "cache", "active"}:
            continue
        return {
            "provider": _safe_metadata(row.get("provider"), fallback["provider"]),
            "model": _safe_metadata(row.get("model"), fallback["model"]),
            "prompt_version": _safe_metadata(
                row.get("prompt_version"),
                fallback["prompt_version"],
            ),
        }
    return dict(fallback)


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
