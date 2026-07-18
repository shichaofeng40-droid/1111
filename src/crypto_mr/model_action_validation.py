import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from crypto_mr.model_filter.schema import RiskAction


@dataclass(frozen=True)
class ActionValidation:
    action: RiskAction | None
    parsed_action: RiskAction | None
    raw_action: str
    reason: str
    error: str


def validate_model_action(
    item: object,
    candidates: Mapping[str, str],
    as_of: pd.Timestamp,
) -> ActionValidation:
    raw_action = safe_raw_action(item)
    try:
        action = item if isinstance(item, RiskAction) else RiskAction.model_validate(item)
    except Exception as exc:
        return ActionValidation(
            action=None,
            parsed_action=None,
            raw_action=raw_action,
            reason="schema_validation_failed",
            error=type(exc).__name__,
        )

    reason = _rejection_reason(action, candidates, as_of)
    return ActionValidation(
        action=None if reason is not None else action,
        parsed_action=action,
        raw_action=raw_action,
        reason=reason or "",
        error="",
    )


def safe_raw_action(item: object) -> str:
    payload = {
        "item_type": type(item).__name__,
        "symbol": _field_fingerprint(item, "symbol"),
        "action": _field_fingerprint(item, "action"),
    }
    return json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def _field_fingerprint(item: object, field: str) -> dict[str, object]:
    present = field in item if isinstance(item, Mapping) else hasattr(item, field)
    if not present:
        return {
            "present": False,
            "type": "missing",
            "length": 0,
            "sha256": "",
        }
    value = item.get(field) if isinstance(item, Mapping) else getattr(item, field)
    value_type = type(value).__name__
    if isinstance(value, str):
        encoded = value.encode("utf-8", errors="replace")
        length = len(value)
    else:
        encoded = value_type.encode("utf-8")
        length = 0
    return {
        "present": True,
        "type": value_type,
        "length": length,
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _rejection_reason(
    action: RiskAction,
    candidates: Mapping[str, str],
    as_of: pd.Timestamp,
) -> str | None:
    if pd.Timestamp(action.valid_until) <= as_of:
        return "action_expired"
    side = candidates.get(action.symbol)
    if side not in {"long", "short"}:
        return "symbol_not_candidate"
    if action.action == "reduce_long" and side != "long":
        return "candidate_direction_mismatch"
    if action.action == "reduce_short" and side != "short":
        return "candidate_direction_mismatch"
    return None
