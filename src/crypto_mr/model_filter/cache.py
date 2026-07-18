import json
from datetime import datetime
from pathlib import Path

from crypto_mr.model_filter.evaluation import CachedEvaluation, ModelProvenance
from crypto_mr.model_filter.schema import RiskAction


_LEGACY_FIELDS = {"input_hash", "expires_at", "actions"}
_CURRENT_FIELDS = {*_LEGACY_FIELDS, "provenance"}
_PROVENANCE_FIELDS = {"provider", "model", "prompt_version"}


def read_cached_evaluation(
    path: Path,
    input_hash: str,
    as_of: datetime,
) -> CachedEvaluation | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError, UnicodeError):
        return None

    for line in reversed(lines):
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("input_hash") != input_hash:
                continue
            parsed = _parse_record(record)
            if parsed.expires_at <= as_of:
                return None
            return parsed
        except (KeyError, TypeError, ValueError):
            return None
    return None


def append_cached_evaluation(
    path: Path,
    input_hash: str,
    evaluation: CachedEvaluation,
) -> None:
    record = {
        "input_hash": input_hash,
        "expires_at": evaluation.expires_at.isoformat(),
        "actions": [action.model_dump(mode="json") for action in evaluation.actions],
        "provenance": evaluation.provenance.as_json(),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as cache_file:
            cache_file.write(
                json.dumps(
                    record,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            cache_file.write("\n")
    except OSError:
        return


def _parse_record(record: dict[str, object]) -> CachedEvaluation:
    fields = set(record)
    if fields == _LEGACY_FIELDS:
        provenance = ModelProvenance.unknown()
    elif fields == _CURRENT_FIELDS:
        provenance = _parse_provenance(record["provenance"])
    else:
        raise ValueError("unexpected cache fields")

    raw_actions = record["actions"]
    if not isinstance(raw_actions, list):
        raise TypeError("cache actions must be a list")
    actions = tuple(RiskAction.model_validate(item) for item in raw_actions)
    if not actions:
        raise ValueError("cache actions must not be empty")
    expires_at = datetime.fromisoformat(str(record["expires_at"]).replace("Z", "+00:00"))
    if expires_at != max(action.valid_until for action in actions):
        raise ValueError("cache expiry does not match actions")
    return CachedEvaluation(
        actions=actions,
        expires_at=expires_at,
        provenance=provenance,
    )


def _parse_provenance(value: object) -> ModelProvenance:
    if not isinstance(value, dict) or set(value) != _PROVENANCE_FIELDS:
        raise ValueError("invalid cache provenance")
    provider = _required_string(value["provider"])
    model = _required_string(value["model"])
    prompt_version = _required_string(value["prompt_version"])
    return ModelProvenance(provider, model, prompt_version)


def _required_string(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 240:
        raise ValueError("invalid provenance metadata")
    return value
