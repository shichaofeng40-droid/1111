import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from crypto_mr.model_filter.evaluation import CachedEvaluation, ModelProvenance
from crypto_mr.model_filter.schema import (
    RISK_ACTION_SCHEMA_VERSION,
    RiskAction,
)


MODEL_CACHE_VERSION = "model-risk-cache-v2"
_CURRENT_FIELDS = {
    "cache_version",
    "schema_version",
    "namespace",
    "input_hash",
    "expires_at",
    "actions",
    "provenance",
}
_PROVENANCE_FIELDS = {"provider", "model", "prompt_version"}


@dataclass(frozen=True)
class CacheRecord:
    namespace: str
    input_hash: str
    evaluation: CachedEvaluation


class CacheSafetyError(Exception):
    """The cache path could not be proven safe for reuse or append."""


def read_cached_evaluation(
    path: Path,
    namespace: str,
    input_hash: str,
    as_of: datetime,
) -> CachedEvaluation | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    except UnicodeError:
        _sanitize_or_fail_closed(path, [])
        return None
    except OSError as error:
        raise CacheSafetyError("cache path could not be read safely") from error

    safe_records: list[dict[str, object]] = []
    latest_match: CachedEvaluation | None = None
    requires_rewrite = False
    for line in lines:
        try:
            raw_record = json.loads(
                line,
                parse_constant=lambda value: _reject_json_constant(value),
            )
            if not isinstance(raw_record, dict):
                raise TypeError("cache record must be an object")
            parsed = _parse_record(raw_record)
            safe_record = _record_dict(
                parsed.namespace,
                parsed.input_hash,
                parsed.evaluation,
            )
        except (KeyError, TypeError, ValueError):
            requires_rewrite = True
            continue
        safe_records.append(safe_record)
        requires_rewrite = requires_rewrite or safe_record != raw_record
        if parsed.namespace == namespace and parsed.input_hash == input_hash:
            latest_match = parsed.evaluation

    if requires_rewrite:
        _sanitize_or_fail_closed(path, safe_records)
    if latest_match is None or latest_match.expires_at <= as_of:
        return None
    return latest_match


def append_cached_evaluation(
    path: Path,
    namespace: str,
    input_hash: str,
    evaluation: CachedEvaluation,
) -> None:
    record = _record_dict(namespace, input_hash, evaluation)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as cache_file:
            cache_file.write(
                json.dumps(
                    record,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
            cache_file.write("\n")
    except OSError:
        return


def _parse_record(record: dict[str, object]) -> CacheRecord:
    if set(record) != _CURRENT_FIELDS:
        raise ValueError("unexpected cache fields")
    if record["cache_version"] != MODEL_CACHE_VERSION:
        raise ValueError("unsupported cache version")
    if record["schema_version"] != RISK_ACTION_SCHEMA_VERSION:
        raise ValueError("unsupported risk action schema version")
    namespace = _required_hash(record["namespace"])
    input_hash = _required_hash(record["input_hash"])
    provenance = _parse_provenance(record["provenance"])

    raw_actions = record["actions"]
    if not isinstance(raw_actions, list):
        raise TypeError("cache actions must be a list")
    actions = tuple(RiskAction.model_validate(item) for item in raw_actions)
    if not actions:
        raise ValueError("cache actions must not be empty")
    expires_at = datetime.fromisoformat(str(record["expires_at"]).replace("Z", "+00:00"))
    if expires_at != max(action.valid_until for action in actions):
        raise ValueError("cache expiry does not match actions")
    return CacheRecord(
        namespace=namespace,
        input_hash=input_hash,
        evaluation=CachedEvaluation(
            actions=actions,
            expires_at=expires_at,
            provenance=provenance,
        ),
    )


def _record_dict(
    namespace: str,
    input_hash: str,
    evaluation: CachedEvaluation,
) -> dict[str, object]:
    return {
        "cache_version": MODEL_CACHE_VERSION,
        "schema_version": RISK_ACTION_SCHEMA_VERSION,
        "namespace": namespace,
        "input_hash": input_hash,
        "expires_at": evaluation.expires_at.isoformat(),
        "actions": [action.model_dump(mode="json") for action in evaluation.actions],
        "provenance": evaluation.provenance.as_json(),
    }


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


def _required_hash(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("invalid cache hash")
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid cache JSON constant: {value}")


def _atomic_rewrite(path: Path, records: list[dict[str, object]]) -> bool:
    temporary_path: Path | None = None
    descriptor: int | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        cache_file = os.fdopen(descriptor, "w", encoding="utf-8")
        descriptor = None
        with cache_file:
            for record in records:
                cache_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=True,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                )
                cache_file.write("\n")
            cache_file.flush()
            os.fsync(cache_file.fileno())
        os.replace(temporary_path, path)
        return True
    except OSError:
        return False
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if temporary_path is not None:
            _best_effort_unlink(temporary_path)


def _sanitize_or_fail_closed(
    path: Path,
    safe_records: list[dict[str, object]],
) -> None:
    if _atomic_rewrite(path, safe_records):
        return
    if _best_effort_unlink(path):
        return
    raise CacheSafetyError("unsafe cache path could not be sanitized")


def _best_effort_unlink(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False
