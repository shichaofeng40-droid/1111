import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from crypto_mr.config import ModelConfig
from crypto_mr.model_filter.audit import ProviderAttempt
from crypto_mr.model_filter.providers import (
    PROMPT_VERSION,
    ModelProvider,
    public_events,
)
from crypto_mr.model_filter.schema import RiskAction


DEFAULT_CACHE_PATH = Path("data/model_cache.jsonl")


@dataclass(frozen=True)
class _MemoryCacheEntry:
    actions: tuple[RiskAction, ...]
    expires_at: datetime


class ModelRiskService:
    def __init__(
        self,
        config: ModelConfig,
        providers: list[ModelProvider],
        *,
        cache_path: Path = DEFAULT_CACHE_PATH,
    ) -> None:
        self.config = config
        self.providers = providers
        self.cache_path = cache_path
        self._batch_results: dict[str, _MemoryCacheEntry] = {}
        self._attempts: tuple[ProviderAttempt, ...] = ()

    def audit_metadata(self) -> dict[str, str]:
        providers = [
            _safe_metadata(getattr(provider, "provider_name", None), "unknown-provider")
            for provider in self.providers
        ]
        models = [
            _safe_metadata(getattr(provider, "model_name", None), "unknown-model")
            for provider in self.providers
        ]
        return {
            "provider": ">".join(providers) if providers else "unknown-provider",
            "model": ">".join(models) if models else "unknown-model",
            "prompt_version": PROMPT_VERSION,
        }

    def attempt_trace(self) -> tuple[ProviderAttempt, ...]:
        return self._attempts

    def evaluate(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        self._attempts = ()
        if self.config.mode == "off":
            self._attempts = (ProviderAttempt("service", "none", "skipped", "model_mode_off"),)
            return []
        if not events:
            self._attempts = (ProviderAttempt("service", "none", "skipped", "empty_events"),)
            return []
        try:
            input_hash = event_batch_hash(events)
        except (TypeError, UnicodeError, ValueError):
            return self._analyze(events, candidates, as_of, input_hash=None)

        memory_entry = self._batch_results.get(input_hash)
        if memory_entry is not None:
            try:
                if memory_entry.expires_at > as_of:
                    filtered = self._filter_actions(
                        memory_entry.actions,
                        candidates,
                        as_of,
                    )
                    if filtered:
                        self._attempts = (
                            ProviderAttempt(
                                "cache",
                                "memory",
                                "cache",
                                "memory_cache_hit",
                            ),
                        )
                        return filtered
            except TypeError:
                pass
            self._batch_results.pop(input_hash, None)

        cached = self._read_cache(input_hash, as_of)
        if cached is not None:
            filtered = self._filter_actions(cached, candidates, as_of)
            if filtered:
                self._remember(input_hash, cached)
                self._attempts = (
                    ProviderAttempt(
                        "cache",
                        "disk",
                        "cache",
                        "disk_cache_hit",
                    ),
                )
                return filtered

        return self._analyze(events, candidates, as_of, input_hash=input_hash)

    def _analyze(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
        *,
        input_hash: str | None,
    ) -> list[RiskAction]:
        attempts: list[ProviderAttempt] = []
        for provider in self.providers:
            provider_name = _safe_metadata(
                getattr(provider, "provider_name", None),
                "unknown-provider",
            )
            model_name = _safe_metadata(
                getattr(provider, "model_name", None),
                "unknown-model",
            )
            try:
                raw = provider.analyze(events)
            except Exception as exc:
                attempts.append(
                    ProviderAttempt(
                        provider_name,
                        model_name,
                        "error",
                        "provider_error",
                        type(exc).__name__,
                    )
                )
                continue
            if not isinstance(raw, list):
                attempts.append(
                    ProviderAttempt(
                        provider_name,
                        model_name,
                        "invalid",
                        "response_not_list",
                        "TypeError",
                    )
                )
                continue
            try:
                actions = [RiskAction.model_validate(item) for item in raw]
            except Exception as exc:
                attempts.append(
                    ProviderAttempt(
                        provider_name,
                        model_name,
                        "invalid",
                        "schema_validation_failed",
                        type(exc).__name__,
                    )
                )
                continue
            attempts.append(
                ProviderAttempt(
                    provider_name,
                    model_name,
                    "success",
                    "provider_success",
                )
            )
            self._attempts = tuple(attempts)
            active = self._unexpired(actions, as_of)
            if input_hash is not None and active:
                self._remember(input_hash, active)
                self._write_cache(input_hash, active, as_of)
            return self._filter_actions(actions, candidates, as_of)
        if attempts:
            self._attempts = tuple(attempts)
        else:
            self._attempts = (
                ProviderAttempt(
                    "service",
                    "none",
                    "error",
                    "no_provider",
                ),
            )
        return []

    def _remember(self, input_hash: str, actions: list[RiskAction]) -> None:
        action_tuple = tuple(actions)
        self._batch_results[input_hash] = _MemoryCacheEntry(
            actions=action_tuple,
            expires_at=max(action.valid_until for action in action_tuple),
        )

    def _read_cache(
        self,
        input_hash: str,
        as_of: datetime,
    ) -> list[RiskAction] | None:
        try:
            lines = self.cache_path.read_text(encoding="utf-8").splitlines()
        except (FileNotFoundError, OSError, UnicodeError):
            return None
        for line in reversed(lines):
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or record.get("input_hash") != input_hash:
                    continue
                if set(record) != {"input_hash", "expires_at", "actions"}:
                    return None
                expires_at = datetime.fromisoformat(
                    str(record["expires_at"]).replace("Z", "+00:00")
                )
                if expires_at <= as_of or not isinstance(record["actions"], list):
                    return None
                actions = [RiskAction.model_validate(item) for item in record["actions"]]
                active = self._unexpired(actions, as_of)
                return active or None
            except (KeyError, TypeError, ValueError):
                return None
        return None

    def _write_cache(
        self,
        input_hash: str,
        actions: list[RiskAction],
        as_of: datetime,
    ) -> None:
        active = self._unexpired(actions, as_of)
        if not active:
            return
        record = {
            "input_hash": input_hash,
            "expires_at": max(action.valid_until for action in active).isoformat(),
            "actions": [action.model_dump(mode="json") for action in active],
        }
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as cache_file:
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

    @staticmethod
    def _unexpired(
        actions: list[RiskAction],
        as_of: datetime,
    ) -> list[RiskAction]:
        active = []
        for action in actions:
            try:
                if action.valid_until > as_of:
                    active.append(action)
            except TypeError:
                continue
        return active

    @classmethod
    def _filter_actions(
        cls,
        actions: list[RiskAction] | tuple[RiskAction, ...],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        return [
            action
            for action in cls._unexpired(list(actions), as_of)
            if cls._allowed_for_candidate(action, candidates)
        ]

    @staticmethod
    def _allowed_for_candidate(
        action: RiskAction,
        candidates: dict[str, str],
    ) -> bool:
        side = candidates.get(action.symbol)
        if action.action == "neutral":
            return True
        if action.action == "block_new":
            return side in {"long", "short"}
        if action.action == "reduce_long":
            return side == "long"
        return action.action == "reduce_short" and side == "short"


def event_batch_hash(events: list[dict[str, object]]) -> str:
    canonical = json.dumps(
        public_events(events),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _safe_metadata(value: object, fallback: str) -> str:
    return value if isinstance(value, str) and value else fallback
