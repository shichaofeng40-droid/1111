import hashlib
import json
from datetime import datetime
from pathlib import Path

from crypto_mr.config import ModelConfig
from crypto_mr.model_filter.active_actions import ActiveActionBook
from crypto_mr.model_filter.audit import ProviderAttempt
from crypto_mr.model_filter.cache import (
    CacheSafetyError,
    MODEL_CACHE_VERSION,
    append_cached_evaluation,
    read_cached_evaluation,
)
from crypto_mr.model_filter.evaluation import (
    ActionKey,
    ActiveRiskAction,
    CachedEvaluation,
    ModelProvenance,
    action_key,
)
from crypto_mr.model_filter.provider_evaluation import (
    evaluate_providers,
    provider_metadata,
)
from crypto_mr.model_filter.providers import (
    PROMPT_VERSION,
    ModelProvider,
    public_events,
)
from crypto_mr.model_filter.schema import RISK_ACTION_SCHEMA_VERSION, RiskAction


DEFAULT_CACHE_PATH = Path("data/model_cache.jsonl")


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
        self._cache_namespace = model_cache_namespace(config, providers)
        self._disk_cache_enabled = True
        self._batch_results: dict[str, CachedEvaluation] = {}
        self._active = ActiveActionBook()
        self._attempts: tuple[ProviderAttempt, ...] = ()
        self._action_provenance: dict[ActionKey, ModelProvenance] = {}
        self._action_provenance_occurrences: tuple[ModelProvenance, ...] = ()

    def audit_metadata(self) -> dict[str, str]:
        providers = [
            provider_metadata(provider, "provider_name", "unknown-provider")
            for provider in self.providers
        ]
        models = [
            provider_metadata(provider, "model_name", "unknown-model")
            for provider in self.providers
        ]
        return {
            "provider": ">".join(providers) if providers else "unknown-provider",
            "model": ">".join(models) if models else "unknown-model",
            "prompt_version": PROMPT_VERSION,
        }

    def attempt_trace(self) -> tuple[ProviderAttempt, ...]:
        return self._attempts

    def action_provenance(self) -> dict[ActionKey, ModelProvenance]:
        return dict(self._action_provenance)

    def action_provenance_sequence(self) -> tuple[ModelProvenance, ...]:
        return self._action_provenance_occurrences

    def evaluate(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        """Preserve the candidate-filtered Task 6 API."""
        self._attempts = ()
        self._action_provenance = {}
        self._action_provenance_occurrences = ()
        if self._skip_legacy_evaluation(events):
            return []
        evaluation = self._evaluate_event_batch(
            events,
            candidates,
            as_of,
            require_candidate_match=True,
        )
        if evaluation is None:
            return []
        actions = self._filter_actions(evaluation.actions, candidates, as_of)
        self._action_provenance = {action_key(action): evaluation.provenance for action in actions}
        self._action_provenance_occurrences = tuple(evaluation.provenance for _ in actions)
        return actions

    def evaluate_for_audit(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        """Return schema-valid actions; the backtest owns policy validation."""
        self._attempts = ()
        self._action_provenance = {}
        self._action_provenance_occurrences = ()
        if self.config.mode == "off":
            self._attempts = (ProviderAttempt("service", "none", "skipped", "model_mode_off"),)
            return []
        if not events:
            return self._read_active(as_of)

        evaluation = self._evaluate_event_batch(
            events,
            candidates,
            as_of,
            require_candidate_match=False,
        )
        batch_actions: tuple[RiskAction, ...] = ()
        active_batch: list[RiskAction] = []
        if evaluation is not None:
            batch_actions = evaluation.actions
            active_batch = self._filter_active_actions(
                batch_actions,
                candidates,
                as_of,
            )
            self._active.replace_valid_batch(
                tuple(ActiveRiskAction(action, evaluation.provenance) for action in active_batch)
            )
            self._action_provenance = {
                action_key(action): evaluation.provenance for action in batch_actions
            }
            self._action_provenance_occurrences = tuple(
                evaluation.provenance for _ in batch_actions
            )

        batch_keys = {action_key(action) for action in active_batch}
        active = self._read_active(as_of, exclude_keys=batch_keys)
        return [*batch_actions, *active]

    def active_actions(self, as_of: datetime) -> list[RiskAction]:
        self._attempts = ()
        self._action_provenance = {}
        self._action_provenance_occurrences = ()
        return self._read_active(as_of)

    def _skip_legacy_evaluation(self, events: list[dict[str, object]]) -> bool:
        if self.config.mode == "off":
            self._attempts = (ProviderAttempt("service", "none", "skipped", "model_mode_off"),)
            return True
        if not events:
            self._attempts = (ProviderAttempt("service", "none", "skipped", "empty_events"),)
            return True
        return False

    def _evaluate_event_batch(
        self,
        events: list[dict[str, object]],
        candidates: dict[str, str],
        as_of: datetime,
        *,
        require_candidate_match: bool,
    ) -> CachedEvaluation | None:
        try:
            input_hash = event_batch_hash(events)
        except (TypeError, UnicodeError, ValueError):
            return self._analyze(events, as_of, input_hash=None)

        memory_entry = self._batch_results.get(input_hash)
        if self._cache_usable(
            memory_entry,
            candidates,
            as_of,
            require_candidate_match=require_candidate_match,
        ):
            assert memory_entry is not None
            self._attempts = (_cache_attempt(memory_entry.provenance, "memory_cache_hit"),)
            return memory_entry
        self._batch_results.pop(input_hash, None)

        disk_entry = None
        if self._disk_cache_enabled:
            try:
                disk_entry = read_cached_evaluation(
                    self.cache_path,
                    self._cache_namespace,
                    input_hash,
                    as_of,
                )
            except CacheSafetyError:
                self._disk_cache_enabled = False
        if self._cache_usable(
            disk_entry,
            candidates,
            as_of,
            require_candidate_match=require_candidate_match,
        ):
            assert disk_entry is not None
            self._batch_results[input_hash] = disk_entry
            self._attempts = (_cache_attempt(disk_entry.provenance, "disk_cache_hit"),)
            return disk_entry
        return self._analyze(events, as_of, input_hash=input_hash)

    def _analyze(
        self,
        events: list[dict[str, object]],
        as_of: datetime,
        *,
        input_hash: str | None,
    ) -> CachedEvaluation | None:
        result = evaluate_providers(self.providers, events, as_of)
        self._attempts = result.attempts
        evaluation = result.evaluation
        if evaluation is None:
            return None
        active = tuple(action for action in evaluation.actions if action.valid_until > as_of)
        if input_hash is not None and active:
            cached = CachedEvaluation(
                actions=active,
                expires_at=max(action.valid_until for action in active),
                provenance=evaluation.provenance,
            )
            self._batch_results[input_hash] = cached
            if self._disk_cache_enabled:
                append_cached_evaluation(
                    self.cache_path,
                    self._cache_namespace,
                    input_hash,
                    cached,
                )
        return evaluation

    @classmethod
    def _cache_usable(
        cls,
        entry: CachedEvaluation | None,
        candidates: dict[str, str],
        as_of: datetime,
        *,
        require_candidate_match: bool,
    ) -> bool:
        if entry is None or entry.expires_at <= as_of:
            return False
        return not require_candidate_match or bool(
            cls._filter_actions(entry.actions, candidates, as_of)
        )

    def _read_active(
        self,
        as_of: datetime,
        *,
        exclude_keys: set[tuple[str, str, str]] | None = None,
    ) -> list[RiskAction]:
        result = self._active.evaluate(as_of, exclude_keys=exclude_keys)
        self._attempts = (*self._attempts, *result.attempts)
        for key, provenance in result.provenance:
            self._action_provenance.setdefault(key, provenance)
        self._action_provenance_occurrences = (
            *self._action_provenance_occurrences,
            *(provenance for _, provenance in result.provenance),
        )
        return list(result.actions)

    @staticmethod
    def _filter_actions(
        actions: tuple[RiskAction, ...],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        return [
            action
            for action in actions
            if action.valid_until > as_of
            and ModelRiskService._allowed_for_candidate(action, candidates)
        ]

    @staticmethod
    def _filter_active_actions(
        actions: tuple[RiskAction, ...],
        candidates: dict[str, str],
        as_of: datetime,
    ) -> list[RiskAction]:
        return [
            action
            for action in actions
            if action.valid_until > as_of
            and ModelRiskService._allowed_for_active(action, candidates)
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

    @staticmethod
    def _allowed_for_active(
        action: RiskAction,
        candidates: dict[str, str],
    ) -> bool:
        side = candidates.get(action.symbol)
        if side not in {"long", "short"}:
            return False
        if action.action in {"neutral", "block_new"}:
            return True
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


def model_cache_namespace(
    config: ModelConfig,
    providers: list[ModelProvider],
) -> str:
    payload = {
        "cache_version": MODEL_CACHE_VERSION,
        "schema_version": RISK_ACTION_SCHEMA_VERSION,
        "mode": config.mode,
        "providers": [
            {
                "provider_name": provider_metadata(
                    provider,
                    "provider_name",
                    "unknown-provider",
                ),
                "model_name": provider_metadata(
                    provider,
                    "model_name",
                    "unknown-model",
                ),
                "prompt_version": provider_metadata(
                    provider,
                    "prompt_version",
                    "unknown-prompt-version",
                ),
            }
            for provider in providers
        ],
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _cache_attempt(provenance: ModelProvenance, reason: str) -> ProviderAttempt:
    return ProviderAttempt(
        provider=provenance.provider,
        model=provenance.model,
        status="cache",
        reason=reason,
        prompt_version=provenance.prompt_version,
    )
