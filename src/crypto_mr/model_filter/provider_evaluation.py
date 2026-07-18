from dataclasses import dataclass
from datetime import datetime

from crypto_mr.model_filter.audit import (
    ProviderAttempt,
    normalized_attempt_trace,
)
from crypto_mr.model_filter.evaluation import CachedEvaluation, ModelProvenance
from crypto_mr.model_filter.providers import ModelProvider
from crypto_mr.model_filter.schema import RiskAction


@dataclass(frozen=True)
class ProviderEvaluation:
    evaluation: CachedEvaluation | None
    attempts: tuple[ProviderAttempt, ...]


def evaluate_providers(
    providers: list[ModelProvider],
    events: list[dict[str, object]],
    as_of: datetime,
) -> ProviderEvaluation:
    attempts: list[ProviderAttempt] = []
    for provider in providers:
        try:
            raw = provider.analyze(events)
        except Exception as exc:
            provider_trace = list(normalized_attempt_trace(provider))
            attempts.extend(
                provider_trace
                or [
                    provider_attempt(
                        provider,
                        "error",
                        "provider_error",
                        type(exc).__name__,
                    )
                ]
            )
            continue

        provider_trace = list(normalized_attempt_trace(provider))
        if not isinstance(raw, list):
            attempts.extend(
                _invalid_provider_trace(
                    provider,
                    provider_trace,
                    reason="response_not_list",
                    error="TypeError",
                )
            )
            continue
        try:
            actions = tuple(RiskAction.model_validate(item) for item in raw)
        except Exception as exc:
            attempts.extend(
                _invalid_provider_trace(
                    provider,
                    provider_trace,
                    reason="schema_validation_failed",
                    error=type(exc).__name__,
                )
            )
            continue

        attempts.extend(
            provider_trace or [provider_attempt(provider, "success", "provider_success")]
        )
        provenance = _successful_provenance(attempts, provider)
        return ProviderEvaluation(
            evaluation=CachedEvaluation(
                actions=actions,
                expires_at=max(
                    (action.valid_until for action in actions),
                    default=as_of,
                ),
                provenance=provenance,
            ),
            attempts=tuple(attempts),
        )

    return ProviderEvaluation(
        evaluation=None,
        attempts=tuple(attempts) or (ProviderAttempt("service", "none", "error", "no_provider"),),
    )


def provider_metadata(provider: ModelProvider, field: str, fallback: str) -> str:
    value = getattr(provider, field, None)
    return value if isinstance(value, str) and value else fallback


def provider_attempt(
    provider: ModelProvider,
    status: str,
    reason: str,
    error: str = "",
) -> ProviderAttempt:
    return ProviderAttempt(
        provider=provider_metadata(provider, "provider_name", "unknown-provider"),
        model=provider_metadata(provider, "model_name", "unknown-model"),
        status=(
            "success" if status == "success" else "invalid" if status == "invalid" else "error"
        ),
        reason=reason,
        error=error,
        prompt_version=provider_metadata(
            provider,
            "prompt_version",
            "unknown-prompt-version",
        ),
    )


def _invalid_provider_trace(
    provider: ModelProvider,
    trace: list[ProviderAttempt],
    *,
    reason: str,
    error: str,
) -> list[ProviderAttempt]:
    if not trace:
        return [provider_attempt(provider, "invalid", reason, error)]
    if any(attempt.status == "invalid" for attempt in trace):
        return trace
    invalid = list(trace)
    for index in range(len(invalid) - 1, -1, -1):
        attempt = invalid[index]
        if attempt.status != "success":
            continue
        invalid[index] = ProviderAttempt(
            provider=attempt.provider,
            model=attempt.model,
            status="invalid",
            reason=reason,
            error=error,
            prompt_version=attempt.prompt_version,
        )
        return invalid
    return [*invalid, provider_attempt(provider, "invalid", reason, error)]


def _successful_provenance(
    attempts: list[ProviderAttempt],
    provider: ModelProvider,
) -> ModelProvenance:
    for attempt in reversed(attempts):
        if attempt.status == "success":
            return ModelProvenance(
                provider=attempt.provider,
                model=attempt.model,
                prompt_version=attempt.prompt_version,
            )
    return ModelProvenance(
        provider=provider_metadata(provider, "provider_name", "unknown-provider"),
        model=provider_metadata(provider, "model_name", "unknown-model"),
        prompt_version=provider_metadata(
            provider,
            "prompt_version",
            "unknown-prompt-version",
        ),
    )
