import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from crypto_mr.config import ModelConfig
from crypto_mr.model_filter.active_actions import action_key
from crypto_mr.model_filter.audit import ProviderAttempt
from crypto_mr.model_filter.evaluation import ModelProvenance
from crypto_mr.model_filter.providers import (
    DeepSeekReviewProvider,
    OpenAICompatibleProvider,
    create_providers,
    public_events,
)
from crypto_mr.model_filter.schema import RiskAction
from crypto_mr.model_filter.service import ModelRiskService, event_batch_hash


AS_OF = datetime(2026, 7, 17, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def isolate_default_model_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)


def action_payload(
    *,
    symbol: str = "BTCUSDT",
    action: str = "reduce_long",
    confidence: float = 0.9,
    valid_until: str = "2026-07-18T00:00:00Z",
) -> dict[str, object]:
    return {
        "symbol": symbol,
        "action": action,
        "event_type": "exchange",
        "severity": "high",
        "confidence": confidence,
        "valid_until": valid_until,
        "reason": "withdrawals suspended",
    }


class FakeProvider:
    def __init__(
        self,
        response: object = None,
        *,
        error: Exception | None = None,
        provider_name: str = "fixture-provider",
        model_name: str = "fixture-model",
        prompt_version: str = "fixture-prompt-v1",
    ) -> None:
        self.response = [] if response is None else response
        self.error = error
        self.calls = 0
        self.provider_name = provider_name
        self.model_name = model_name
        self.prompt_version = prompt_version

    def analyze(self, events: list[dict[str, object]]) -> object:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


class StringSubclass(str):
    pass


@pytest.mark.parametrize(
    ("events", "mode"),
    [
        ([{"headline": "exchange notice"}], "off"),
        ([], "cloud"),
    ],
)
def test_disabled_or_empty_batch_never_calls_provider(
    events: list[dict[str, object]],
    mode: str,
) -> None:
    provider = FakeProvider()
    service = ModelRiskService(ModelConfig(mode=mode), [provider])

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == []
    assert provider.calls == 0


def test_model_service_exposes_deterministic_audit_metadata() -> None:
    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:8080/v1",
        api_key_env=None,
        model="local-test-model",
        timeout_seconds=1.0,
        provider_name="local",
    )
    service = ModelRiskService(ModelConfig(mode="local"), [provider])

    assert service.audit_metadata() == {
        "provider": "local",
        "model": "local-test-model",
        "prompt_version": "risk-actions-v2",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"action": "increase_long"},
        {"symbol": "btc-usdt"},
        {"event_type": "PROVIDER_EVENT_TYPE_SENTINEL"},
        {"confidence": 1.1},
        {"unexpected": "field"},
    ],
)
def test_risk_action_rejects_values_outside_strict_schema(
    change: dict[str, object],
) -> None:
    payload = action_payload()
    payload.update(change)

    with pytest.raises(ValidationError):
        RiskAction.model_validate(payload)


@pytest.mark.parametrize("confidence", [True, False, "0.9"])
def test_risk_action_rejects_coerced_confidence_values(
    confidence: object,
) -> None:
    payload = action_payload()
    payload["confidence"] = confidence

    with pytest.raises(ValidationError):
        RiskAction.model_validate(payload)


def test_risk_action_requires_timezone_aware_valid_until() -> None:
    payload = action_payload(valid_until="2026-07-18T00:00:00")

    with pytest.raises(ValidationError):
        RiskAction.model_validate(payload)


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        httpx.TimeoutException("timed out"),
        httpx.HTTPStatusError(
            "bad response",
            request=httpx.Request("POST", "https://model.invalid"),
            response=httpx.Response(503),
        ),
    ],
)
def test_provider_failure_falls_back_to_no_actions(error: Exception) -> None:
    provider = FakeProvider(error=error)
    service = ModelRiskService(ModelConfig(), [provider])

    assert service.evaluate([{"headline": "notice"}], {"BTCUSDT": "long"}, AS_OF) == []
    trace = service.attempt_trace()
    assert [(attempt.status, attempt.reason, attempt.error) for attempt in trace] == [
        ("error", "provider_error", type(error).__name__)
    ]
    assert str(error) not in repr(trace)


def test_invalid_provider_output_falls_back_to_no_actions() -> None:
    provider = FakeProvider([action_payload(action="increase_long")])
    service = ModelRiskService(ModelConfig(), [provider])

    assert service.evaluate([{"headline": "notice"}], {"BTCUSDT": "long"}, AS_OF) == []
    assert [
        (attempt.status, attempt.reason, attempt.error) for attempt in service.attempt_trace()
    ] == [("invalid", "schema_validation_failed", "ValidationError")]


def test_provider_attempt_trace_preserves_failure_then_fallback_success() -> None:
    failed = FakeProvider(
        error=TimeoutError("MUST_NOT_BE_RECORDED"),
        provider_name="deepseek",
        model_name="deepseek-test",
    )
    fallback = FakeProvider(
        [action_payload()],
        provider_name="qwen",
        model_name="qwen-test",
    )
    service = ModelRiskService(ModelConfig(), [failed, fallback])

    result = service.evaluate(
        [{"headline": "notice"}],
        {"BTCUSDT": "long"},
        AS_OF,
    )
    trace = service.attempt_trace()

    assert [action.action for action in result] == ["reduce_long"]
    assert [
        (
            attempt.provider,
            attempt.model,
            attempt.status,
            attempt.reason,
            attempt.error,
        )
        for attempt in trace
    ] == [
        (
            "deepseek",
            "deepseek-test",
            "error",
            "provider_error",
            "TimeoutError",
        ),
        (
            "qwen",
            "qwen-test",
            "success",
            "provider_success",
            "",
        ),
    ]
    assert "MUST_NOT_BE_RECORDED" not in repr(trace)


def test_provider_attempt_trace_marks_schema_failure_as_invalid() -> None:
    invalid = FakeProvider(
        [action_payload(action="increase_long")],
        provider_name="deepseek",
        model_name="deepseek-test",
    )
    fallback = FakeProvider(
        [action_payload()],
        provider_name="local",
        model_name="local-test",
    )
    service = ModelRiskService(ModelConfig(), [invalid, fallback])

    result = service.evaluate(
        [{"headline": "notice"}],
        {"BTCUSDT": "long"},
        AS_OF,
    )
    trace = service.attempt_trace()

    assert [action.action for action in result] == ["reduce_long"]
    assert [(attempt.status, attempt.reason, attempt.error) for attempt in trace] == [
        ("invalid", "schema_validation_failed", "ValidationError"),
        ("success", "provider_success", ""),
    ]


@pytest.mark.parametrize(
    ("payload", "candidates", "expected_action"),
    [
        (action_payload(action="reduce_long"), {"BTCUSDT": "long"}, "reduce_long"),
        (action_payload(action="reduce_short"), {"BTCUSDT": "short"}, "reduce_short"),
        (action_payload(action="block_new"), {"BTCUSDT": "long"}, "block_new"),
        (action_payload(action="block_new"), {"BTCUSDT": "short"}, "block_new"),
        (action_payload(action="neutral"), {}, "neutral"),
    ],
)
def test_action_is_accepted_only_when_it_cannot_change_candidate_direction(
    payload: dict[str, object],
    candidates: dict[str, str],
    expected_action: str,
) -> None:
    service = ModelRiskService(ModelConfig(), [FakeProvider([payload])])

    result = service.evaluate([{"headline": "notice"}], candidates, AS_OF)

    assert [action.action for action in result] == [expected_action]


@pytest.mark.parametrize(
    ("payload", "candidates"),
    [
        (action_payload(action="reduce_long"), {"BTCUSDT": "short"}),
        (action_payload(action="reduce_short"), {"BTCUSDT": "long"}),
        (action_payload(action="reduce_long"), {}),
        (action_payload(action="block_new"), {}),
    ],
)
def test_action_cannot_create_amplify_or_reverse_a_candidate(
    payload: dict[str, object],
    candidates: dict[str, str],
) -> None:
    service = ModelRiskService(ModelConfig(), [FakeProvider([payload])])

    assert service.evaluate([{"headline": "notice"}], candidates, AS_OF) == []


@pytest.mark.parametrize(
    "valid_until",
    [
        "2026-07-16T23:59:59Z",
        "2026-07-17T00:00:00Z",
    ],
)
def test_action_at_or_before_as_of_is_expired(valid_until: str) -> None:
    service = ModelRiskService(
        ModelConfig(),
        [FakeProvider([action_payload(valid_until=valid_until)])],
    )

    assert (
        service.evaluate(
            [{"headline": "notice"}],
            {"BTCUSDT": "long"},
            AS_OF,
        )
        == []
    )


@pytest.mark.parametrize(
    ("payload", "candidates"),
    [
        (action_payload(action="reduce_short"), {"BTCUSDT": "long"}),
        (
            action_payload(valid_until="2026-07-17T00:00:00Z"),
            {"BTCUSDT": "long"},
        ),
        (action_payload(symbol="ETHUSDT"), {"BTCUSDT": "long"}),
    ],
)
def test_audit_evaluation_returns_schema_valid_actions_before_candidate_filtering(
    payload: dict[str, object],
    candidates: dict[str, str],
) -> None:
    service = ModelRiskService(ModelConfig(), [FakeProvider([payload])])

    result = service.evaluate_for_audit(
        [{"headline": "notice"}],
        candidates,
        AS_OF,
    )

    assert result == [RiskAction.model_validate(payload)]


def test_active_actions_replay_without_provider_and_expire_exactly_once() -> None:
    valid_until = AS_OF + timedelta(hours=3)
    provider = FakeProvider(
        [
            action_payload(
                action="block_new",
                valid_until=valid_until.isoformat(),
            )
        ]
    )
    service = ModelRiskService(ModelConfig(), [provider])
    candidates = {"BTCUSDT": "long"}

    initial = service.evaluate_for_audit(
        [{"headline": "notice"}],
        candidates,
        AS_OF,
    )
    hour_one = service.evaluate_for_audit([], candidates, AS_OF + timedelta(hours=1))
    hour_two = service.evaluate_for_audit([], candidates, AS_OF + timedelta(hours=2))
    expiry = service.evaluate_for_audit([], candidates, valid_until)
    after_expiry = service.evaluate_for_audit(
        [],
        candidates,
        valid_until + timedelta(hours=1),
    )

    assert [action.action for action in initial] == ["block_new"]
    assert hour_one == initial
    assert hour_two == initial
    assert expiry == initial
    assert after_expiry == []
    assert provider.calls == 1
    assert [
        (attempt.provider, attempt.model, attempt.status, attempt.reason)
        for attempt in service.attempt_trace()
    ] == []


def test_duplicate_action_is_not_folded_before_audit_but_active_keeps_longest() -> None:
    provider = FakeProvider(
        [
            action_payload(
                action="block_new",
                valid_until=(AS_OF + timedelta(hours=4)).isoformat(),
            ),
            action_payload(
                action="block_new",
                valid_until=(AS_OF + timedelta(hours=8)).isoformat(),
            ),
        ]
    )
    service = ModelRiskService(ModelConfig(), [provider])
    candidates = {"BTCUSDT": "long"}

    initial = service.evaluate_for_audit(
        [{"headline": "notice"}],
        candidates,
        AS_OF,
    )
    replay = service.evaluate_for_audit(
        [],
        candidates,
        AS_OF + timedelta(hours=1),
    )

    assert len(initial) == 2
    assert [action.valid_until for action in replay] == [AS_OF + timedelta(hours=8)]


def test_unfiltered_invalid_action_survives_cache_but_never_becomes_active(
    tmp_path: Path,
) -> None:
    payload = action_payload(action="reduce_short")
    events = [{"headline": "notice"}]
    candidates = {"BTCUSDT": "long"}
    cache_path = tmp_path / "model-cache.jsonl"
    provider = FakeProvider([payload])
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    initial = service.evaluate_for_audit(events, candidates, AS_OF)
    memory = service.evaluate_for_audit(events, candidates, AS_OF)
    active = service.evaluate_for_audit(
        [],
        candidates,
        AS_OF + timedelta(hours=1),
    )
    disk_service = ModelRiskService(
        ModelConfig(),
        [FakeProvider(error=AssertionError("disk cache was not used"))],
        cache_path=cache_path,
    )
    disk = disk_service.evaluate_for_audit(events, candidates, AS_OF)

    expected = [RiskAction.model_validate(payload)]
    assert initial == memory == disk == expected
    assert active == []
    assert provider.calls == 1
    assert disk_service.attempt_trace()[0].reason == "disk_cache_hit"


def test_action_provenance_survives_memory_and_disk_cache(
    tmp_path: Path,
) -> None:
    payload = action_payload()
    action = RiskAction.model_validate(payload)
    events = [{"headline": "provenance cache event"}]
    candidates = {"BTCUSDT": "long"}
    cache_path = tmp_path / "model-cache.jsonl"
    provider = FakeProvider(
        [payload],
        provider_name="provider-a",
        model_name="model-a",
        prompt_version="prompt-a",
    )
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    service.evaluate_for_audit(events, candidates, AS_OF)
    initial = service.action_provenance()
    service.evaluate_for_audit(events, candidates, AS_OF)
    memory = service.action_provenance()
    disk_service = ModelRiskService(
        ModelConfig(),
        [
            FakeProvider(
                error=AssertionError("disk cache was not used"),
                provider_name="provider-a",
                model_name="model-a",
                prompt_version="prompt-a",
            )
        ],
        cache_path=cache_path,
    )
    disk_service.evaluate_for_audit(events, candidates, AS_OF)
    disk = disk_service.action_provenance()

    expected = {
        action_key(action): ModelProvenance(
            provider="provider-a",
            model="model-a",
            prompt_version="prompt-a",
        )
    }
    assert initial == memory == disk == expected
    assert provider.calls == 1


def test_new_event_batch_deterministically_replaces_same_symbol_action() -> None:
    provider = FakeProvider(
        [
            action_payload(
                action="reduce_long",
                valid_until=(AS_OF + timedelta(hours=6)).isoformat(),
            )
        ]
    )
    service = ModelRiskService(ModelConfig(), [provider])
    candidates = {"BTCUSDT": "long"}
    service.evaluate_for_audit([{"headline": "first"}], candidates, AS_OF)
    provider.response = [
        action_payload(
            action="block_new",
            valid_until=(AS_OF + timedelta(hours=3)).isoformat(),
        )
    ]

    updated = service.evaluate_for_audit(
        [{"headline": "second"}],
        candidates,
        AS_OF + timedelta(hours=1),
    )
    replay = service.evaluate_for_audit(
        [],
        candidates,
        AS_OF + timedelta(hours=2),
    )
    expiry = service.evaluate_for_audit(
        [],
        candidates,
        AS_OF + timedelta(hours=3),
    )

    assert [action.action for action in updated] == ["block_new"]
    assert [action.action for action in replay] == ["block_new"]
    assert [action.action for action in expiry] == ["block_new"]
    assert provider.calls == 2


def completion_response(actions: list[dict[str, object]]) -> dict[str, object]:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps({"actions": actions}),
                }
            }
        ]
    }


def test_openai_compatible_provider_sends_only_public_event_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=completion_response([action_payload()]))

    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-secret")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        base_url="https://model.example/v1/",
        api_key_env="DEEPSEEK_API_KEY",
        model="flash-model",
        timeout_seconds=3.0,
        client=client,
    )

    result = provider.analyze(
        [
            {
                "headline": "withdrawals suspended",
                "summary": "public exchange notice",
                "source": "exchange",
                "published_at": "2026-07-17T00:00:00Z",
                "symbols": ["BTCUSDT"],
                "url": "https://exchange.example/notices/1",
                "price": 99_999,
                "account_balance": 123,
                "api_key": "must-not-leak",
            }
        ]
    )

    assert result == [action_payload()]
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://model.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer deepseek-test-secret"
    payload = json.loads(request.content)
    assert payload["model"] == "flash-model"
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert payload["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    model_input = json.loads(payload["messages"][1]["content"])
    assert model_input == {
        "events": [
            {
                "headline": "withdrawals suspended",
                "summary": "public exchange notice",
                "source": "exchange",
                "published_at": "2026-07-17T00:00:00Z",
                "symbols": ["BTCUSDT"],
                "url": "https://exchange.example/notices/1",
            }
        ]
    }
    assert b"must-not-leak" not in request.content
    assert request.extensions["timeout"] == {
        "connect": 3.0,
        "read": 3.0,
        "write": 3.0,
        "pool": 3.0,
    }


def test_local_provider_has_no_auth_and_does_not_require_cloud_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=completion_response([]))

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:8080/v1",
        api_key_env=None,
        model="local-model",
        timeout_seconds=2.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert provider.analyze([{"headline": "public notice"}]) == []
    assert len(requests) == 1
    assert "authorization" not in requests[0].headers


@pytest.mark.parametrize(
    "event",
    [
        {
            "headline": "public notice",
            "summary": {"details": {"api_key": "nested-secret"}},
        },
        {
            "headline": "public notice",
            "symbols": {"symbol": "BTCUSDT"},
        },
        {
            "headline": "public notice",
            "url": "https://exchange.example/notices/1?api_key=secret",
        },
        {
            "headline": "public notice",
            "url": "https://exchange.example/notices/1#access_token=secret",
        },
    ],
)
def test_invalid_cloud_events_are_not_sent_and_fall_back(
    event: dict[str, object],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=completion_response([]))

    cloud = OpenAICompatibleProvider(
        base_url="https://model.example/v1",
        api_key_env=None,
        model="cloud-model",
        timeout_seconds=3.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    fallback = FakeProvider([action_payload()])
    service = ModelRiskService(ModelConfig(), [cloud, fallback])

    result = service.evaluate([event], {"BTCUSDT": "long"}, AS_OF)

    assert result == [RiskAction.model_validate(action_payload())]
    assert fallback.calls == 1
    assert requests == []


def test_public_event_sanitizer_accepts_an_ordinary_public_url() -> None:
    event = {
        "headline": "public notice",
        "url": "https://exchange.example/notices/1?page=2#details",
    }

    assert public_events([event]) == [event]


@pytest.mark.parametrize(
    "event",
    [
        {"headline": b"bytes are not public text"},
        {"headline": ["nested", "list"]},
        {"headline": object()},
        {"headline": StringSubclass("subclass")},
        {"headline": "public notice", "symbols": ["BTCUSDT", ["ETHUSDT"]]},
        {"headline": "x" * 4_001},
        {"headline": "public notice", "url": "ftp://exchange.example/notices/1"},
        {
            "headline": "public notice",
            "url": "https://user:password@exchange.example/notices/1",
        },
    ],
)
def test_public_event_sanitizer_rejects_non_public_field_values(
    event: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        public_events([event])


@pytest.mark.parametrize(
    "response",
    [
        {"choices": []},
        {"choices": [{"message": {"content": "not-json"}}]},
        {"choices": [{"message": {"content": json.dumps({"result": []})}}]},
    ],
)
def test_http_response_with_invalid_schema_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    response: dict[str, object],
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    provider = OpenAICompatibleProvider(
        base_url="https://model.example/v1",
        api_key_env="DEEPSEEK_API_KEY",
        model="flash-model",
        timeout_seconds=3.0,
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response))
        ),
    )

    with pytest.raises((KeyError, TypeError, ValueError)):
        provider.analyze([{"headline": "notice"}])


@pytest.mark.parametrize(
    ("config", "environment", "models", "key_envs"),
    [
        (ModelConfig(mode="off"), "production", [], []),
        (
            ModelConfig(mode="local"),
            "production",
            ["Qwen3.5-9B-MLX-4bit"],
            [None],
        ),
        (
            ModelConfig(mode="cloud", cloud_provider="qwen"),
            "production",
            ["qwen3.7-plus", "Qwen3.5-9B-MLX-4bit"],
            ["DASHSCOPE_API_KEY", None],
        ),
        (
            ModelConfig(mode="cloud", cloud_provider="openai"),
            "production",
            ["Qwen3.5-9B-MLX-4bit"],
            [None],
        ),
        (
            ModelConfig(mode="cloud", cloud_provider="openai"),
            "research",
            ["gpt-5.6-luna", "Qwen3.5-9B-MLX-4bit"],
            ["OPENAI_API_KEY", None],
        ),
    ],
)
def test_provider_factory_enforces_mode_and_cloud_order(
    config: ModelConfig,
    environment: str,
    models: list[str],
    key_envs: list[str | None],
) -> None:
    providers = create_providers(config, environment=environment)

    assert [provider.model for provider in providers] == models
    assert [provider.api_key_env for provider in providers] == key_envs


def test_deepseek_factory_orders_flash_review_then_qwen_and_local() -> None:
    providers = create_providers(ModelConfig(), environment="production")

    assert len(providers) == 3
    deepseek = providers[0]
    assert isinstance(deepseek, DeepSeekReviewProvider)
    assert deepseek.flash.model == "deepseek-v4-flash"
    assert deepseek.flash.api_key_env == "DEEPSEEK_API_KEY"
    assert deepseek.reviewer.model == "deepseek-v4-pro"
    assert deepseek.reviewer.api_key_env == "DEEPSEEK_API_KEY"
    assert providers[1].model == "qwen3.7-plus"
    assert providers[1].api_key_env == "DASHSCOPE_API_KEY"
    assert providers[2].model == "Qwen3.5-9B-MLX-4bit"
    assert providers[2].api_key_env is None


@pytest.mark.parametrize(
    ("events", "confidence", "expected_review_calls"),
    [
        ([{"headline": "routine listing notice"}], 0.9, 0),
        ([{"headline": "routine listing notice"}], 0.69, 1),
        ([{"headline": "Exchange hack confirmed"}], 0.9, 1),
        ([{"headline": "routine listing notice"}], 0.7, 0),
    ],
)
def test_deepseek_review_is_only_used_for_major_or_low_confidence_events(
    events: list[dict[str, object]],
    confidence: float,
    expected_review_calls: int,
) -> None:
    flash = FakeProvider(
        [action_payload(confidence=confidence)],
        provider_name="deepseek",
        model_name="flash-model",
    )
    reviewer = FakeProvider(
        [action_payload(action="block_new")],
        provider_name="deepseek",
        model_name="reviewer-model",
    )
    provider = DeepSeekReviewProvider(flash, reviewer)

    result = provider.analyze(events)

    assert flash.calls == 1
    assert reviewer.calls == expected_review_calls
    expected = "block_new" if expected_review_calls else "reduce_long"
    assert result[0]["action"] == expected
    expected_models = (
        ["flash-model", "reviewer-model"] if expected_review_calls else ["flash-model"]
    )
    assert [
        (attempt.provider, attempt.model, attempt.status, attempt.reason)
        for attempt in provider.attempt_trace()
    ] == [("deepseek", model, "success", "provider_success") for model in expected_models]


@pytest.mark.parametrize(
    ("events", "flash_response", "reason", "error"),
    [
        (
            [{"headline": "Exchange hack confirmed"}],
            {"raw": "MUST_NOT_BE_RECORDED"},
            "response_not_list",
            "TypeError",
        ),
        (
            [{"headline": "Exchange hack confirmed"}],
            [
                {
                    "symbol": "BTCUSDT",
                    "action": "reduce_long",
                    "event_type": "exchange",
                    "severity": "high",
                    "confidence": "MUST_NOT_BE_RECORDED",
                    "valid_until": "2026-07-18T00:00:00Z",
                    "reason": "invalid",
                }
            ],
            "schema_validation_failed",
            "ValidationError",
        ),
        (
            [{"headline": "routine notice"}],
            [
                {
                    "symbol": "BTCUSDT",
                    "action": "reduce_long",
                    "event_type": "exchange",
                    "severity": "high",
                    "confidence": 0.5,
                    "valid_until": "2026-07-18T00:00:00Z",
                }
            ],
            "schema_validation_failed",
            "ValidationError",
        ),
    ],
)
def test_deepseek_flash_is_schema_validated_before_reviewer_success(
    events: list[dict[str, object]],
    flash_response: object,
    reason: str,
    error: str,
) -> None:
    flash = FakeProvider(
        flash_response,
        provider_name="deepseek",
        model_name="flash-model",
    )
    reviewer = FakeProvider(
        [action_payload(action="block_new")],
        provider_name="deepseek",
        model_name="reviewer-model",
    )
    provider = DeepSeekReviewProvider(flash, reviewer)

    result = provider.analyze(events)
    trace = provider.attempt_trace()

    assert result == [action_payload(action="block_new")]
    assert [
        (attempt.model, attempt.status, attempt.reason, attempt.error) for attempt in trace
    ] == [
        ("flash-model", "invalid", reason, error),
        ("reviewer-model", "success", "provider_success", ""),
    ]
    assert "MUST_NOT_BE_RECORDED" not in repr(trace)


def test_deepseek_reviewer_is_schema_validated_before_fallback() -> None:
    flash = FakeProvider(
        [action_payload(confidence=0.5)],
        provider_name="deepseek",
        model_name="flash-model",
    )
    reviewer = FakeProvider(
        [{"symbol": "BTCUSDT", "action": "MUST_NOT_BE_RECORDED"}],
        provider_name="deepseek",
        model_name="reviewer-model",
    )
    provider = DeepSeekReviewProvider(flash, reviewer)

    result = provider.analyze([{"headline": "notice"}])
    trace = provider.attempt_trace()

    assert result == reviewer.response
    assert [
        (attempt.model, attempt.status, attempt.reason, attempt.error) for attempt in trace
    ] == [
        ("flash-model", "success", "provider_success", ""),
        (
            "reviewer-model",
            "invalid",
            "schema_validation_failed",
            "ValidationError",
        ),
    ]
    assert "MUST_NOT_BE_RECORDED" not in repr(trace)


def test_provider_evaluation_preserves_internal_invalid_trace() -> None:
    class InternallyValidatedProvider:
        provider_name = "deepseek"
        model_name = "wrapper"
        prompt_version = "prompt-a"

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            return [{"symbol": "BTCUSDT", "action": "invalid"}]

        def attempt_trace(self) -> tuple[ProviderAttempt, ...]:
            return (
                ProviderAttempt(
                    "deepseek",
                    "flash-model",
                    "success",
                    "provider_success",
                    prompt_version="prompt-a",
                ),
                ProviderAttempt(
                    "deepseek",
                    "reviewer-model",
                    "invalid",
                    "schema_validation_failed",
                    "ValidationError",
                    "prompt-a",
                ),
            )

    fallback = FakeProvider(
        [action_payload(action="block_new")],
        provider_name="qwen",
        model_name="qwen-model",
    )
    service = ModelRiskService(
        ModelConfig(),
        [InternallyValidatedProvider(), fallback],
    )

    result = service.evaluate(
        [{"headline": "notice"}],
        {"BTCUSDT": "long"},
        AS_OF,
    )

    assert [action.action for action in result] == ["block_new"]
    assert [
        (attempt.model, attempt.status, attempt.reason) for attempt in service.attempt_trace()
    ] == [
        ("flash-model", "success", "provider_success"),
        ("reviewer-model", "invalid", "schema_validation_failed"),
        ("qwen-model", "success", "provider_success"),
    ]


def test_deepseek_review_failure_falls_back_to_qwen_before_local() -> None:
    flash = FakeProvider(
        [action_payload(confidence=0.5)],
        provider_name="deepseek",
        model_name="flash-model",
    )
    reviewer = FakeProvider(
        error=TimeoutError("review failed"),
        provider_name="deepseek",
        model_name="reviewer-model",
    )
    qwen = FakeProvider(
        [action_payload(action="block_new")],
        provider_name="qwen",
        model_name="qwen-model",
    )
    local = FakeProvider(
        [action_payload(action="neutral")],
        provider_name="local",
        model_name="local-model",
    )
    service = ModelRiskService(
        ModelConfig(),
        [DeepSeekReviewProvider(flash, reviewer), qwen, local],
    )

    result = service.evaluate(
        [{"headline": "notice"}],
        {"BTCUSDT": "long"},
        AS_OF,
    )

    assert [action.action for action in result] == ["block_new"]
    assert (flash.calls, reviewer.calls, qwen.calls, local.calls) == (1, 1, 1, 0)
    assert [
        (
            attempt.provider,
            attempt.model,
            attempt.status,
            attempt.reason,
            attempt.error,
        )
        for attempt in service.attempt_trace()
    ] == [
        (
            "deepseek",
            "flash-model",
            "success",
            "provider_success",
            "",
        ),
        (
            "deepseek",
            "reviewer-model",
            "error",
            "provider_error",
            "TimeoutError",
        ),
        (
            "qwen",
            "qwen-model",
            "success",
            "provider_success",
            "",
        ),
    ]
    assert "review failed" not in repr(service.attempt_trace())


@pytest.mark.parametrize(
    ("events", "confidence", "expected_model"),
    [
        ([{"headline": "routine listing notice"}], 0.9, "flash-model"),
        ([{"headline": "Exchange hack confirmed"}], 0.9, "reviewer-model"),
        ([{"headline": "routine listing notice"}], 0.5, "reviewer-model"),
    ],
)
def test_deepseek_cache_records_the_actual_result_submodel(
    tmp_path: Path,
    events: list[dict[str, object]],
    confidence: float,
    expected_model: str,
) -> None:
    flash = FakeProvider(
        [action_payload(confidence=confidence)],
        provider_name="deepseek",
        model_name="flash-model",
    )
    reviewer = FakeProvider(
        [action_payload(action="block_new")],
        provider_name="deepseek",
        model_name="reviewer-model",
    )
    cache_path = tmp_path / "model-cache.jsonl"
    service = ModelRiskService(
        ModelConfig(),
        [DeepSeekReviewProvider(flash, reviewer)],
        cache_path=cache_path,
    )

    service.evaluate_for_audit(events, {"BTCUSDT": "long"}, AS_OF)

    record = json.loads(cache_path.read_text(encoding="utf-8"))
    assert record["provenance"] == {
        "provider": "deepseek",
        "model": expected_model,
        "prompt_version": "fixture-prompt-v1",
    }


def test_invalid_cloud_output_falls_back_to_next_provider() -> None:
    invalid = FakeProvider([action_payload(action="increase_long")])
    local = FakeProvider([action_payload(action="reduce_long")])
    service = ModelRiskService(ModelConfig(), [invalid, local])

    result = service.evaluate(
        [{"headline": "notice"}],
        {"BTCUSDT": "long"},
        AS_OF,
    )

    assert [action.action for action in result] == ["reduce_long"]
    assert (invalid.calls, local.calls) == (1, 1)


def test_cloud_http_failure_is_retried_once_and_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    provider = OpenAICompatibleProvider(
        base_url="https://model.example/v1",
        api_key_env="DEEPSEEK_API_KEY",
        model="flash-model",
        timeout_seconds=3.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(httpx.HTTPStatusError):
        provider.analyze([{"headline": "notice"}])
    assert calls == 2


def test_local_http_failure_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:8080/v1",
        api_key_env=None,
        model="local-model",
        timeout_seconds=3.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(httpx.HTTPStatusError):
        provider.analyze([{"headline": "notice"}])
    assert calls == 1


def test_default_cache_path_is_jsonl_under_data() -> None:
    service = ModelRiskService(ModelConfig(), [])

    assert service.cache_path == Path("data/model_cache.jsonl")


def test_same_event_batch_reuses_valid_sha256_jsonl_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_path = tmp_path / "model_cache.jsonl"
    first_events = [
        {
            "headline": "public cache event",
            "source": "exchange",
            "symbols": ["BTCUSDT"],
        }
    ]
    reordered_events = [
        {
            "symbols": ["BTCUSDT"],
            "source": "exchange",
            "headline": "public cache event",
            "api_key": "ignored-input-secret",
        }
    ]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-secret")
    first_provider = FakeProvider([action_payload()])
    first_service = ModelRiskService(
        ModelConfig(),
        [first_provider],
        cache_path=cache_path,
    )

    first_result = first_service.evaluate(
        first_events,
        {"BTCUSDT": "long"},
        AS_OF,
    )
    cached_text = cache_path.read_text(encoding="utf-8")
    cached_record = json.loads(cached_text)
    second_provider = FakeProvider(error=AssertionError("cache was not used"))
    second_service = ModelRiskService(
        ModelConfig(),
        [second_provider],
        cache_path=cache_path,
    )
    second_result = second_service.evaluate(
        reordered_events,
        {"BTCUSDT": "long"},
        AS_OF,
    )

    assert first_result == second_result
    assert (first_provider.calls, second_provider.calls) == (1, 0)
    assert len(cached_text.splitlines()) == 1
    assert len(cached_record["input_hash"]) == 64
    assert set(cached_record) == {
        "cache_version",
        "schema_version",
        "namespace",
        "input_hash",
        "expires_at",
        "actions",
        "provenance",
    }
    assert cached_record["cache_version"] == "model-risk-cache-v2"
    assert cached_record["schema_version"] == "risk-action-v2"
    assert len(cached_record["namespace"]) == 64
    assert cached_record["provenance"] == {
        "model": "fixture-model",
        "prompt_version": "fixture-prompt-v1",
        "provider": "fixture-provider",
    }
    assert "public cache event" not in cached_text
    assert "ignored-input-secret" not in cached_text
    assert "environment-secret" not in cached_text
    assert [
        (attempt.provider, attempt.model, attempt.status, attempt.reason)
        for attempt in second_service.attempt_trace()
    ] == [("fixture-provider", "fixture-model", "cache", "disk_cache_hit")]
    assert second_service.attempt_trace()[0].prompt_version == "fixture-prompt-v1"


def test_cache_namespace_separates_cloud_and_local_modes(tmp_path: Path) -> None:
    cache_path = tmp_path / "model_cache.jsonl"
    events = [{"headline": "mode-specific event"}]
    cloud_provider = FakeProvider([action_payload(action="reduce_long")])
    local_provider = FakeProvider([action_payload(action="block_new")])

    cloud_result = ModelRiskService(
        ModelConfig(mode="cloud"),
        [cloud_provider],
        cache_path=cache_path,
    ).evaluate(events, {"BTCUSDT": "long"}, AS_OF)
    local_result = ModelRiskService(
        ModelConfig(mode="local"),
        [local_provider],
        cache_path=cache_path,
    ).evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in cloud_result] == ["reduce_long"]
    assert [action.action for action in local_result] == ["block_new"]
    assert (cloud_provider.calls, local_provider.calls) == (1, 1)


@pytest.mark.parametrize(
    ("identity_field", "changed_value"),
    [
        ("provider_name", "changed-provider"),
        ("model_name", "changed-model"),
        ("prompt_version", "changed-prompt-v2"),
    ],
)
def test_cache_namespace_separates_ordered_provider_identity(
    tmp_path: Path,
    identity_field: str,
    changed_value: str,
) -> None:
    cache_path = tmp_path / "model_cache.jsonl"
    events = [{"headline": "provider-specific event"}]
    first_provider = FakeProvider([action_payload(action="reduce_long")])
    identity = {
        "provider_name": "fixture-provider",
        "model_name": "fixture-model",
        "prompt_version": "fixture-prompt-v1",
    }
    identity[identity_field] = changed_value
    changed_provider = FakeProvider(
        [action_payload(action="block_new")],
        **identity,
    )

    first_result = ModelRiskService(
        ModelConfig(mode="cloud"),
        [first_provider],
        cache_path=cache_path,
    ).evaluate(events, {"BTCUSDT": "long"}, AS_OF)
    changed_result = ModelRiskService(
        ModelConfig(mode="cloud"),
        [changed_provider],
        cache_path=cache_path,
    ).evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in first_result] == ["reduce_long"]
    assert [action.action for action in changed_result] == ["block_new"]
    assert (first_provider.calls, changed_provider.calls) == (1, 1)


def test_memory_cache_hit_has_an_accurate_attempt_trace() -> None:
    provider = FakeProvider([action_payload()])
    service = ModelRiskService(ModelConfig(), [provider])
    events = [{"headline": "notice"}]

    service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)
    result = service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in result] == ["reduce_long"]
    assert [
        (attempt.provider, attempt.model, attempt.status, attempt.reason)
        for attempt in service.attempt_trace()
    ] == [("fixture-provider", "fixture-model", "cache", "memory_cache_hit")]
    assert service.attempt_trace()[0].prompt_version == "fixture-prompt-v1"
    assert provider.calls == 1


def test_unsafe_legacy_cache_is_atomically_removed_before_provider_fallback(
    tmp_path: Path,
) -> None:
    events = [{"headline": "legacy cache event"}]
    payload = action_payload()
    reason_sentinel = "LEGACY_RAW_REASON_MUST_BE_REMOVED"
    event_type_sentinel = "LEGACY_EVENT_TYPE_MUST_BE_REMOVED"
    payload["reason"] = reason_sentinel
    payload["event_type"] = event_type_sentinel
    cache_path = tmp_path / "model_cache.jsonl"
    cache_path.write_text(
        json.dumps(
            {
                "input_hash": event_batch_hash(events),
                "expires_at": payload["valid_until"],
                "actions": [payload],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    provider = FakeProvider([action_payload(action="block_new")])
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    result = service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in result] == ["block_new"]
    assert provider.calls == 1
    cache_text = cache_path.read_text(encoding="utf-8")
    assert reason_sentinel not in cache_text
    assert event_type_sentinel not in cache_text
    records = [json.loads(line) for line in cache_text.splitlines()]
    assert records
    assert all(record["cache_version"] == "model-risk-cache-v2" for record in records)
    assert all(record["schema_version"] == "risk-action-v2" for record in records)
    assert not list(tmp_path.glob(".model_cache.jsonl.*.tmp"))


def test_failed_sanitation_replace_removes_contaminated_cache_before_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [{"headline": "replace failure event"}]
    sentinel = "RAW_CACHE_SENTINEL_MUST_NOT_SURVIVE_REPLACE_FAILURE"
    payload = action_payload()
    payload["reason"] = sentinel
    cache_path = tmp_path / "model_cache.jsonl"
    cache_path.write_text(
        json.dumps(
            {
                "input_hash": event_batch_hash(events),
                "expires_at": payload["valid_until"],
                "actions": [payload],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def fail_replace(*args: object, **kwargs: object) -> None:
        raise OSError("injected replace failure")

    monkeypatch.setattr("crypto_mr.model_filter.cache.os.replace", fail_replace)
    provider = FakeProvider([action_payload(action="block_new")])
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    result = service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in result] == ["block_new"]
    assert provider.calls == 1
    if cache_path.exists():
        cache_text = cache_path.read_text(encoding="utf-8")
        assert sentinel not in cache_text
        assert all(
            json.loads(line)["cache_version"] == "model-risk-cache-v2"
            for line in cache_text.splitlines()
        )
    assert not list(tmp_path.glob(".model_cache.jsonl.*.tmp"))


def test_cache_is_disabled_when_unsafe_file_cannot_be_rewritten_or_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [{"headline": "unremovable cache event"}]
    sentinel = "UNREMOVABLE_RAW_CACHE_SENTINEL"
    payload = action_payload()
    payload["reason"] = sentinel
    cache_path = tmp_path / "model_cache.jsonl"
    original = (
        json.dumps(
            {
                "input_hash": event_batch_hash(events),
                "expires_at": payload["valid_until"],
                "actions": [payload],
            }
        )
        + "\n"
    )
    cache_path.write_text(original, encoding="utf-8")
    original_unlink = Path.unlink

    def fail_replace(*args: object, **kwargs: object) -> None:
        raise OSError("injected replace failure")

    def fail_original_unlink(
        path: Path,
        missing_ok: bool = False,
    ) -> None:
        if path == cache_path:
            raise OSError("injected removal failure")
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr("crypto_mr.model_filter.cache.os.replace", fail_replace)
    monkeypatch.setattr(Path, "unlink", fail_original_unlink)
    provider = FakeProvider([action_payload(action="block_new")])
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    first = service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)
    second = service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in first] == ["block_new"]
    assert [action.action for action in second] == ["block_new"]
    assert provider.calls == 1
    assert cache_path.read_text(encoding="utf-8") == original
    assert cache_path.read_text(encoding="utf-8").count(sentinel) == 1
    assert not list(tmp_path.glob(".model_cache.jsonl.*.tmp"))


@pytest.mark.parametrize(
    "record_update",
    [
        {"unexpected": "MUST_NOT_BE_RECORDED"},
        {
            "provenance": {
                "provider": "fixture-provider",
                "model": "fixture-model",
                "prompt_version": "fixture-prompt-v1",
                "api_key": "MUST_NOT_BE_RECORDED",
            }
        },
    ],
)
def test_cache_rejects_extra_fields_without_recording_them(
    tmp_path: Path,
    record_update: dict[str, object],
) -> None:
    events = [{"headline": "cache event"}]
    payload = action_payload()
    record: dict[str, object] = {
        "input_hash": event_batch_hash(events),
        "expires_at": payload["valid_until"],
        "actions": [payload],
        "provenance": {
            "provider": "fixture-provider",
            "model": "fixture-model",
            "prompt_version": "fixture-prompt-v1",
        },
    }
    record.update(record_update)
    cache_path = tmp_path / "model_cache.jsonl"
    cache_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    provider = FakeProvider([action_payload(action="block_new")])
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    result = service.evaluate(events, {"BTCUSDT": "long"}, AS_OF)

    assert [action.action for action in result] == ["block_new"]
    assert provider.calls == 1
    assert "MUST_NOT_BE_RECORDED" not in repr(service.attempt_trace())


def test_expired_cache_is_not_reused(tmp_path: Path) -> None:
    cache_path = tmp_path / "model_cache.jsonl"
    events = [{"headline": "withdrawals suspended"}]
    initial = ModelRiskService(
        ModelConfig(),
        [FakeProvider([action_payload(valid_until="2026-07-18T00:00:00Z")])],
        cache_path=cache_path,
    )
    initial.evaluate(events, {"BTCUSDT": "long"}, AS_OF)
    replacement = FakeProvider(
        [action_payload(action="block_new", valid_until="2026-07-20T00:00:00Z")]
    )
    later = ModelRiskService(
        ModelConfig(),
        [replacement],
        cache_path=cache_path,
    )

    result = later.evaluate(
        events,
        {"BTCUSDT": "long"},
        datetime(2026, 7, 19, tzinfo=timezone.utc),
    )

    assert [action.action for action in result] == ["block_new"]
    assert replacement.calls == 1


def test_failed_batches_are_retried_without_a_negative_memory_cache() -> None:
    flash = FakeProvider(error=TimeoutError("cloud unavailable"))
    qwen = FakeProvider(error=TimeoutError("cloud unavailable"))
    local = FakeProvider(error=TimeoutError("local unavailable"))
    service = ModelRiskService(ModelConfig(), [flash, qwen, local])
    events = [{"headline": "notice"}]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == []
    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == []
    assert (flash.calls, qwen.calls, local.calls) == (2, 2, 2)


def test_failed_provider_result_is_not_kept_as_a_negative_memory_cache() -> None:
    provider = FakeProvider(error=TimeoutError("provider unavailable"))
    service = ModelRiskService(ModelConfig(), [provider])
    events = [{"headline": "notice"}]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == []
    provider.error = None
    provider.response = [action_payload()]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == [
        RiskAction.model_validate(action_payload())
    ]
    assert provider.calls == 2


def test_empty_provider_result_is_not_kept_as_a_negative_memory_cache() -> None:
    provider = FakeProvider([])
    service = ModelRiskService(ModelConfig(), [provider])
    events = [{"headline": "notice"}]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == []
    provider.response = [action_payload()]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == [
        RiskAction.model_validate(action_payload())
    ]
    assert provider.calls == 2


def test_expired_memory_actions_are_evicted_and_analyzed_again() -> None:
    provider = FakeProvider([action_payload(valid_until="2026-07-18T00:00:00Z")])
    service = ModelRiskService(ModelConfig(), [provider])
    events = [{"headline": "notice"}]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == [
        RiskAction.model_validate(action_payload(valid_until="2026-07-18T00:00:00Z"))
    ]
    provider.response = [action_payload(action="block_new", valid_until="2026-07-20T00:00:00Z")]

    result = service.evaluate(
        events,
        {"BTCUSDT": "long"},
        datetime(2026, 7, 19, tzinfo=timezone.utc),
    )

    assert [action.action for action in result] == ["block_new"]
    assert provider.calls == 2


def test_filtered_memory_actions_are_evicted_and_analyzed_again() -> None:
    provider = FakeProvider([action_payload(action="reduce_long")])
    service = ModelRiskService(ModelConfig(), [provider])
    events = [{"headline": "notice"}]

    assert service.evaluate(events, {"BTCUSDT": "long"}, AS_OF) == [
        RiskAction.model_validate(action_payload(action="reduce_long"))
    ]
    provider.response = [action_payload(action="block_new")]

    result = service.evaluate(events, {"BTCUSDT": "short"}, AS_OF)

    assert [action.action for action in result] == ["block_new"]
    assert provider.calls == 2


def test_invalid_utf8_cache_is_treated_as_a_cache_miss(tmp_path: Path) -> None:
    cache_path = tmp_path / "model_cache.jsonl"
    cache_path.write_bytes(b"\xff\xfe")
    provider = FakeProvider([action_payload()])
    service = ModelRiskService(ModelConfig(), [provider], cache_path=cache_path)

    result = service.evaluate(
        [{"headline": "notice"}],
        {"BTCUSDT": "long"},
        AS_OF,
    )

    assert result == [RiskAction.model_validate(action_payload())]
    assert provider.calls == 1


def test_invalid_actions_are_not_written_to_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "model_cache.jsonl"
    service = ModelRiskService(
        ModelConfig(),
        [FakeProvider([action_payload(action="increase_long")])],
        cache_path=cache_path,
    )

    assert (
        service.evaluate(
            [{"headline": "notice"}],
            {"BTCUSDT": "long"},
            AS_OF,
        )
        == []
    )
    assert not cache_path.exists()
