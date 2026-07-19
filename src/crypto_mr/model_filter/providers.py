import json
import os
from typing import Protocol
from urllib.parse import unquote_plus, urlsplit

import httpx

from crypto_mr.config import ModelConfig
from crypto_mr.model_filter.audit import ProviderAttempt
from crypto_mr.model_filter.schema import RiskAction


PUBLIC_EVENT_FIELDS = (
    "headline",
    "summary",
    "source",
    "published_at",
    "symbols",
    "url",
)
MAX_PUBLIC_EVENT_TEXT_LENGTH = 4_000
MAX_PUBLIC_EVENT_SYMBOLS = 100
MAX_PUBLIC_EVENT_SYMBOL_LENGTH = 64
SENSITIVE_URL_TERMS = (
    "key",
    "token",
    "secret",
    "signature",
    "auth",
    "password",
    "credential",
)
SYSTEM_PROMPT = (
    "Classify only the supplied public events as risk reductions for existing "
    "strategy candidates. Never create, increase, or reverse a position. "
    "Use event_type only from exchange, regulatory, security, unlock, project, "
    "market, or other. "
    "Return only the required JSON schema."
)
RISK_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": RiskAction.model_json_schema(),
        }
    },
    "required": ["actions"],
    "additionalProperties": False,
}
MAJOR_EVENT_KEYWORDS = (
    "attack",
    "bankrupt",
    "breach",
    "delist",
    "exploit",
    "hack",
    "insolvency",
    "investigation",
    "lawsuit",
    "regulator",
    "suspend",
    "unlock",
    "下架",
    "停止提现",
    "冻结",
    "攻击",
    "清算",
    "监管",
    "破产",
    "诉讼",
    "调查",
    "退市",
    "黑客",
)
OPENAI_RESEARCH_MODEL = "gpt-5.6-luna"
PROMPT_VERSION = "risk-actions-v2"


class ModelProvider(Protocol):
    def analyze(
        self,
        events: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raise NotImplementedError


class OpenAICompatibleProvider:
    def __init__(
        self,
        base_url: str,
        api_key_env: str | None,
        model: str,
        timeout_seconds: float,
        *,
        client: httpx.Client | None = None,
        provider_name: str = "openai-compatible",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.client = client
        self.provider_name = provider_name
        self.model_name = model
        self.prompt_version = PROMPT_VERSION

    def analyze(
        self,
        events: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        sanitized_events = public_events(events)
        headers = {"Content-Type": "application/json"}
        if self.api_key_env is not None:
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"events": sanitized_events},
                        ensure_ascii=True,
                        separators=(",", ":"),
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "risk_actions",
                    "strict": True,
                    "schema": RISK_RESPONSE_SCHEMA,
                },
            },
        }
        if self.client is not None:
            response = self._post(self.client, headers, payload)
        else:
            with httpx.Client() as client:
                response = self._post(client, headers, payload)
        return self._parse_actions(response)

    def _post(
        self,
        client: httpx.Client,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> httpx.Response:
        attempts = 2 if self.api_key_env is not None else 1
        for attempt in range(attempts):
            try:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
            except httpx.HTTPError:
                if attempt + 1 == attempts:
                    raise
            else:
                return response
        raise RuntimeError("unreachable provider retry state")

    @staticmethod
    def _parse_actions(response: httpx.Response) -> list[dict[str, object]]:
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("invalid chat completion envelope") from exc
        if not isinstance(content, str):
            raise TypeError("chat completion content must be JSON text")
        parsed = json.loads(content)
        if (
            not isinstance(parsed, dict)
            or set(parsed) != {"actions"}
            or not isinstance(parsed["actions"], list)
        ):
            raise ValueError("chat completion must contain only an actions list")
        return parsed["actions"]


def public_events(
    events: list[dict[str, object]],
) -> list[dict[str, object]]:
    if type(events) is not list:
        raise TypeError("events must be a list")
    sanitized: list[dict[str, object]] = []
    for event in events:
        if type(event) is not dict:
            raise TypeError("each event must be an object")
        sanitized_event: dict[str, object] = {}
        for field in PUBLIC_EVENT_FIELDS:
            if field not in event:
                continue
            value = event[field]
            if field == "symbols":
                sanitized_event[field] = _public_symbols(value)
            elif field == "url":
                sanitized_event[field] = _public_url(value)
            else:
                sanitized_event[field] = _public_text(field, value)
        sanitized.append(sanitized_event)
    return sanitized


def _public_text(field: str, value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a plain string")
    if not value or len(value) > MAX_PUBLIC_EVENT_TEXT_LENGTH:
        raise ValueError(f"{field} must be a non-empty bounded string")
    return value


def _public_symbols(value: object) -> list[str]:
    if type(value) is not list:
        raise TypeError("symbols must be a list")
    if len(value) > MAX_PUBLIC_EVENT_SYMBOLS:
        raise ValueError("symbols exceeds the maximum item count")
    symbols: list[str] = []
    for symbol in value:
        if type(symbol) is not str:
            raise TypeError("symbols must contain only plain strings")
        if not symbol or len(symbol) > MAX_PUBLIC_EVENT_SYMBOL_LENGTH:
            raise ValueError("symbol must be a non-empty bounded string")
        symbols.append(symbol)
    return symbols


def _public_url(value: object) -> str:
    url = _public_text("url", value)
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise ValueError("url must be a valid HTTP URL") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("url must use HTTP or HTTPS")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("url must not include userinfo")
    if _has_sensitive_url_component(parsed.query) or _has_sensitive_url_component(parsed.fragment):
        raise ValueError("url must not include credentials")
    return url


def _has_sensitive_url_component(component: str) -> bool:
    for pair in component.split("&"):
        name, separator, value = pair.partition("=")
        if _contains_sensitive_term(name) or (bool(separator) and _contains_sensitive_term(value)):
            return True
    return False


def _contains_sensitive_term(value: str) -> bool:
    decoded = unquote_plus(value).casefold()
    return any(term in decoded for term in SENSITIVE_URL_TERMS)


class DeepSeekReviewProvider:
    def __init__(
        self,
        flash: ModelProvider,
        reviewer: ModelProvider,
    ) -> None:
        self.flash = flash
        self.reviewer = reviewer
        self.provider_name = "deepseek"
        self.model_name = "|".join(
            (
                str(getattr(flash, "model_name", "unknown-model")),
                str(getattr(reviewer, "model_name", "unknown-model")),
            )
        )
        self.prompt_version = PROMPT_VERSION
        self._attempts: tuple[ProviderAttempt, ...] = ()

    def attempt_trace(self) -> tuple[ProviderAttempt, ...]:
        return self._attempts

    def analyze(
        self,
        events: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        attempts: list[ProviderAttempt] = []
        try:
            actions = self.flash.analyze(events)
        except Exception as exc:
            attempts.append(_provider_error_attempt(self.flash, type(exc).__name__))
            self._attempts = tuple(attempts)
            raise
        attempts.append(_provider_response_attempt(self.flash, actions))
        if self._is_major(events) or self._has_low_confidence(actions):
            try:
                reviewed = self.reviewer.analyze(events)
            except Exception as exc:
                attempts.append(_provider_error_attempt(self.reviewer, type(exc).__name__))
                self._attempts = tuple(attempts)
                raise
            attempts.append(_provider_response_attempt(self.reviewer, reviewed))
            self._attempts = tuple(attempts)
            return reviewed
        self._attempts = tuple(attempts)
        return actions

    @staticmethod
    def _is_major(events: list[dict[str, object]]) -> bool:
        text_parts: list[str] = []
        for event in events:
            if not isinstance(event, dict):
                continue
            for field in PUBLIC_EVENT_FIELDS:
                value = event.get(field)
                if isinstance(value, str):
                    text_parts.append(value)
                elif isinstance(value, (list, tuple)):
                    text_parts.extend(item for item in value if isinstance(item, str))
        text = " ".join(text_parts).casefold()
        return any(keyword in text for keyword in MAJOR_EVENT_KEYWORDS)

    @staticmethod
    def _has_low_confidence(actions: object) -> bool:
        if not isinstance(actions, list):
            return False
        for action in actions:
            if not isinstance(action, dict):
                continue
            confidence = action.get("confidence")
            if isinstance(confidence, bool):
                continue
            try:
                if float(confidence) < 0.7:
                    return True
            except (TypeError, ValueError):
                continue
        return False


def _provider_response_attempt(
    provider: ModelProvider,
    response: object,
) -> ProviderAttempt:
    status = "success"
    reason = "provider_success"
    error = ""
    if not isinstance(response, list):
        status = "invalid"
        reason = "response_not_list"
        error = "TypeError"
    else:
        try:
            for item in response:
                RiskAction.model_validate(item)
        except Exception as exc:
            status = "invalid"
            reason = "schema_validation_failed"
            error = type(exc).__name__
    return ProviderAttempt(
        provider=_provider_metadata(provider, "provider_name", "unknown-provider"),
        model=_provider_metadata(provider, "model_name", "unknown-model"),
        status=status,
        reason=reason,
        error=error,
        prompt_version=_provider_metadata(
            provider,
            "prompt_version",
            "unknown-prompt-version",
        ),
    )


def _provider_error_attempt(
    provider: ModelProvider,
    error: str,
) -> ProviderAttempt:
    return ProviderAttempt(
        provider=_provider_metadata(provider, "provider_name", "unknown-provider"),
        model=_provider_metadata(provider, "model_name", "unknown-model"),
        status="error",
        reason="provider_error",
        error=error,
        prompt_version=_provider_metadata(
            provider,
            "prompt_version",
            "unknown-prompt-version",
        ),
    )


def _provider_metadata(provider: ModelProvider, field: str, fallback: str) -> str:
    value = getattr(provider, field, None)
    return value if isinstance(value, str) and value else fallback


def create_providers(
    config: ModelConfig,
    *,
    environment: str = "production",
    client: httpx.Client | None = None,
) -> list[ModelProvider]:
    if config.mode == "off":
        return []

    local = OpenAICompatibleProvider(
        base_url=config.local_base_url,
        api_key_env=None,
        model=config.local_model,
        timeout_seconds=config.timeout_seconds,
        client=client,
        provider_name="local",
    )
    if config.mode == "local":
        return [local]

    if config.cloud_provider == "qwen":
        return [_qwen_provider(config, client), local]
    if config.cloud_provider == "openai":
        if environment != "research":
            return [local]
        return [
            OpenAICompatibleProvider(
                base_url=config.openai_base_url,
                api_key_env="OPENAI_API_KEY",
                model=OPENAI_RESEARCH_MODEL,
                timeout_seconds=config.timeout_seconds,
                client=client,
                provider_name="openai",
            ),
            local,
        ]

    flash = OpenAICompatibleProvider(
        base_url=config.deepseek_base_url,
        api_key_env="DEEPSEEK_API_KEY",
        model=config.deepseek_fast_model,
        timeout_seconds=config.timeout_seconds,
        client=client,
        provider_name="deepseek",
    )
    reviewer = OpenAICompatibleProvider(
        base_url=config.deepseek_base_url,
        api_key_env="DEEPSEEK_API_KEY",
        model=config.deepseek_review_model,
        timeout_seconds=config.timeout_seconds,
        client=client,
        provider_name="deepseek",
    )
    return [
        DeepSeekReviewProvider(flash, reviewer),
        _qwen_provider(config, client),
        local,
    ]


def _qwen_provider(
    config: ModelConfig,
    client: httpx.Client | None,
) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url=config.qwen_base_url,
        api_key_env="DASHSCOPE_API_KEY",
        model=config.qwen_model,
        timeout_seconds=config.timeout_seconds,
        client=client,
        provider_name="qwen",
    )
