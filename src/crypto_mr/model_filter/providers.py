import json
import os
from typing import Protocol

import httpx

from crypto_mr.config import ModelConfig
from crypto_mr.model_filter.schema import RiskAction


PUBLIC_EVENT_FIELDS = (
    "headline",
    "summary",
    "source",
    "published_at",
    "symbols",
    "url",
)
SYSTEM_PROMPT = (
    "Classify only the supplied public events as risk reductions for existing "
    "strategy candidates. Never create, increase, or reverse a position. "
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
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.client = client

    def analyze(
        self,
        events: list[dict[str, object]],
    ) -> list[dict[str, object]]:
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
                        {"events": public_events(events)},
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
    if not isinstance(events, list):
        raise TypeError("events must be a list")
    sanitized = []
    for event in events:
        if not isinstance(event, dict):
            raise TypeError("each event must be an object")
        sanitized.append(
            {field: event[field] for field in PUBLIC_EVENT_FIELDS if field in event}
        )
    return sanitized


class DeepSeekReviewProvider:
    def __init__(
        self,
        flash: ModelProvider,
        reviewer: ModelProvider,
    ) -> None:
        self.flash = flash
        self.reviewer = reviewer

    def analyze(
        self,
        events: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        actions = self.flash.analyze(events)
        if self._is_major(events) or self._has_low_confidence(actions):
            return self.reviewer.analyze(events)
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
            ),
            local,
        ]

    flash = OpenAICompatibleProvider(
        base_url=config.deepseek_base_url,
        api_key_env="DEEPSEEK_API_KEY",
        model=config.deepseek_fast_model,
        timeout_seconds=config.timeout_seconds,
        client=client,
    )
    reviewer = OpenAICompatibleProvider(
        base_url=config.deepseek_base_url,
        api_key_env="DEEPSEEK_API_KEY",
        model=config.deepseek_review_model,
        timeout_seconds=config.timeout_seconds,
        client=client,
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
    )
