from dataclasses import dataclass
from datetime import datetime

from crypto_mr.model_filter.audit import ProviderAttempt
from crypto_mr.model_filter.evaluation import (
    ActionKey,
    ActiveRiskAction,
    ModelProvenance,
    action_key,
)
from crypto_mr.model_filter.schema import RiskAction


@dataclass(frozen=True)
class ActiveActionResult:
    actions: tuple[RiskAction, ...]
    attempts: tuple[ProviderAttempt, ...]
    provenance: tuple[tuple[ActionKey, ModelProvenance], ...]


class ActiveActionBook:
    def __init__(self) -> None:
        self._actions: dict[str, dict[ActionKey, ActiveRiskAction]] = {}
        self._reported_expiries: set[ActionKey] = set()

    def replace_valid_batch(
        self,
        actions: tuple[ActiveRiskAction, ...],
    ) -> None:
        selected: dict[str, dict[str, ActiveRiskAction]] = {}
        for active in actions:
            symbol_actions = selected.setdefault(active.action.symbol, {})
            current = symbol_actions.get(active.action.action)
            if current is None or active.action.valid_until >= current.action.valid_until:
                symbol_actions[active.action.action] = active
        replacements = {
            symbol: {action_key(active.action): active for active in symbol_actions.values()}
            for symbol, symbol_actions in selected.items()
        }
        for symbol, replacement in replacements.items():
            for key in replacement:
                self._reported_expiries.discard(key)
            self._actions[symbol] = replacement

    def evaluate(
        self,
        as_of: datetime,
        *,
        exclude_keys: set[ActionKey] | None = None,
    ) -> ActiveActionResult:
        excluded = exclude_keys or set()
        actions: list[RiskAction] = []
        attempts: list[ProviderAttempt] = []
        provenance: list[tuple[ActionKey, ModelProvenance]] = []
        expired: list[tuple[str, ActionKey]] = []
        for symbol, symbol_actions in sorted(self._actions.items()):
            for key, active in symbol_actions.items():
                action = active.action
                is_expired = action.valid_until <= as_of
                if is_expired and key in self._reported_expiries:
                    expired.append((symbol, key))
                    continue
                if key in excluded:
                    continue
                actions.append(action)
                provenance.append((key, active.provenance))
                attempts.append(_active_attempt(active, is_expired))
                if is_expired:
                    self._reported_expiries.add(key)
                    expired.append((symbol, key))

        for symbol, key in expired:
            symbol_actions = self._actions.get(symbol)
            if symbol_actions is None:
                continue
            symbol_actions.pop(key, None)
            if not symbol_actions:
                self._actions.pop(symbol, None)
        return ActiveActionResult(
            tuple(actions),
            tuple(attempts),
            tuple(provenance),
        )


def _active_attempt(active: ActiveRiskAction, expired: bool) -> ProviderAttempt:
    return ProviderAttempt(
        provider=active.provenance.provider,
        model=active.provenance.model,
        status="active",
        reason="active_action_expired" if expired else "active_action_replay",
        prompt_version=active.provenance.prompt_version,
    )
