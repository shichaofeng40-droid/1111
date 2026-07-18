from dataclasses import dataclass
from datetime import datetime

from crypto_mr.model_filter.audit import ProviderAttempt
from crypto_mr.model_filter.evaluation import ActiveRiskAction, ModelProvenance
from crypto_mr.model_filter.schema import RiskAction


ActionKey = tuple[str, str, str]


@dataclass(frozen=True)
class ActiveActionResult:
    actions: tuple[RiskAction, ...]
    attempts: tuple[ProviderAttempt, ...]


class ActiveActionBook:
    def __init__(self) -> None:
        self._actions: dict[str, ActiveRiskAction] = {}
        self._reported_expiries: set[ActionKey] = set()

    def update(
        self,
        actions: tuple[RiskAction, ...],
        provenance: ModelProvenance,
        as_of: datetime,
    ) -> None:
        for action in actions:
            self._actions.pop(action.symbol, None)
            key = action_key(action)
            self._reported_expiries.discard(key)
            if action.valid_until > as_of:
                self._actions[action.symbol] = ActiveRiskAction(action, provenance)
            else:
                self._reported_expiries.add(key)

    def evaluate(
        self,
        as_of: datetime,
        *,
        exclude_keys: set[ActionKey] | None = None,
    ) -> ActiveActionResult:
        excluded = exclude_keys or set()
        actions: list[RiskAction] = []
        attempts: list[ProviderAttempt] = []
        expired_symbols: list[str] = []
        for symbol, active in sorted(self._actions.items()):
            action = active.action
            key = action_key(action)
            expired = action.valid_until <= as_of
            if expired and key in self._reported_expiries:
                expired_symbols.append(symbol)
                continue
            actions.append(action)
            if key not in excluded:
                attempts.append(_active_attempt(active, expired))
            if expired:
                self._reported_expiries.add(key)
                expired_symbols.append(symbol)

        for symbol in expired_symbols:
            self._actions.pop(symbol, None)
        return ActiveActionResult(tuple(actions), tuple(attempts))


def latest_actions_by_symbol(
    actions: tuple[RiskAction, ...],
) -> tuple[RiskAction, ...]:
    selected: dict[str, tuple[int, RiskAction]] = {}
    for index, action in enumerate(actions):
        current = selected.get(action.symbol)
        if current is None or (action.valid_until, index) >= (
            current[1].valid_until,
            current[0],
        ):
            selected[action.symbol] = (index, action)
    return tuple(action for _, action in sorted(selected.values()))


def deduplicated_actions(actions: tuple[RiskAction, ...]) -> list[RiskAction]:
    seen: set[ActionKey] = set()
    result: list[RiskAction] = []
    for action in actions:
        key = action_key(action)
        if key in seen:
            continue
        seen.add(key)
        result.append(action)
    return result


def action_key(action: RiskAction) -> ActionKey:
    return (action.symbol, action.action, action.valid_until.isoformat())


def _active_attempt(active: ActiveRiskAction, expired: bool) -> ProviderAttempt:
    return ProviderAttempt(
        provider=active.provenance.provider,
        model=active.provenance.model,
        status="active",
        reason="active_action_expired" if expired else "active_action_replay",
        prompt_version=active.provenance.prompt_version,
    )
