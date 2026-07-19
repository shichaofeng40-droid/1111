# Task 7 Report

## TDD Record

All six review rounds were implemented test-first. Failing regressions were
observed before production changes for bankruptcy and intrabar adverse equity,
held-position missing prices, rejected flat-candidate orders, next-open exits
after universe removal, future events, result accounting ledgers, external
snapshot causality, the rolling liquidity window, `block_new`, model failures
and invalid responses, malformed Mapping input, mixed long/short intrabar
equity, and empty market data.

The third-round RED run additionally proved that a long position increased from
about `9.998` to `18.995` units after a down gap despite `block_new`; incomplete,
expired, wrong-direction, and unknown-symbol actions were applied; provider
failures had no trace; raw action text exposed symbol/action values; accepted
events reused the caller object; and a `pd.Timestamp` event never reached the
real HTTP provider.

The fourth-round RED run proved that risk actions disappeared after their event
hour, gap protection therefore failed on the next following hour, real service
filtering hid expired/unknown/wrong-direction actions from the outer audit,
DeepSeek exposed only a composite wrapper model, and memory/disk cache hits lost
the provider, model, and prompt version that produced the result.

The fifth-round RED run proved that same-symbol actions were folded by
`valid_until` before audit, invalid new actions replaced safe active actions,
all returned actions inherited one trace row's provenance, and DeepSeek marked
Flash/reviewer responses successful before validating the complete
`RiskAction` schema. A separate RED case showed duplicate actions accumulating
in active replay.

The final-round RED run proved that the active gate reused legacy
`neutral`-anywhere behavior, allowing a non-candidate neutral action to replace
an older safe block. It also proved that two returned actions with the same
`ActionKey` inherited one mapping entry even when the new batch and old active
action came from different models.

## Implemented

- Next-open execution preserves adverse slippage, fees, and funding semantics.
- Non-positive equity at the open, after execution, at the visible intrabar
  adverse extreme, at the close, or after funding deterministically writes the
  account to zero, clears positions, records the reason, and stops all trading.
- Missing required prices for a held position terminate conservatively instead
  of using stale marks. Missing prices for flat candidates reject only that
  order, are audited, and are never carried forward.
- `BacktestResult` records equity, cash, quantities, actual weights, decision
  target weights, trades, funding, rejected orders, event audit, model actions,
  model audit, account events, and terminal state.
- External universe snapshots must be timezone-aware and no later than the
  first backtest timestamp. They initialize only the first state; later Monday
  00:00 UTC rebuilds still use strictly completed bars with
  `history_end < as_of`.
- Listing age uses all strictly visible history. Median volume, p10 volume, and
  missing rate use only the prior 30 complete UTC days; incomplete samples fail
  conservatively.
- `block_new` blocks a flat entry and caps an existing same-direction position
  at its current exposure while still allowing reductions and exits. Its
  `no_increase_symbols` constraint is queued with the close decision and
  enforced again at the next open, so gaps cannot increase absolute quantity
  or reverse a position.
- Mapping and list event inputs share `published_at <= as_of` validation.
  Invalid, naive, out-of-range, off-index, non-list batch, and future inputs are
  rejected with deterministic audit timestamps and reasons.
- Every provider attempt records the actual provider/model, fixed status and
  reason, and exception type without exception messages. Fallback success
  retains prior failures and the final provider; memory and disk cache hits
  produce explicit cache traces. The outer audit consumes this trace without
  adding a duplicate `validated_empty` row.
- Schema-valid risk actions remain active at every decision timestamp while
  `valid_until > as_of`, including hours with no new events. Active replay never
  calls a provider; an action is exposed once at expiry so the outer audit
  records `action_expired`, then only that action is removed.
- Same-symbol batch actions reach outer validation without pre-audit folding.
  Each item receives its own validated/rejected audit row. Effective conflicts
  resolve conservatively as `block_new`, matching-side reduction, then
  `neutral`; duplicate actions are deterministic and active replay retains the
  longest-valid duplicate.
- Active state can hold several actions for one symbol. A new event batch
  replaces a symbol's prior set only when it contains a currently policy-valid
  action. Expired, wrong-direction, and unknown-symbol actions remain visible
  for that decision's audit but cannot enter active state or remove an older
  safe action. The active-specific gate also requires `neutral` to reference a
  current long/short candidate; public `evaluate()` keeps its legacy behavior.
- `evaluate()` retains its candidate-filtered Task 6 contract.
  `evaluate_for_audit()` returns complete schema-valid provider, memory-cache,
  disk-cache, and active results so the backtest alone audits expiry, unknown
  symbols, and direction mismatches.
- DeepSeek Flash and reviewer calls each emit their own safe trace. Routine
  events record only Flash; major or low-confidence events retain Flash followed
  by reviewer, and reviewer failure retains both before fallback. Cache records
  persist the actual result provider/model/prompt version and mark memory versus
  disk only in the cache-hit reason.
- Flash and reviewer outputs pass full `RiskAction` list/schema validation
  before their trace can say `success`. Invalid internal traces retain the
  precise submodel and fixed reason through fallback without raw output or
  exception messages.
- Every returned action has a safe
  `(symbol, action, valid_until) -> ModelProvenance` mapping. Validated and
  rejected outer audit rows use that action's provider/model/prompt across new
  batches, active replay, and memory/disk cache; custom services without the
  mapping retain deterministic fallback metadata.
- The service additionally exposes a safe provenance sequence aligned with the
  current returned action order. Outer audit prefers this occurrence source, so
  identical `ActionKey` values from a new batch and old active state retain
  separate provider/model/prompt attribution.
- New cache records use strict provenance fields. Legacy three-field JSONL
  records remain readable with explicit unknown provenance, while unexpected
  top-level or nested fields are rejected.
- Every service result is revalidated through the full `RiskAction` schema at
  the outer boundary. Expired, missing-field, unknown-symbol, and
  wrong-direction actions are audited but never applied.
- Raw action audit stores only item type, field presence, length, and SHA-256
  fingerprints. It never stores raw symbol/action text, event secrets, API
  keys, or exception messages.
- Accepted events are copied and their `published_at` value is normalized to a
  UTC ISO 8601 string. The caller's input is unchanged and both list/Mapping
  paths remain causal.
- `backtest.py` is a thin hourly loop. Execution/accounting, universe
  scheduling, event scheduling, position decisions, and model audit/hash logic
  live in focused modules. Action validation/fingerprinting and provider trace
  types/normalization are separate from model invocation audit; `decision.py`
  remains 226 lines.
- Tests use deterministic local fixtures with no network access or randomness.

## Verification

- `.venv/bin/python -m pytest -q tests/test_model_filter.py tests/test_backtest.py tests/test_backtest_universe.py`
  - `159 passed in 63.81s`
- `.venv/bin/python -m pytest -q`
  - `260 passed in 107.59s`
- `.venv/bin/python -m ruff check src tests`
  - `All checks passed!`
- `.venv/bin/python -m ruff format --check` on all final-round changed Python
  files
  - `4 files already formatted`
- `git diff --check`
  - no whitespace errors

## Files

- `src/crypto_mr/backtest.py`
- `src/crypto_mr/backtest_universe.py`
- `src/crypto_mr/decision.py`
- `src/crypto_mr/event_schedule.py`
- `src/crypto_mr/execution.py`
- `src/crypto_mr/model_action_validation.py`
- `src/crypto_mr/model_audit.py`
- `src/crypto_mr/model_filter/active_actions.py`
- `src/crypto_mr/model_filter/audit.py`
- `src/crypto_mr/model_filter/cache.py`
- `src/crypto_mr/model_filter/evaluation.py`
- `src/crypto_mr/model_filter/provider_evaluation.py`
- `src/crypto_mr/model_filter/providers.py`
- `src/crypto_mr/model_filter/service.py`
- `src/crypto_mr/types.py`
- `tests/test_backtest.py`
- `tests/test_backtest_universe.py`
- `tests/test_model_filter.py`

## Boundaries

- Bankruptcy is intentionally a conservative write-off rule, not a maintenance
  margin or exchange liquidation-price simulator.
- Unverifiable held-position prices are never guessed or marked from stale data.
- Model output remains risk-reducing only and cannot create or increase
  exposure through `block_new`.
- The implementation contains no private exchange API or live-order path.
