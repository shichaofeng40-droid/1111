# Task 7 Report

## TDD Record

The repair began with regression tests for all review findings. The first run
failed on the strict weekly timestamp, missing audit fields, silent invalid
prices, mapping-event lookahead, and missing bankruptcy state. Separate tests
then reproduced held-position missing opens and next-open exits after universe
removal. Production code was changed only after those failures were observed.

## Implemented

- Next-open execution with adverse slippage and explicit fees.
- Cash, quantity, target-weight, actual-weight, trade, funding, rejected-order,
  event, model-action, account-event, equity, and universe audit ledgers.
- Funding only on non-missing settlement timestamps.
- Strict close-to-next-open target queue with no same-bar execution.
- Weekly universe reconstruction uses only K-lines with `open_time < as_of`.
- Existing-position exit handling when symbols leave the universe.
- Mapping and list events use the same timezone-aware `published_at <= as_of`
  validation; rejected events are recorded and never reach the model.
- Invalid opens for flat candidates are rejected without carrying orders
  forward. Missing required prices for held positions terminate conservatively.
- Non-positive equity at the open, after execution, at the visible intrabar
  adverse extreme, at the close, or after funding writes the account to zero,
  clears all positions, records a reason, and prevents later revival.
- Optional event-risk responses are recorded deterministically and cannot
  bypass the core portfolio risk reduction rules.
- Execution/accounting, universe scheduling, and decision/model routing were
  split into focused modules; `backtest.py` retains the hourly orchestration.
- Deterministic market fixtures with no network access or randomness.

## Verification

- `.venv/bin/python -m pytest tests/test_backtest.py -q`
  - `26 passed in 133.74s`
- `.venv/bin/python -m pytest -q`
  - `194 passed in 285.61s` after the final behavior fix
- `.venv/bin/ruff check src tests`
  - `All checks passed!`
- `.venv/bin/ruff format --check` on all Task 7 changed Python files
  - `6 files already formatted`

## Files

- `src/crypto_mr/backtest.py`
- `src/crypto_mr/backtest_universe.py`
- `src/crypto_mr/decision.py`
- `src/crypto_mr/execution.py`
- `src/crypto_mr/types.py`
- `tests/test_backtest.py`

## Boundaries

- Bankruptcy is intentionally a deterministic conservative write-off, not a
  full exchange maintenance-margin or liquidation-price simulator.
- A held position with an unverifiable required price is not marked from stale
  data and is not assigned a guessed fill.
- The implementation contains no private exchange API or live-order path.
