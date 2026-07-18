# Task 5 Report

Implemented `crypto_mr.portfolio` with position-intent lifecycle handling,
two-sided candidate selection, inverse-volatility sizing, funding and trend
reductions, jump blocking, and market-neutral risk caps.

The portfolio builder selects at most three candidates per side before applying
filters, requires at least two surviving candidates on both sides, caps each
symbol at 15%, honors gross and net exposure limits, and only shrinks the
larger side during neutralization. The DOGE/1000PEPE same-direction cluster is
scaled down to its configured 15% limit.

Position intents exit at the configured 0.3 z-score boundary, after 48 hours,
or when a symbol leaves the active universe. New positions require
`allow_new_entries=True`. Event actions can leave a weight unchanged, reduce a
matching side by 50%, or block it; they cannot increase or reverse exposure.
Invalid, missing, non-positive, NaN, and infinite numeric inputs are rejected
conservatively.

No model network, backtest, per-symbol parameters, or `sources/` changes were
introduced.

## TDD Record

Python 3.12.13 from the existing `.venv` was used throughout.

The first RED run added candidate-order and funding-boundary tests:

- `.venv/bin/python -m pytest tests/test_portfolio.py -v`
- Result: 13 passed, 2 failed as expected.
- Failures proved that filtered top-three candidates were incorrectly
  backfilled and that funding equal to the reduction threshold was reduced
  prematurely.

After the minimal fix, the same command passed all 15 tests.

The second RED run added inverse-volatility overflow coverage:

- `.venv/bin/python -m pytest
  tests/test_portfolio.py::test_rejects_candidate_when_inverse_volatility_is_not_finite
  -v`
- Result: 1 failed as expected because an overflowing inverse volatility
  invalidated the entire side instead of only the affected candidate.

After validating the reciprocal before sizing, the focused test passed.

## Final Verification

- `.venv/bin/python -m pytest tests/test_portfolio.py -q`: 17 passed
- `.venv/bin/python -m pytest -q`: 80 passed
- `.venv/bin/python -m ruff check .`: passed
- `.venv/bin/python -m ruff format --check src/crypto_mr/portfolio.py
  tests/test_portfolio.py`: 2 files already formatted
- `git diff --cached --check`: passed for the implementation and tests

A repository-wide format check also identified six pre-existing Task 2-4 files
that Ruff would reformat. They were left unchanged because they are outside
Task 5; the repository-wide Ruff lint check still passes.

## Repair Record

`apply_event_actions` now runs a second net-exposure guard after every event
pass. It defaults to `0.10` and accepts an explicit `max_net_exposure` value.
The guard only shrinks the heavier side, preserves signs, and never increases
the absolute value of a remaining weight.

Event action parsing now ignores `pd.NA`, `None`, numbers, unknown commands,
and absent or unknown symbols without raising. Duplicate weight indexes or any
NaN/infinite weight conservatively return an all-zero series. Funding coverage
now explicitly proves the fixed strict boundaries for positive-rate longs and
negative-rate shorts: 2 bps is unchanged, (2, 5] bps is halved, and values
above 5 bps are blocked.

### Repair TDD Record

Python 3.12.13 from `.venv` was used. The RED run of
`.venv/bin/python -m pytest tests/test_portfolio.py -v` exposed the missing
post-action net cap and the ambiguous truth-value failure caused by `pd.NA`
action values. The GREEN run after the minimal portfolio-only fix passed all
35 portfolio tests.

### Repair Final Verification

- `.venv/bin/python -m pytest tests/test_portfolio.py -q`: 35 passed
- `.venv/bin/python -m pytest -q`: 98 passed
- `.venv/bin/python -m ruff check .`: passed
- `.venv/bin/python -m ruff format --check src/crypto_mr/portfolio.py
  tests/test_portfolio.py`: passed
- `git diff --check`: passed

## Duplicate-Index Early-Return Repair

`apply_event_actions` now detects duplicate weight indexes before validating or
processing any action. It returns an all-zero Series whose index keeps only the
first occurrence of each symbol in original order. This prevents
`reduce_long`, `reduce_short`, and `block_new` from reading ambiguous duplicate
labels.

### Duplicate-Index TDD Record

The RED run used:

- `.venv/bin/python -m pytest
  tests/test_portfolio.py::test_event_actions_return_deduplicated_zero_before_processing_actions
  -v`
- Result: 3 failed as expected. Both reduction actions raised pandas'
  ambiguous truth-value error, while blocking returned three rows instead of
  the required two-row deduplicated Series.

After adding the entry-point early return, the same focused run passed all
three action variants.

### Duplicate-Index Final Verification

- `.venv/bin/python -m pytest tests/test_portfolio.py -q`: 38 passed
- `.venv/bin/python -m pytest -q`: 101 passed
- `.venv/bin/python -m ruff check .`: passed
- `.venv/bin/python -m ruff format --check src/crypto_mr/portfolio.py
  tests/test_portfolio.py`: passed
- `git diff --check`: passed
