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
