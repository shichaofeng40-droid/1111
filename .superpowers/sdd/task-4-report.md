# Task 4 Report

Implemented `crypto_mr.signals` with market-factor residual z-scores, trend
scaling, and BTC/ETH aligned-extreme market stress scaling.

The implementation uses only trailing rolling windows. Invalid prices, missing
reference returns, zero market-factor variance, and zero z-score scale produce
conservative `NaN` signal values.

Verification completed with Python 3.12:

- `python -m pytest tests/test_signals.py -v`: 6 passed
- `python -m pytest`: 57 passed
- `ruff check .`: passed
- `git diff --check`: passed

## Fix Record

TDD baseline, using Python 3.12, recorded the targeted failures after adding
the regression tests: `tests/test_signals.py` had 8 passing tests and 2
failures. The failures showed that an incomplete trend window and incomplete
BTC/ETH stress window were both emitted as `1.0`.

The fix makes trend scaling require valid current prices plus complete fast MA,
slow MA, 24-hour return, and 72-hour volatility inputs for each symbol. Both
long and short scales now emit `NaN` when any required input is missing,
non-positive, or lacks enough history. Market stress now emits `NaN` when BTC
or ETH is unavailable or either required window is invalid; it emits `0.5`
only for aligned extremes and `1.0` only for complete non-extreme data.

Added coverage includes a deterministic non-constant market-factor beta and
residual value, invalid-input propagation for trend and stress, complete
non-extreme stress, and future-data invariance for factor, residual z-score,
trend, and stress.

Fix verification completed with Python 3.12:

- `python -m pytest tests/test_signals.py -v`: 11 passed
- `python -m pytest`: 62 passed
- `ruff check .`: passed
- `git diff --check`: passed

## Infinite Close Fix

The TDD baseline added an `np.inf` close regression covering market factor,
residual z-score, trend scaling, and market stress. It recorded 11 passing
tests and 1 expected failure: the affected market factor was emitted as
positive infinity instead of conservative `NaN`.

`_valid_close` now accepts only finite, positive prices. All four signal paths
reuse this shared validation, so an infinite close produces `NaN` at every
affected signal output.

Verification completed with Python 3.12:

- `python -m pytest tests/test_signals.py -v`: 12 passed
- `python -m pytest`: 63 passed
- `ruff check .`: passed
- `git diff --check`: passed
