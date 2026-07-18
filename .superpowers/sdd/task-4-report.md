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
