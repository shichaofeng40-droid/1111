# Task 3 Report: Reference and Trading Universes

## Scope

Implemented the Task 3 universe module without touching `sources/`, signals, or portfolio code.

Files:

- `src/crypto_mr/universe.py`
- `tests/test_universe.py`

## TDD Record

RED:

```text
.venv/bin/python -m pytest tests/test_universe.py -v
ModuleNotFoundError: No module named 'crypto_mr.universe'
```

Additional RED coverage for conservative variance-ratio handling:

```text
.venv/bin/python -m pytest tests/test_universe.py::test_variance_ratio_rejects_nan_and_zero_variance -v
1 failed: expected NaN for a series containing NaN; received 1.0
```

GREEN:

```text
.venv/bin/python -m pytest tests/test_universe.py -v
8 passed

.venv/bin/python -m ruff check src/crypto_mr/universe.py tests/test_universe.py
All checks passed!
```

Final verification:

```text
.venv/bin/python -m pytest -q
46 passed in 6.67s

.venv/bin/python -m ruff check .
All checks passed!

git diff --check
exit 0
```

## Commit

- Implementation and tests: `3c57bfdeb325b47515a10be181aa3229448859f8` (`feat: add dynamic trading universe`)

## Notes

- Reference selection requires finite, past-visible listing and 30-day liquidity-quality statistics, then takes at most 15 symbols by median daily quote volume.
- Candidate diagnostics reject short history, NaN/non-finite values, and zero variance. Trade selection applies the same configured admission rule to all core, conditional, and experimental symbols.
- No per-symbol parameters or special treatment were added. No outstanding concerns.

## Critical Review Fixes

TDD RED:

```text
.venv/bin/python -m pytest tests/test_universe.py -v
13 collected: 6 failed, 7 passed

Failures confirmed the missing as_of/liquidity/config API and the external
eligible=True fallback.
```

Implemented:

- `compute_candidate_diagnostics` now requires `as_of`, candidate liquidity statistics, and `UniverseConfig`; returns are converted to a UTC index, truncated at `as_of`, and only then limited to the trailing 30/60-day windows.
- Candidate liquidity and quality use the same configured listing, median volume, p10 volume, and missing-rate boundaries as reference selection. Median quote volume is retained for conditional ranking.
- Eligibility is always recomputed from finite diagnostics, `liquid`, `data_ok`, and configured thresholds. Missing columns, NaN values, and external `eligible` values cannot grant admission.
- The market factor is the cross-sectional median with `skipna=False`, so any missing reference return conservatively invalidates diagnostics.
- VR and reverting-window thresholds are configuration-driven. Core, conditional, and experimental precedence, the seven-symbol cap, and both stop-open boundaries remain enforced.

GREEN and final verification:

```text
.venv/bin/python -m pytest tests/test_universe.py -v
13 passed

.venv/bin/python -m pytest -q
51 passed in 11.48s

.venv/bin/python -m ruff check .
All checks passed!

git diff --check
exit 0
```
