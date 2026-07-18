# Task 8 Report

## Review Fix TDD Record

The four Important review findings were reproduced with failing tests before
production changes:

- a bankruptcy before validation produced an all-zero report window and zero
  Sharpe, while a validation bankruptcy was not explicitly disqualified;
- redrawing random symbols at every rebalance created much more turnover than
  the primary target path;
- walk-forward splitting silently sorted and deduplicated timestamps and did
  not validate all market-frame indexes before running candidates;
- the two ablations used separate simplified target plans instead of the main
  strategy's universe, holding, risk, and execution path.

Focused RED tests covered pre-window bankruptcy, in-window bankruptcy, normal
negative returns, candidate audit reasons, a fixed-price turnover
counterexample, duplicate/non-monotonic/misaligned indexes, trend cross exits,
and monkeypatched signal-path assertions for both ablations.

## Implemented

### Bankruptcy Semantics

- `slice_backtest_result` retains `original_initial_equity`, records
  `pre_window_bankruptcy`, and carries bankruptcy into a report whenever its
  termination timestamp is at or before the report end.
- A bankrupt report is explicitly a total loss:
  `annual_return=-1`, `max_drawdown=-1`, and finite deterministic negative
  Sharpe/Sortino. JSON output still contains no NaN or infinity.
- Walk-forward candidates bankrupt by `validation_end` receive the finite
  minimum selection score, `disqualified=true`, and
  `bankrupt_before_validation_end`. They cannot win against a surviving
  candidate, including one with negative Sharpe. All-candidate bankruptcy is
  an explicit error.

### Random Same-Turnover Baseline

- Seed `20260717` creates one fixed symbol permutation for the entire run.
- Every scheduled primary target vector is permuted without changing its net
  exposure, gross exposure, per-symbol values, or hourly target L1 change.
- No random target may exceed configured gross or symbol limits.
- Metadata records the seed, permutation, primary turnover, random turnover,
  and their ratio. A fixed-price replay is within 5% realized-turnover error
  and deterministic reruns reproduce targets and equity exactly.

### Timestamp Validation

- `make_walk_forward_splits` now rejects duplicate and non-monotonic indexes;
  it no longer sorts or deduplicates input.
- `run_walk_forward` validates all six market frames before split generation
  or candidate execution. Every frame must be timezone-aware, duplicate-free,
  monotonic, and use the same UTC index.

### True Ablations

- `StrategyVariant` and `BacktestOptions` provide a typed main-backtest entry:
  `main`, `mean_reversion_without_trend_filter`, and
  `trend_filter_without_mean_reversion`.
- Mean reversion without trend filtering uses the same residual signal,
  intent entry/exit, maximum holding, dynamic universe, inverse volatility,
  funding, jump, stress, risk, accounting, and execution path as main. Only
  long/short trend scales are fixed at one.
- Trend-only uses a pure fast/slow direction score and `update_trend_intents`.
  It exits on a zero cross, universe removal, invalid signal, or maximum
  holding time, and never calls residual z-score.
- Both ablations are run by `run_backtest`, not independent weight plans.
  Baseline configs force model mode off and pass no event/model service path.
- Equal-weight, BTC/ETH buy-and-hold, and random baselines remain independent
  next-open accounts with the same costs and funding implementation.

## Test Performance

Walk-forward unit fixtures use sparse calendar points where only month
boundaries and invocation counts matter. Execution semantics remain covered by
small hourly fixtures. The Task 8 target suite now completes under two minutes:

```text
22 passed in 112.76s (0:01:52)
```

The five-baseline routing test mocks only the already separately tested account
executors. Real fixed-price random execution, deterministic replay, cost
booking, PnL reconciliation, and both main-backtest ablation routes remain
covered by dedicated tests.

## Verification

- Task 8 focused suite:
  `22 passed in 112.76s`
- New ablation signal/risk tests:
  passed
- `ruff check` on changed files:
  passed
- `ruff format --check src tests`:
  `38 files already formatted`
- `git diff --check`:
  passed
- Full repository test, run once after focused verification:
  `286 passed in 1612.22s (0:26:52)`

## Files

- `src/crypto_mr/backtest.py`
- `src/crypto_mr/baselines.py`
- `src/crypto_mr/metrics.py`
- `src/crypto_mr/portfolio.py`
- `src/crypto_mr/signals.py`
- `src/crypto_mr/walk_forward.py`
- `tests/test_backtest.py`
- `tests/test_metrics.py`
- `tests/test_portfolio.py`
- `tests/test_signals.py`
- `tests/test_walk_forward.py`

Existing mechanical formatting from the original Task 8 commit in
`data.py`, `signals.py`, `universe.py`, and their older tests was retained.
This review fix does not expand or alter those earlier formatting-only changes.

## Boundaries

- These are offline research and audit features only. No live-order route was
  added.
- Bankruptcy penalties prevent selection bias; they do not predict future
  solvency.
- Fixed target permutation makes turnover structurally comparable. With
  changing symbol prices, realized turnover can differ and the recorded ratio
  makes that difference auditable.
- Trend-only uses fast/slow direction, while market stress remains the same
  shared portfolio risk overlay used by main.
