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
- The fixed plan is executed once and its realized turnover is measured. A
  bounded global scale is then updated deterministically from target/actual
  turnover, with at most six cached account runs.
- Scale is capped by symbol, gross, and net risk limits. A zero-turnover
  primary always produces a zero-turnover random account.
- If the fixed permutation cannot reach the target within its scale cap, a
  seeded per-rebalance permutation plan supplies a higher-turnover bound. Plan
  choice depends only on turnover matching, never future return direction.
- Results within 2% are preferred. A result outside 5% raises `RuntimeError`
  instead of being labeled same-turnover.
- Metadata records `target_turnover`, `actual_turnover`, `ratio`, `scale`,
  `iterations`, `matched`, the seed, and calibration plan. Deterministic reruns
  reproduce targets and equity exactly.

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

The final realized-turnover review fix adds a volatile DOGE permutation
counterexample corresponding to the reviewer-reported approximately
`0.2028` primary versus `0.81875` uncalibrated turnover, plus zero-turnover and
scale-cap fallback cases.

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
- Final realized-turnover focused and related execution tests:
  `10 passed in 207.23s (0:03:27)`
- Fresh final random-turnover core verification after fixture cleanup:
  `4 passed in 174.66s (0:02:54)`
- The full repository suite was not repeated for the final localized
  `baselines.py` fix, per the task instruction. The preceding `286 passed`
  remains the last full-suite result.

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
- Fixed target permutation alone is only structurally comparable. The final
  benchmark therefore measures and calibrates realized turnover; failure to
  get within 5% is explicit.
- Trend-only uses fast/slow direction, while market stress remains the same
  shared portfolio risk overlay used by main.
