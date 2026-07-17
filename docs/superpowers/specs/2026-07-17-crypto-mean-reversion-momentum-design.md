# Crypto Mean Reversion With Momentum Filter Design

Date: 2026-07-17
Status: Draft for user review

## Goal

Build a simple, maintainable crypto quantitative strategy that uses mean reversion as the primary alpha source and trend momentum as a secondary filter. The first implementation targets Binance USDT perpetual futures, uses the 10 most liquid crypto symbols rather than only BTC and ETH, and is designed to reduce overfitting risk.

The strategy is research/backtest-first. It must not place live orders in the first version.

## Core Requirements

- Use mean reversion as the main signal.
- Use trend momentum only as a filter or position scaler, not as the primary entry signal.
- Trade a liquid multi-asset universe, initially 10 USDT perpetual crypto symbols.
- Keep the program simple and modular. Avoid large tangled files, excessive abstractions, and per-symbol parameter tuning.
- Use realistic costs: maker/taker fees, slippage assumptions, funding payments, and turnover reporting.
- Prefer explainable rules over machine learning, deep learning, or heavy optimization.
- Avoid overfitting by using shared parameters, rolling out-of-sample evaluation, and parameter stability checks.

## Initial Universe

The initial universe is based on Binance USDT perpetual 24h quote volume observed on 2026-07-17. Non-crypto contracts, stock/index-like contracts, stablecoin pairs, and duplicate USDC quote pairs are excluded.

Initial symbols:

1. BTCUSDT
2. ETHUSDT
3. SOLUSDT
4. XRPUSDT
5. DOGEUSDT
6. ONDOUSDT
7. BNBUSDT
8. NEARUSDT
9. 1000PEPEUSDT
10. SUIUSDT

Production universe selection should use rolling liquidity rather than a single day:

- Eligible quote asset: USDT perpetual futures.
- Minimum rolling 30-day median quote volume.
- Minimum rolling 30-day median trade count.
- Exclude stablecoins, tokenized stocks, indices, and symbols with frequent trading interruptions.
- Rebalance the universe weekly.
- Keep the top 10 by liquidity after filters.

## Strategy Overview

The strategy is a market-neutral cross-sectional mean reversion system with a trend filter.

At each rebalance time:

1. Pull recent OHLCV and funding data for the universe.
2. Estimate each symbol's short-term return relative to the universe return.
3. Convert relative deviation into a z-score.
4. Long the most negatively deviated symbols and short the most positively deviated symbols.
5. Apply trend momentum filter:
   - If a symbol is in a strong upward trend, reduce new shorts; block them only in an extreme uptrend.
   - If a symbol is in a strong downward trend, reduce new longs; block them only in an extreme downtrend.
   - If BTC and ETH both show extreme same-direction trend, reduce gross exposure.
6. Normalize positions to stay approximately dollar-neutral.
7. Apply risk caps and turnover limits.

## Data

Primary data:

- 1h futures klines: open, high, low, close, volume, quote volume, trade count.
- Funding rate history.
- Optional later: open interest and taker buy/sell volume.

First version timeframe:

- Signal bar: 1h.
- Rebalance frequency: every 1h.
- Historical backtest minimum: 18 months if available.
- Preferred validation: multiple market regimes, including strong trend, crash, rebound, and sideways periods.

## Mean Reversion Signal

Use a simple cross-sectional residual return approach.

For each symbol:

1. Compute log return over a lookback window.
2. Compute universe median log return over the same window.
3. Residual return = symbol return - market return.
4. Standardize residual return by the symbol's rolling residual volatility.
5. Enter mean reversion positions:
   - Long symbols with residual z-score below negative threshold.
   - Short symbols with residual z-score above positive threshold.

Default parameter candidates:

- Residual lookback: 24 hours.
- Volatility lookback: 72 hours.
- Entry threshold: absolute z-score >= 1.5.
- Exit threshold: absolute z-score <= 0.3.
- Max holding age: 48 hours.

These are candidates, not curve-fit targets. The same parameters must apply to all symbols.

## Trend Momentum Filter

Trend is a secondary filter. It should reduce bad mean reversion entries during persistent moves.

Simple trend definition:

- Fast moving average: 24h.
- Slow moving average: 96h.
- Realized volatility filter: 72h.

Trend strength definition:

- Strong uptrend: price is above the slow average and fast average is above the slow average.
- Strong downtrend: price is below the slow average and fast average is below the slow average.
- Extreme trend: strong trend plus absolute 24h return greater than 1.5 times 72h realized volatility.

Filter behavior:

- Strong uptrend:
  - Reduce new short size by 50%.
  - Block new shorts if the uptrend is extreme.
- Strong downtrend:
  - Reduce new long size by 50%.
  - Block new longs if the downtrend is extreme.
- Market-wide trend stress:
  - If BTC and ETH both have an extreme trend in the same direction, reduce max gross exposure from 150% to 75%.

The filter should be intentionally coarse. It should not become a second optimized alpha model.

## Portfolio Construction

Position sizing:

- Rank eligible long candidates by most negative residual z-score.
- Rank eligible short candidates by most positive residual z-score.
- Select up to 3 longs and 3 shorts per rebalance.
- Equal risk weight positions using inverse volatility sizing.
- Normalize long notional and short notional to be close to equal.

Risk limits:

- Max single-symbol notional: 15% of equity.
- Max gross exposure: 150% of equity in research, configurable.
- Max net exposure: 10% of equity.
- Max daily turnover: configurable warning threshold.
- Force flatten if data is stale or symbol is removed from universe.

Funding:

- Funding paid/received must be included in PnL.
- New entries should be penalized if expected funding is strongly against the trade.
- Do not over-optimize funding rules in v1.

## Backtest Assumptions

Costs:

- Conservative taker fee default: 5 bps per side unless exchange-specific fee is configured.
- Slippage default: 2 bps per side for top symbols; stress test 5-10 bps.
- Funding applied at funding timestamps.

Execution:

- Signal calculated on closed candles only.
- Orders execute on the next bar open.
- No same-bar lookahead.
- No partial-fill model in v1; partial fills can be added later if moving toward live trading.

Metrics:

- Annualized return.
- Annualized volatility.
- Sharpe ratio.
- Sortino ratio.
- Max drawdown.
- Calmar ratio.
- Turnover.
- Average holding time.
- Win rate.
- Profit per trade after costs.
- Long/short contribution.
- Per-symbol contribution.
- Exposure to BTC and ETH returns.

## Overfitting Controls

Hard rules:

- No per-symbol parameter tuning.
- No optimizing on final test period.
- No adding indicators only because they improve one backtest.
- No using future universe membership in historical backtests.
- No reporting pre-cost results as strategy performance.

Validation:

- Split history into train, validation, and test periods.
- Use walk-forward validation with fixed parameter grids.
- Require parameter stability across nearby values.
- Compare against simple baselines:
  - Equal-weight buy-and-hold.
  - BTC/ETH hold.
  - Randomized long/short with same turnover.
  - Mean reversion without trend filter.
  - Trend filter without mean reversion.

Acceptance criteria for research continuation:

- Out-of-sample Sharpe near or above 1.2 after realistic costs.
- Drawdown and turnover remain tolerable under higher slippage stress.
- PnL is not dominated by a single symbol or short period.
- Mean reversion signal contributes more than trend filter.
- Strategy remains roughly market-neutral.

## Program Structure

Keep the project small and readable.

Suggested modules:

- `config`: strategy parameters and universe settings.
- `data`: data fetching, caching, and validation.
- `universe`: rolling liquidity selection.
- `signals`: mean reversion signal and trend filter.
- `portfolio`: position sizing and risk limits.
- `backtest`: event loop, costs, funding, and PnL.
- `reports`: metrics, charts, and CSV outputs.

Code quality rules:

- Functions should do one clear thing.
- Keep configuration separate from logic.
- Use typed data structures where helpful.
- Avoid global mutable state.
- Avoid notebooks as the source of truth.
- Add focused tests for signal math, no-lookahead behavior, sizing, costs, and funding.

## Non-Goals For Version 1

- Live trading.
- Machine learning or deep learning.
- Reinforcement learning.
- Complex cointegration optimization.
- Per-symbol custom parameters.
- Tick-level order book market making.
- Cross-exchange execution.
- Options strategies.

## Implementation Defaults

These defaults keep the first implementation simple and prevent design drift:

- Use a small Python package layout rather than one large script.
- Use Binance public futures API directly in v1, wrapped behind a small data client so CCXT can be added later.
- Cache historical data locally as Parquet if dependencies are available, otherwise CSV.
- Use Binance public API for recent data and Binance's public historical data archive when longer history is needed.
- Start with conservative taker execution assumptions even if a later live version may use maker orders.
- Produce CLI summary tables and CSV outputs first. HTML charts are optional after the core backtest is trusted.
