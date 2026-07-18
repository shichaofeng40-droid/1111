import numpy as np
import pandas as pd

from crypto_mr.config import SignalConfig


def _valid_close(close: pd.DataFrame) -> pd.DataFrame:
    return close.where(np.isfinite(close) & (close > 0.0))


def market_factor(close: pd.DataFrame, reference: tuple[str, ...]) -> pd.Series:
    reference_close = _valid_close(close).reindex(columns=list(reference))
    returns = np.log(reference_close).diff()
    complete_reference = returns.notna().all(axis=1)
    return returns.median(axis=1).where(complete_reference).rename("market_factor")


def residual_returns(
    close: pd.DataFrame,
    reference: tuple[str, ...],
    beta_hours: int,
) -> pd.DataFrame:
    returns = np.log(_valid_close(close)).diff()
    factor = market_factor(close, reference)
    factor_var = factor.rolling(beta_hours, min_periods=beta_hours).var()
    beta = (
        returns.rolling(beta_hours, min_periods=beta_hours)
        .cov(factor)
        .div(factor_var.where(factor_var > 0.0), axis=0)
    )
    return returns.sub(beta.mul(factor, axis=0))


def residual_zscore(
    close: pd.DataFrame,
    reference: tuple[str, ...],
    cfg: SignalConfig,
) -> pd.DataFrame:
    residual = residual_returns(close, reference, cfg.beta_hours)
    deviation = residual.rolling(cfg.residual_hours, min_periods=cfg.residual_hours).sum()
    scale = deviation.rolling(cfg.scale_hours, min_periods=cfg.scale_hours).std(ddof=1)
    return deviation.div(scale.where(scale > 0.0))


def trend_direction_score(close: pd.DataFrame, cfg: SignalConfig) -> pd.DataFrame:
    """Return a signed fast/slow signal: negative is long, positive is short."""
    valid_close = _valid_close(close)
    fast = valid_close.rolling(
        cfg.fast_ma_hours,
        min_periods=cfg.fast_ma_hours,
    ).mean()
    slow = valid_close.rolling(
        cfg.slow_ma_hours,
        min_periods=cfg.slow_ma_hours,
    ).mean()
    score = fast.div(slow.where(slow > 0.0)).sub(1.0).mul(-1.0)
    return score.where(valid_close.notna() & fast.notna() & slow.notna())


def _extreme_trend_masks(
    close: pd.DataFrame, cfg: SignalConfig
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    valid_close = _valid_close(close)
    fast = valid_close.rolling(cfg.fast_ma_hours, min_periods=cfg.fast_ma_hours).mean()
    slow = valid_close.rolling(cfg.slow_ma_hours, min_periods=cfg.slow_ma_hours).mean()
    returns_24h = np.log(valid_close).diff(cfg.residual_hours)
    hourly_vol = (
        np.log(valid_close).diff().rolling(cfg.scale_hours, min_periods=cfg.scale_hours).std(ddof=1)
    )
    threshold = 1.5 * hourly_vol * np.sqrt(cfg.residual_hours)
    strong_up = (valid_close > slow) & (fast > slow)
    strong_down = (valid_close < slow) & (fast < slow)
    extreme_up = strong_up & (returns_24h > threshold)
    extreme_down = strong_down & (returns_24h < -threshold)
    complete_inputs = (
        valid_close.notna() & fast.notna() & slow.notna() & returns_24h.notna() & hourly_vol.notna()
    )
    return strong_up, strong_down, extreme_up, extreme_down, complete_inputs


def trend_scale(close: pd.DataFrame, cfg: SignalConfig) -> pd.DataFrame:
    strong_up, strong_down, extreme_up, extreme_down, complete_inputs = _extreme_trend_masks(
        close, cfg
    )
    result: dict[str, pd.Series] = {}
    for symbol in close.columns:
        result[f"{symbol}_long"] = (
            pd.Series(1.0, index=close.index)
            .mask(strong_down[symbol], 0.5)
            .mask(extreme_down[symbol], 0.0)
            .where(complete_inputs[symbol])
        )
        result[f"{symbol}_short"] = (
            pd.Series(1.0, index=close.index)
            .mask(strong_up[symbol], 0.5)
            .mask(extreme_up[symbol], 0.0)
            .where(complete_inputs[symbol])
        )
    return pd.DataFrame(result, index=close.index)


def market_stress(close: pd.DataFrame, cfg: SignalConfig) -> pd.Series:
    stress = pd.Series(np.nan, index=close.index, name="market_stress")
    if not {"BTCUSDT", "ETHUSDT"}.issubset(close.columns):
        return stress

    _, _, extreme_up, extreme_down, complete_inputs = _extreme_trend_masks(close, cfg)
    aligned_extreme = (extreme_up["BTCUSDT"] & extreme_up["ETHUSDT"]) | (
        extreme_down["BTCUSDT"] & extreme_down["ETHUSDT"]
    )
    complete_market_inputs = complete_inputs["BTCUSDT"] & complete_inputs["ETHUSDT"]
    return stress.mask(complete_market_inputs, 1.0).mask(aligned_extreme, 0.5)
