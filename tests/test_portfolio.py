from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_mr.config import load_config
from crypto_mr.portfolio import (
    apply_event_actions,
    build_target_weights,
    rebalance_neutral,
    update_position_intents,
    update_trend_intents,
)
from crypto_mr.types import UniverseSnapshot


SYMBOLS = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "SUIUSDT")


def config():
    return load_config(Path("configs/research.yaml"))


def snapshot(allow: bool = True, active: tuple[str, ...] = SYMBOLS) -> UniverseSnapshot:
    return UniverseSnapshot(
        timestamp=datetime(2026, 7, 17, tzinfo=timezone.utc),
        reference=SYMBOLS,
        active=active,
        allow_new_entries=allow,
    )


def inputs(
    symbols: tuple[str, ...] = SYMBOLS,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    return (
        pd.Series([-3.0, -2.5, -2.0, 2.0, 2.5, 3.0], index=symbols),
        pd.Series(1.0, index=symbols),
        pd.Series(1.0, index=symbols),
        pd.Series(1.0, index=symbols),
        pd.Series(0.0, index=symbols),
        pd.Series(False, index=symbols),
    )


def build(
    *,
    z: pd.Series | None = None,
    annualized_vol: pd.Series | None = None,
    long_scale: pd.Series | None = None,
    short_scale: pd.Series | None = None,
    funding_bps: pd.Series | None = None,
    jump_blocked: pd.Series | None = None,
    universe: UniverseSnapshot | None = None,
) -> pd.Series:
    default_z, default_vol, default_long, default_short, default_funding, default_jump = inputs()
    return build_target_weights(
        z=default_z if z is None else z,
        annualized_vol=default_vol if annualized_vol is None else annualized_vol,
        long_scale=default_long if long_scale is None else long_scale,
        short_scale=default_short if short_scale is None else short_scale,
        funding_bps=default_funding if funding_bps is None else funding_bps,
        jump_blocked=default_jump if jump_blocked is None else jump_blocked,
        universe=snapshot() if universe is None else universe,
        cfg=config(),
    )


def test_builds_dollar_neutral_three_by_three_book() -> None:
    weights = build()
    cfg = config()

    assert (weights.iloc[:3] > 0.0).all()
    assert (weights.iloc[3:] < 0.0).all()
    assert abs(weights.sum()) <= cfg.risk.max_net_exposure
    assert weights.abs().sum() <= cfg.risk.max_gross_exposure
    assert weights.abs().max() <= cfg.risk.max_symbol_weight


def test_expensive_funding_blocks_paying_direction() -> None:
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["BTCUSDT"] = 6.0

    weights = build(funding_bps=funding)

    assert weights["BTCUSDT"] == 0.0
    assert (weights > 0.0).sum() >= config().risk.min_positions_per_side
    assert (weights < 0.0).sum() >= config().risk.min_positions_per_side


def test_filters_preselected_top_three_without_backfilling() -> None:
    symbols = (
        "L1USDT",
        "L2USDT",
        "L3USDT",
        "L4USDT",
        "S1USDT",
        "S2USDT",
        "S3USDT",
        "S4USDT",
    )
    z = pd.Series([-4.0, -3.5, -3.0, -2.5, 4.0, 3.5, 3.0, 2.5], index=symbols)
    funding = pd.Series(0.0, index=symbols)
    funding.loc[["L1USDT", "L2USDT"]] = 6.0

    weights = build_target_weights(
        z,
        pd.Series(1.0, index=symbols),
        pd.Series(1.0, index=symbols),
        pd.Series(1.0, index=symbols),
        funding,
        pd.Series(False, index=symbols),
        snapshot(active=symbols),
        config(),
    )

    assert weights.eq(0.0).all()


def test_funding_reduction_starts_above_configured_threshold() -> None:
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["BTCUSDT"] = config().costs.funding_reduce_bps

    weights = build(funding_bps=funding)

    assert weights["BTCUSDT"] == pytest.approx(weights["ETHUSDT"])


@pytest.mark.parametrize(
    ("funding_bps", "expected_weight"),
    [
        (2.0, 0.15),
        (2.01, 0.075),
        (5.0, 0.075),
        (5.01, 0.0),
    ],
)
def test_positive_funding_applies_strict_boundaries_to_longs(
    funding_bps: float, expected_weight: float
) -> None:
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["BTCUSDT"] = funding_bps

    weights = build(funding_bps=funding)

    assert weights["BTCUSDT"] == pytest.approx(expected_weight)


@pytest.mark.parametrize(
    ("funding_bps", "expected_weight"),
    [
        (-2.0, -0.15),
        (-2.01, -0.075),
        (-5.0, -0.075),
        (-5.01, 0.0),
    ],
)
def test_negative_funding_applies_strict_boundaries_to_shorts(
    funding_bps: float, expected_weight: float
) -> None:
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["DOGEUSDT"] = funding_bps

    weights = build(funding_bps=funding)

    assert weights["DOGEUSDT"] == pytest.approx(expected_weight)


def test_funding_and_trend_reductions_shrink_only_affected_long() -> None:
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["BTCUSDT"] = 3.0
    long_scale = pd.Series(1.0, index=SYMBOLS)
    long_scale["ETHUSDT"] = 0.5

    weights = build(funding_bps=funding, long_scale=long_scale)

    assert weights["BTCUSDT"] == pytest.approx(0.075)
    assert weights["ETHUSDT"] == pytest.approx(0.075)
    assert weights["XRPUSDT"] == pytest.approx(0.15)
    assert weights[weights < 0.0].abs().sum() == pytest.approx(weights[weights > 0.0].sum())


def test_uses_finite_positive_inverse_volatility_sizing() -> None:
    annualized_vol = pd.Series(1.0, index=SYMBOLS)
    annualized_vol.iloc[:3] = [0.5, 1.0, 2.0]

    weights = build(annualized_vol=annualized_vol)

    assert weights["BTCUSDT"] > weights["ETHUSDT"] > weights["XRPUSDT"] > 0.0
    assert np.isfinite(weights).all()


def test_rejects_candidate_when_inverse_volatility_is_not_finite() -> None:
    annualized_vol = pd.Series(1.0, index=SYMBOLS)
    annualized_vol["BTCUSDT"] = np.nextafter(0.0, 1.0)

    weights = build(annualized_vol=annualized_vol)

    assert weights["BTCUSDT"] == 0.0
    assert (weights > 0.0).sum() == 2
    assert np.isfinite(weights).all()


def test_honors_tighter_gross_limit_and_three_position_cap() -> None:
    symbols = (
        "L1USDT",
        "L2USDT",
        "L3USDT",
        "L4USDT",
        "S1USDT",
        "S2USDT",
        "S3USDT",
        "S4USDT",
    )
    z = pd.Series([-4.0, -3.5, -3.0, -2.5, 4.0, 3.5, 3.0, 2.5], index=symbols)
    cfg = config()
    tight_cfg = cfg.model_copy(
        update={
            "risk": cfg.risk.model_copy(
                update={"max_gross_exposure": 0.4, "max_net_exposure": 0.02}
            )
        }
    )

    weights = build_target_weights(
        z,
        pd.Series(1.0, index=symbols),
        pd.Series(1.0, index=symbols),
        pd.Series(1.0, index=symbols),
        pd.Series(0.0, index=symbols),
        pd.Series(False, index=symbols),
        snapshot(active=symbols),
        tight_cfg,
    )

    assert (weights > 0.0).sum() == tight_cfg.risk.max_positions_per_side
    assert (weights < 0.0).sum() == tight_cfg.risk.max_positions_per_side
    assert weights.abs().sum() <= tight_cfg.risk.max_gross_exposure
    assert abs(weights.sum()) <= tight_cfg.risk.max_net_exposure


def test_filtered_side_with_fewer_than_two_nonzero_candidates_returns_zero_book() -> None:
    jump_blocked = pd.Series(False, index=SYMBOLS)
    jump_blocked["BTCUSDT"] = True
    funding = pd.Series(0.0, index=SYMBOLS)
    funding["ETHUSDT"] = 6.0

    weights = build(funding_bps=funding, jump_blocked=jump_blocked)

    assert weights.eq(0.0).all()


def test_universe_pause_returns_zero_new_targets() -> None:
    weights = build(universe=snapshot(False))

    assert weights.eq(0.0).all()


def test_invalid_or_missing_candidate_data_is_conservatively_rejected() -> None:
    z = pd.Series([-3.0, -2.0, 2.0, 3.0], index=SYMBOLS[:4])
    annualized_vol = pd.Series([1.0, np.nan, 1.0, 1.0], index=SYMBOLS[:4])
    long_scale = pd.Series(1.0, index=SYMBOLS[:4])
    short_scale = pd.Series(1.0, index=SYMBOLS[:4])
    funding = pd.Series(0.0, index=SYMBOLS[:4])
    jumps = pd.Series(False, index=SYMBOLS[:4])

    weights = build_target_weights(
        z,
        annualized_vol,
        long_scale,
        short_scale,
        funding,
        jumps,
        snapshot(active=SYMBOLS[:4]),
        config(),
    )

    assert weights.eq(0.0).all()


def test_meme_cluster_is_capped_then_other_side_only_shrinks() -> None:
    symbols = (
        "DOGEUSDT",
        "1000PEPEUSDT",
        "BTCUSDT",
        "ETHUSDT",
        "XRPUSDT",
        "LINKUSDT",
    )
    z, vol, long_scale, short_scale, funding, jumps = inputs(symbols)

    weights = build_target_weights(
        z,
        vol,
        long_scale,
        short_scale,
        funding,
        jumps,
        snapshot(active=symbols),
        config(),
    )

    assert weights[["DOGEUSDT", "1000PEPEUSDT"]].sum() <= config().risk.meme_cluster_weight
    assert weights[weights > 0.0].sum() == pytest.approx(weights[weights < 0.0].abs().sum())
    assert weights.abs().sum() <= config().risk.max_gross_exposure


def test_rebalance_neutral_never_amplifies_a_position() -> None:
    original = pd.Series({"BTCUSDT": 0.15, "ETHUSDT": 0.15, "XRPUSDT": -0.15})

    balanced = rebalance_neutral(original, max_net_exposure=0.10)

    assert balanced.abs().le(original.abs()).all()
    assert abs(balanced.sum()) <= 0.10
    assert balanced["XRPUSDT"] == original["XRPUSDT"]


def test_existing_positions_exit_before_any_new_entry_logic() -> None:
    z = pd.Series(
        {
            "LONG_EXIT": -0.3,
            "SHORT_EXIT": 0.3,
            "TIME_EXIT": -3.0,
            "REMOVED": -3.0,
            "KEEP": -3.0,
            "NEW_LONG": -3.0,
            "NEW_SHORT": 3.0,
        }
    )
    current_sides = {
        "LONG_EXIT": "long",
        "SHORT_EXIT": "short",
        "TIME_EXIT": "long",
        "REMOVED": "short",
        "KEEP": "long",
        "NEW_LONG": "flat",
        "NEW_SHORT": "flat",
    }
    holding_hours = pd.Series(
        {"LONG_EXIT": 1.0, "SHORT_EXIT": 1.0, "TIME_EXIT": 48.0, "REMOVED": 1.0, "KEEP": 1.0}
    )
    universe = snapshot(
        True,
        active=("LONG_EXIT", "SHORT_EXIT", "TIME_EXIT", "KEEP", "NEW_LONG", "NEW_SHORT"),
    )

    intents = update_position_intents(z, current_sides, holding_hours, config(), universe=universe)

    assert intents["LONG_EXIT"] == "flat"
    assert intents["SHORT_EXIT"] == "flat"
    assert intents["TIME_EXIT"] == "flat"
    assert intents["REMOVED"] == "flat"
    assert intents["KEEP"] == "long"
    assert intents["NEW_LONG"] == "long"
    assert intents["NEW_SHORT"] == "short"


def test_position_intents_reject_invalid_current_side_or_signal() -> None:
    z = pd.Series({"NEW_LONG": -3.0, "NEW_SHORT": 3.0, "INVALID": np.inf, "INVALID_SIDE": -3.0})
    current_sides = {
        "NEW_LONG": "flat",
        "NEW_SHORT": "flat",
        "INVALID": "long",
        "INVALID_SIDE": "sideways",
    }
    holding_hours = pd.Series({"INVALID": 1.0})

    intents = update_position_intents(
        z,
        current_sides,
        holding_hours,
        config(),
        universe=snapshot(True, active=tuple(z.index)),
    )

    assert intents == {
        "NEW_LONG": "long",
        "NEW_SHORT": "short",
        "INVALID": "flat",
        "INVALID_SIDE": "flat",
    }


def test_position_intents_do_not_open_when_universe_is_paused() -> None:
    z = pd.Series({"NEW_LONG": -3.0, "NEW_SHORT": 3.0})

    intents = update_position_intents(
        z,
        {"NEW_LONG": "flat", "NEW_SHORT": "flat"},
        pd.Series(dtype=float),
        config(),
        universe=snapshot(False, active=tuple(z.index)),
    )

    assert intents == {"NEW_LONG": "flat", "NEW_SHORT": "flat"}


def test_trend_intents_use_cross_exit_max_holding_and_universe_rules() -> None:
    score = pd.Series(
        {
            "LONG_CROSS": 0.01,
            "SHORT_CROSS": -0.01,
            "TIME_EXIT": -0.02,
            "REMOVED": -0.02,
            "KEEP_LONG": -0.02,
            "NEW_LONG": -0.03,
            "NEW_SHORT": 0.03,
            "ZERO": 0.0,
        }
    )
    current_sides = {
        "LONG_CROSS": "long",
        "SHORT_CROSS": "short",
        "TIME_EXIT": "long",
        "REMOVED": "long",
        "KEEP_LONG": "long",
        "NEW_LONG": "flat",
        "NEW_SHORT": "flat",
        "ZERO": "flat",
    }
    holding_hours = pd.Series(1.0, index=score.index)
    holding_hours["TIME_EXIT"] = config().signal.max_holding_hours
    universe = snapshot(True, active=tuple(symbol for symbol in score.index if symbol != "REMOVED"))

    intents = update_trend_intents(
        score,
        current_sides,
        holding_hours,
        config(),
        universe=universe,
    )

    assert intents == {
        "LONG_CROSS": "flat",
        "SHORT_CROSS": "flat",
        "TIME_EXIT": "flat",
        "REMOVED": "flat",
        "KEEP_LONG": "long",
        "NEW_LONG": "long",
        "NEW_SHORT": "short",
        "ZERO": "flat",
    }


def test_event_actions_can_only_reduce_the_matching_side_or_block() -> None:
    weights = pd.Series(
        {
            "BTCUSDT": 0.10,
            "ETHUSDT": -0.10,
            "XRPUSDT": 0.10,
            "LINKUSDT": -0.10,
            "SUIUSDT": 0.10,
            "DOGEUSDT": 0.10,
        }
    )
    actions = {
        "BTCUSDT": "reduce_long",
        "ETHUSDT": "reduce_short",
        "XRPUSDT": "neutral",
        "LINKUSDT": "reduce_long",
        "SUIUSDT": "increase_long",
        "DOGEUSDT": "block_new",
    }

    adjusted = apply_event_actions(weights, actions)

    assert adjusted["BTCUSDT"] == pytest.approx(0.05)
    assert adjusted["ETHUSDT"] == pytest.approx(-0.05)
    assert adjusted["XRPUSDT"] == pytest.approx(0.10)
    assert adjusted["LINKUSDT"] == pytest.approx(-0.10)
    assert adjusted["SUIUSDT"] == pytest.approx(0.10)
    assert adjusted["DOGEUSDT"] == 0.0
    assert adjusted.abs().le(weights.abs()).all()


def test_event_actions_rebalance_after_blocking_a_long_without_amplifying_others() -> None:
    weights = pd.Series({"BTCUSDT": 0.15, "ETHUSDT": 0.15, "XRPUSDT": -0.15, "LINKUSDT": -0.15})

    adjusted = apply_event_actions(weights, {"BTCUSDT": "block_new"})

    assert abs(adjusted.sum()) <= 0.10
    assert adjusted["BTCUSDT"] == 0.0
    assert adjusted.abs().le(weights.abs()).all()
    assert (adjusted * weights).ge(0.0).all()


def test_event_actions_accept_a_custom_net_exposure_limit() -> None:
    weights = pd.Series({"BTCUSDT": 0.15, "ETHUSDT": -0.15, "XRPUSDT": -0.15})

    adjusted = apply_event_actions(
        weights,
        {"BTCUSDT": "block_new"},
        max_net_exposure=0.03,
    )

    assert abs(adjusted.sum()) <= 0.03
    assert adjusted.abs().le(weights.abs()).all()


@pytest.mark.parametrize("action", [pd.NA, None, 1, "increase_long", "reduce_long"])
def test_event_actions_ignore_invalid_or_nonmatching_actions(action: object) -> None:
    weights = pd.Series({"BTCUSDT": -0.05, "ETHUSDT": 0.05})

    adjusted = apply_event_actions(
        weights,
        {"BTCUSDT": action, None: "block_new", "MISSINGUSDT": "block_new"},
    )

    pd.testing.assert_series_equal(adjusted, weights)


@pytest.mark.parametrize(
    "weights",
    [
        pd.Series([0.05, -0.05], index=["BTCUSDT", "BTCUSDT"]),
        pd.Series({"BTCUSDT": np.nan, "ETHUSDT": -0.05}),
        pd.Series({"BTCUSDT": np.inf, "ETHUSDT": -0.05}),
    ],
)
def test_event_actions_return_all_zero_for_ambiguous_or_nonfinite_weights(
    weights: pd.Series,
) -> None:
    adjusted = apply_event_actions(weights, {"BTCUSDT": "neutral"})

    assert adjusted.eq(0.0).all()


@pytest.mark.parametrize("action", ["reduce_long", "reduce_short", "block_new"])
def test_event_actions_return_deduplicated_zero_before_processing_actions(
    action: str,
) -> None:
    weights = pd.Series(
        [0.05, -0.05, 0.10],
        index=["BTCUSDT", "ETHUSDT", "BTCUSDT"],
    )
    expected = pd.Series(0.0, index=["BTCUSDT", "ETHUSDT"])

    adjusted = apply_event_actions(weights, {"BTCUSDT": action})

    pd.testing.assert_series_equal(adjusted, expected)
