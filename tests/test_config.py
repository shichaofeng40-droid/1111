from pathlib import Path

import pytest
import yaml

from crypto_mr.config import load_config


DEFAULT_REFERENCE_CANDIDATES = (
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "TRXUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "BCHUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "ETCUSDT",
    "NEARUSDT",
    "SUIUSDT",
)


def _write_research_variant(path: Path, field: str, value: object) -> None:
    raw = yaml.safe_load(Path("configs/research.yaml").read_text(encoding="utf-8"))
    raw["universe"][field] = value
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def test_research_config_freezes_confirmed_boundaries() -> None:
    cfg = load_config(Path("configs/research.yaml"))
    assert cfg.universe.core == (
        "BTCUSDT",
        "ETHUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "LINKUSDT",
        "SUIUSDT",
        "LTCUSDT",
    )
    assert cfg.universe.conditional == ("SOLUSDT", "BNBUSDT")
    assert cfg.universe.experimental == ("1000PEPEUSDT",)
    assert cfg.universe.reference_candidates == DEFAULT_REFERENCE_CANDIDATES
    assert cfg.universe.experimental_enabled is False
    assert cfg.universe.max_active == 7
    assert cfg.universe.min_active == 6
    assert cfg.model.mode == "cloud"
    assert cfg.model.cloud_provider == "deepseek"


def test_rejects_per_symbol_parameters(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("per_symbol:\n  BTCUSDT:\n    entry_z: 2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="per_symbol"):
        load_config(path)


def test_rejects_non_fixed_core(tmp_path: Path) -> None:
    path = tmp_path / "bad-core.yaml"
    _write_research_variant(
        path,
        "core",
        ["BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "SUIUSDT", "ADAUSDT"],
    )
    with pytest.raises(ValueError, match="core"):
        load_config(path)


def test_rejects_non_fixed_conditional(tmp_path: Path) -> None:
    path = tmp_path / "bad-conditional.yaml"
    _write_research_variant(path, "conditional", ["SOLUSDT", "ADAUSDT"])
    with pytest.raises(ValueError, match="conditional"):
        load_config(path)


def test_rejects_non_fixed_experimental(tmp_path: Path) -> None:
    path = tmp_path / "bad-experimental.yaml"
    _write_research_variant(path, "experimental", ["BONKUSDT"])
    with pytest.raises(ValueError, match="experimental"):
        load_config(path)


def test_rejects_non_fixed_max_active(tmp_path: Path) -> None:
    path = tmp_path / "bad-max-active.yaml"
    _write_research_variant(path, "max_active", 8)
    with pytest.raises(ValueError, match="max_active"):
        load_config(path)


def test_rejects_non_fixed_min_active(tmp_path: Path) -> None:
    path = tmp_path / "bad-min-active.yaml"
    _write_research_variant(path, "min_active", 5)
    with pytest.raises(ValueError, match="min_active"):
        load_config(path)


def test_allows_explicit_experimental_enablement(tmp_path: Path) -> None:
    path = tmp_path / "research.yaml"
    _write_research_variant(path, "experimental_enabled", True)
    assert load_config(path).universe.experimental_enabled is True


def test_allows_independent_reference_candidate_revision(tmp_path: Path) -> None:
    revised = [
        "ETHUSDT",
        "BTCUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "LINKUSDT",
        "SUIUSDT",
        "LTCUSDT",
        "ATOMUSDT",
    ]
    path = tmp_path / "research.yaml"
    _write_research_variant(path, "reference_candidates", revised)

    cfg = load_config(path)

    assert cfg.universe.reference_candidates == tuple(revised)
    assert not hasattr(cfg, "per_symbol")


@pytest.mark.parametrize("symbol", ["btcusdt", "BTCUSD", "BTC-USDT", "BTC/USDT"])
def test_rejects_invalid_reference_candidate_symbol(tmp_path: Path, symbol: str) -> None:
    revised = list(DEFAULT_REFERENCE_CANDIDATES)
    revised[0] = symbol
    path = tmp_path / "bad-reference-symbol.yaml"
    _write_research_variant(path, "reference_candidates", revised)

    with pytest.raises(ValueError, match="reference_candidates.*uppercase"):
        load_config(path)


def test_rejects_duplicate_reference_candidates(tmp_path: Path) -> None:
    path = tmp_path / "duplicate-reference.yaml"
    _write_research_variant(
        path,
        "reference_candidates",
        [*DEFAULT_REFERENCE_CANDIDATES, "BTCUSDT"],
    )

    with pytest.raises(ValueError, match="reference_candidates.*unique"):
        load_config(path)


def test_rejects_reference_candidates_below_reference_minimum(tmp_path: Path) -> None:
    path = tmp_path / "small-reference.yaml"
    raw = yaml.safe_load(Path("configs/research.yaml").read_text(encoding="utf-8"))
    raw["universe"]["reference_candidates"] = [
        "BTCUSDT",
        "ETHUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "LINKUSDT",
        "SUIUSDT",
        "LTCUSDT",
        "SOLUSDT",
        "BNBUSDT",
    ]
    raw["universe"]["reference_minimum"] = 10
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="at least reference_minimum"):
        load_config(path)


def test_rejects_reference_candidates_missing_trading_candidate(tmp_path: Path) -> None:
    revised = [symbol for symbol in DEFAULT_REFERENCE_CANDIDATES if symbol != "BNBUSDT"]
    path = tmp_path / "missing-trading-reference.yaml"
    _write_research_variant(path, "reference_candidates", revised)

    with pytest.raises(ValueError, match="core and conditional"):
        load_config(path)
