from pathlib import Path

import pytest

from crypto_mr.config import load_config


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
