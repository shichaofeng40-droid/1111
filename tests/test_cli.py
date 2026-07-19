import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from crypto_mr.backtest import run_backtest
from crypto_mr.baselines import BASELINES
from crypto_mr.config import load_config
from crypto_mr.data import load_market_directory, write_market_directory
from crypto_mr.metrics import compute_metrics, slice_backtest_result
from crypto_mr.model_audit import model_actions
from crypto_mr.types import BacktestResult, MarketData
from crypto_mr.walk_forward import (
    CandidateEvaluation,
    WalkForwardFoldResult,
    WalkForwardResult,
    WalkForwardSplit,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "research.yaml"
DOWNLOAD_SYMBOLS = (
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
MARKET_SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "SUIUSDT",
)
BACKTEST_CSV_FILES = (
    "equity.csv",
    "cash.csv",
    "quantities.csv",
    "weights.csv",
    "target_weights.csv",
    "trades.csv",
    "funding.csv",
    "universe.csv",
    "rejected_orders.csv",
    "event_audit.csv",
    "model_actions.csv",
    "model_audit.csv",
    "account_events.csv",
    "pnl.csv",
    "symbol_pnl.csv",
    "market_returns.csv",
)


@pytest.fixture(scope="module")
def cli_market_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cli-market") / "market"
    index = pd.date_range(
        "2026-01-06T00:00:00Z",
        periods=48,
        freq="h",
        name="timestamp",
    )
    step = np.arange(len(index), dtype=float)
    for rank, symbol in enumerate(MARKET_SYMBOLS):
        close = (100.0 + rank * 10.0) * (1.0 + 0.0002 * step)
        open_ = np.concatenate(([close[0]], close[:-1]))
        klines = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close) * 1.001,
                "low": np.minimum(open_, close) * 0.999,
                "close": close,
                "quote_volume": np.full(len(index), 100_000_000.0),
            },
            index=index,
        )
        funding = pd.DataFrame(
            {"funding_rate": np.full(len(index[::8]), 0.0001)},
            index=index[::8],
        )
        write_market_directory(
            root,
            symbol,
            klines,
            funding,
            downloaded_at="2026-01-08T00:00:00Z",
        )
    return root


@pytest.fixture(scope="module")
def cli_market_data(cli_market_directory: Path) -> MarketData:
    return load_market_directory(cli_market_directory)


@pytest.fixture(scope="module")
def cli_backtest_result(cli_market_data: MarketData) -> BacktestResult:
    config = load_config(CONFIG_PATH)
    off_config = config.model_copy(
        update={"model": config.model.model_copy(update={"mode": "off"})}
    )
    return run_backtest(cli_market_data, off_config)


def test_help_lists_all_research_commands(capsys: pytest.CaptureFixture[str]) -> None:
    from crypto_mr.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--help"])

    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "download" in output
    assert "backtest" in output
    assert "walk-forward" in output


def test_cli_import_does_not_load_scientific_or_business_modules() -> None:
    script = """
import json
import sys
import crypto_mr.cli as cli

parser = cli._parser()
print(json.dumps({
    "prog": parser.prog,
    "pandas": "pandas" in sys.modules,
    "numpy": "numpy" in sys.modules,
    "backtest": "crypto_mr.backtest" in sys.modules,
    "model_filter": "crypto_mr.model_filter" in sys.modules,
}))
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert json.loads(completed.stdout) == {
        "prog": "crypto-mr",
        "pandas": False,
        "numpy": False,
        "backtest": False,
        "model_filter": False,
    }


def test_cli_does_not_catch_or_print_programmer_assertions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    sentinel = "PROGRAMMER_ASSERTION_MUST_PROPAGATE"

    def fail(_args: object) -> int:
        raise AssertionError(sentinel)

    monkeypatch.setattr(cli, "_backtest", fail)

    with pytest.raises(AssertionError, match=sentinel):
        cli.main(
            [
                "backtest",
                "--config",
                str(tmp_path / "config.yaml"),
                "--data",
                str(tmp_path / "data"),
                "--output",
                str(tmp_path / "output"),
            ]
        )

    assert sentinel not in capsys.readouterr().err


def test_cli_does_not_catch_or_print_plain_handler_value_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    sentinel = "PROGRAMMER_VALUE_ERROR_MUST_PROPAGATE"

    def fail(_args: object) -> int:
        raise ValueError(sentinel)

    monkeypatch.setattr(cli, "_backtest", fail)

    with pytest.raises(ValueError, match=sentinel):
        cli.main(
            [
                "backtest",
                "--config",
                str(tmp_path / "config.yaml"),
                "--data",
                str(tmp_path / "data"),
                "--output",
                str(tmp_path / "output"),
            ]
        )

    assert sentinel not in capsys.readouterr().err


def test_cli_redacts_sensitive_public_network_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import httpx

    import crypto_mr.cli as cli

    sentinel = "NETWORK_API_SECRET_MUST_NOT_BE_PRINTED"

    class FailingPublicClient:
        def fetch_klines(self, *args: object, **kwargs: object) -> pd.DataFrame:
            request = httpx.Request("GET", "https://public.invalid/klines")
            raise httpx.ConnectError(f"connection failed: {sentinel}", request=request)

        def fetch_funding(self, *args: object, **kwargs: object) -> pd.DataFrame:
            raise AssertionError("funding must not run after a network failure")

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", FailingPublicClient)
    output = tmp_path / "download"

    exit_code = cli.main(
        [
            "download",
            "--config",
            str(CONFIG_PATH),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(output),
        ]
    )

    stderr = capsys.readouterr().err
    assert exit_code != 0
    assert not output.exists()
    assert "[external_error]" in stderr
    assert sentinel not in stderr


def test_cli_sanitizes_public_client_os_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    sentinel = "LOW_LEVEL_NETWORK_SECRET_MUST_NOT_BE_PRINTED"

    class FailingPublicClient:
        def fetch_klines(self, *args: object, **kwargs: object) -> pd.DataFrame:
            raise OSError(sentinel)

        def fetch_funding(self, *args: object, **kwargs: object) -> pd.DataFrame:
            raise AssertionError("funding must not run after a network failure")

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", FailingPublicClient)
    output = tmp_path / "download"

    exit_code = cli.main(
        [
            "download",
            "--config",
            str(CONFIG_PATH),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(output),
        ]
    )

    stderr = capsys.readouterr().err
    assert exit_code == 1
    assert not output.exists()
    assert stderr == "错误 [external_error]: 公共市场数据请求失败\n"
    assert sentinel not in stderr


def test_backtest_command_writes_complete_auditable_outputs_without_model_calls(
    tmp_path: Path,
    cli_market_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crypto_mr.cli as cli

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("off mode must not create a model provider or service")

    monkeypatch.setattr("crypto_mr.model_filter.providers.create_providers", forbidden)
    monkeypatch.setattr("crypto_mr.model_filter.ModelRiskService", forbidden)
    output = tmp_path / "backtest-run"

    exit_code = cli.main(
        [
            "backtest",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    assert exit_code == 0
    for file_name in BACKTEST_CSV_FILES:
        path = output / file_name
        assert path.is_file(), file_name
        assert pd.read_csv(path).columns.size > 0, file_name
    metrics = _strict_json(output / "metrics.json")
    manifest = _strict_json(output / "run_manifest.json")
    resolved = yaml.safe_load((output / "resolved_config.yaml").read_text(encoding="utf-8"))
    universe = pd.read_csv(output / "universe.csv")
    active = universe["is_active"].astype(str).str.lower().eq("true")

    assert metrics["bankrupt"] is False
    assert resolved["model"]["mode"] == "off"
    assert manifest["command"] == "backtest"
    assert manifest["model_mode"] == "off"
    assert manifest["terminal"]["status"] == "completed"
    assert manifest["input_manifest_sha256"] == _sha256(cli_market_directory / "manifest.json")
    assert {
        "timestamp",
        "symbol",
        "is_active",
        "is_reference",
        "allow_new_entries",
        "data_healthy",
    }.issubset(universe.columns)
    assert active.groupby(universe["timestamp"]).sum().max() <= 7
    assert not universe["symbol"].astype(str).str.contains(r"[()]").any()


def test_backtest_rejects_existing_nonempty_output_without_overwriting(
    tmp_path: Path,
    cli_market_directory: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from crypto_mr.cli import main

    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")

    exit_code = main(
        [
            "backtest",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    assert exit_code != 0
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    assert list(output.iterdir()) == [sentinel]
    assert capsys.readouterr().err == "错误 [output_error]: 输出目录校验或写入失败\n"


def test_backtest_rejects_missing_manifest_without_partial_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from crypto_mr.cli import main

    data = tmp_path / "data"
    data.mkdir()
    output = tmp_path / "run"

    exit_code = main(
        [
            "backtest",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(data),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    assert exit_code != 0
    assert not output.exists()
    assert capsys.readouterr().err == "错误 [data_error]: 本地市场数据校验失败\n"


def test_download_missing_config_returns_stable_safe_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from crypto_mr.cli import main

    exit_code = main(
        [
            "download",
            "--config",
            str(tmp_path / "missing.yaml"),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(tmp_path / "download"),
        ]
    )

    assert exit_code != 0
    assert capsys.readouterr().err == "错误 [config_error]: 配置文件校验失败\n"


def test_backtest_rejects_non_object_jsonl_event(
    tmp_path: Path,
    cli_market_directory: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from crypto_mr.cli import main

    events = tmp_path / "events.jsonl"
    events.write_text('{"published_at":"2026-01-05T00:00:00Z"}\n[]\n', encoding="utf-8")
    output = tmp_path / "run"

    exit_code = main(
        [
            "backtest",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--events",
            str(events),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    assert exit_code != 0
    assert not output.exists()
    assert "JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_events_jsonl_rejects_nonstandard_numeric_constants(
    tmp_path: Path,
    constant: str,
) -> None:
    from crypto_mr.cli import _load_events

    events = tmp_path / "events.jsonl"
    events.write_text(f'{{"value":{constant}}}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="非法 JSON 常量"):
        _load_events(events)


def test_backtest_cloud_and_local_modes_build_services_without_mutating_config(
    tmp_path: Path,
    cli_market_directory: Path,
    cli_market_data: MarketData,
    cli_backtest_result: BacktestResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crypto_mr.cli as cli

    source_config = CONFIG_PATH.read_bytes()
    provider_modes: list[tuple[str, str]] = []
    services: list[object] = []
    runs: list[tuple[str, list[dict[str, object]], object]] = []

    def fake_create_providers(model_config: object, *, environment: str) -> list[object]:
        provider_modes.append((model_config.mode, environment))
        return [f"{model_config.mode}-provider"]

    class FakeService:
        def __init__(
            self,
            model_config: object,
            providers: list[object],
            *,
            cache_path: Path,
        ) -> None:
            self.mode = model_config.mode
            self.providers = providers
            self.cache_path = cache_path
            services.append(self)

    def fake_run_backtest(
        market_data: object,
        resolved_config: object,
        *,
        events: list[dict[str, object]],
        model_service: object,
    ) -> object:
        assert market_data.close.equals(cli_market_data.close)
        runs.append((resolved_config.model.mode, events, model_service))
        return cli_backtest_result

    monkeypatch.setattr(
        "crypto_mr.model_filter.providers.create_providers",
        fake_create_providers,
    )
    monkeypatch.setattr("crypto_mr.model_filter.ModelRiskService", FakeService)
    monkeypatch.setattr("crypto_mr.backtest.run_backtest", fake_run_backtest)
    events = tmp_path / "events.jsonl"
    events.write_text(
        '{"published_at":"2026-01-06T01:00:00Z","title":"event"}\n',
        encoding="utf-8",
    )

    for mode in ("cloud", "local"):
        output = tmp_path / mode
        assert (
            cli.main(
                [
                    "backtest",
                    "--config",
                    str(CONFIG_PATH),
                    "--data",
                    str(cli_market_directory),
                    "--events",
                    str(events),
                    "--output",
                    str(output),
                    "--model-mode",
                    mode,
                ]
            )
            == 0
        )
        resolved = yaml.safe_load((output / "resolved_config.yaml").read_text(encoding="utf-8"))
        assert resolved["model"]["mode"] == mode

    assert provider_modes == [("cloud", "research"), ("local", "research")]
    assert [service.mode for service in services] == ["cloud", "local"]
    assert [service.providers for service in services] == [
        ["cloud-provider"],
        ["local-provider"],
    ]
    assert [mode for mode, _, _ in runs] == ["cloud", "local"]
    assert all(
        batch == [{"published_at": "2026-01-06T01:00:00Z", "title": "event"}]
        for _, batch, _ in runs
    )
    assert [service for _, _, service in runs] == services
    assert CONFIG_PATH.read_bytes() == source_config


def test_backtest_expected_runtime_failure_is_sanitized(
    tmp_path: Path,
    cli_market_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    sentinel = "BACKTEST_RUNTIME_SECRET_MUST_NOT_BE_PRINTED"

    def fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError(sentinel)

    monkeypatch.setattr("crypto_mr.backtest.run_backtest", fail)
    output = tmp_path / "backtest"

    exit_code = cli.main(
        [
            "backtest",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    stderr = capsys.readouterr().err
    assert exit_code != 0
    assert not output.exists()
    assert stderr == "错误 [backtest_error]: 回测研究执行失败\n"
    assert sentinel not in stderr


def test_model_reason_and_cache_never_publish_provider_free_text_or_secrets(
    tmp_path: Path,
    cli_market_directory: Path,
    cli_backtest_result: BacktestResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crypto_mr.cli as cli

    event_sentinel = "PRIVATE_EVENT_BODY_NEVER_PUBLISH"
    api_key_sentinel = "API_KEY_VALUE_NEVER_PUBLISH"
    secret_sentinel = "SECRET_VALUE_NEVER_PUBLISH"
    event_type_sentinel = "PROVIDER_EVENT_TYPE_NEVER_PUBLISH"
    echoed_reason = "|".join((event_sentinel, api_key_sentinel, secret_sentinel))

    class InvalidEchoProvider:
        provider_name = "invalid-echo-provider"
        model_name = "invalid-echo-model"
        prompt_version = "invalid-echo-v1"

        def __init__(self) -> None:
            self.calls = 0

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            self.calls += 1
            event = events[0]
            return [
                {
                    "symbol": "BTCUSDT",
                    "action": "reduce_long",
                    "event_type": event_type_sentinel,
                    "severity": "high",
                    "confidence": 0.9,
                    "valid_until": "2026-01-08T00:00:00Z",
                    "reason": "|".join(
                        (
                            str(event["headline"]),
                            str(event["api_key"]),
                            str(event["secret"]),
                        )
                    ),
                }
            ]

    class SafeEchoProvider(InvalidEchoProvider):
        provider_name = "safe-echo-provider"
        model_name = "safe-echo-model"
        prompt_version = "safe-echo-v1"

        def analyze(self, events: list[dict[str, object]]) -> list[dict[str, object]]:
            actions = super().analyze(events)
            actions[0]["event_type"] = "exchange"
            return actions

    invalid_provider = InvalidEchoProvider()
    safe_provider = SafeEchoProvider()

    def fake_create_providers(*args: object, **kwargs: object) -> list[object]:
        return [invalid_provider, safe_provider]

    def fake_run_backtest(
        market_data: object,
        resolved_config: object,
        *,
        events: list[dict[str, object]],
        model_service: object,
    ) -> BacktestResult:
        timestamp = cli_backtest_result.equity.index[0]
        actions, action_rows, audit_rows = model_actions(
            events,
            {"BTCUSDT": "long"},
            timestamp,
            model_service,
        )
        assert actions == {"BTCUSDT": "reduce_long"}
        return replace(
            cli_backtest_result,
            model_actions=pd.DataFrame(action_rows),
            model_audit=pd.DataFrame(audit_rows),
        )

    monkeypatch.setattr(
        "crypto_mr.model_filter.providers.create_providers",
        fake_create_providers,
    )
    monkeypatch.setattr("crypto_mr.backtest.run_backtest", fake_run_backtest)
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps(
            {
                "published_at": "2026-01-06T00:00:00Z",
                "headline": event_sentinel,
                "api_key": api_key_sentinel,
                "secret": secret_sentinel,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    outputs = [tmp_path / "run-one", tmp_path / "run-two"]
    for output in outputs:
        assert (
            cli.main(
                [
                    "backtest",
                    "--config",
                    str(CONFIG_PATH),
                    "--data",
                    str(cli_market_directory),
                    "--events",
                    str(events),
                    "--output",
                    str(output),
                    "--model-mode",
                    "cloud",
                ]
            )
            == 0
        )

    expected_reason = (
        "provider_reason_sha256:" + hashlib.sha256(echoed_reason.encode("utf-8")).hexdigest()
    )
    action_reasons: list[str] = []
    for output in outputs:
        actions = pd.read_csv(output / "model_actions.csv")
        audit = pd.read_csv(output / "model_audit.csv")
        assert not actions.empty
        assert not audit.empty
        assert set(actions["event_type"]) == {"exchange"}
        action_reasons.append(str(actions.iloc[0]["reason"]))
        published = b"\n".join(
            path.read_bytes() for path in sorted(output.rglob("*")) if path.is_file()
        )
        for sentinel in (
            event_sentinel,
            api_key_sentinel,
            secret_sentinel,
            event_type_sentinel,
        ):
            assert sentinel.encode("utf-8") not in published
        assert not (output / "model_cache.jsonl").exists()

    cache_path = tmp_path / ".crypto-mr-cache" / "model_cache.jsonl"
    assert cache_path.is_file()
    cache_bytes = cache_path.read_bytes()
    for sentinel in (
        event_sentinel,
        api_key_sentinel,
        secret_sentinel,
        event_type_sentinel,
    ):
        assert sentinel.encode("utf-8") not in cache_bytes
    assert action_reasons == [expected_reason, expected_reason]
    assert (invalid_provider.calls, safe_provider.calls) == (1, 1)


def test_download_uses_only_public_client_and_builds_verified_market_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crypto_mr.cli as cli

    for name in ("BINANCE_API_KEY", "BINANCE_SECRET_KEY", "BINANCE_API_SECRET"):
        monkeypatch.delenv(name, raising=False)

    class FakePublicClient:
        instances: list["FakePublicClient"] = []

        def __init__(self) -> None:
            self.calls: list[tuple[str, str, int, int]] = []
            self.instances.append(self)

        def fetch_klines(
            self,
            symbol: str,
            start_ms: int,
            end_ms: int,
            interval: str = "1h",
        ) -> pd.DataFrame:
            self.calls.append(("klines", symbol, start_ms, end_ms))
            index = pd.date_range(
                pd.Timestamp(start_ms, unit="ms", tz="UTC"),
                pd.Timestamp(end_ms, unit="ms", tz="UTC"),
                freq="h",
                inclusive="left",
                name="timestamp",
            )
            values = np.arange(len(index), dtype=float) + 100.0
            return pd.DataFrame(
                {
                    "open": values,
                    "high": values + 1.0,
                    "low": values - 1.0,
                    "close": values + 0.5,
                    "volume": np.ones(len(index)),
                    "quote_volume": np.full(len(index), 100_000_000.0),
                    "trades": np.full(len(index), 10),
                },
                index=index,
            )

        def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
            self.calls.append(("funding", symbol, start_ms, end_ms))
            index = pd.date_range(
                pd.Timestamp(start_ms, unit="ms", tz="UTC"),
                periods=3,
                freq="8h",
                name="timestamp",
            )
            return pd.DataFrame({"funding_rate": [0.0001, 0.0002, 0.0001]}, index=index)

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", FakePublicClient)
    output = tmp_path / "download"
    output.mkdir()

    exit_code = cli.main(
        [
            "download",
            "--config",
            str(CONFIG_PATH),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert len(FakePublicClient.instances) == 1
    calls = FakePublicClient.instances[0].calls
    assert {symbol for _, symbol, _, _ in calls} == set(DOWNLOAD_SYMBOLS)
    assert len(calls) == len(DOWNLOAD_SYMBOLS) * 2
    expected_start = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)
    expected_end = int(pd.Timestamp("2026-01-02T00:00:00Z").timestamp() * 1000)
    assert {(start, end) for _, _, start, end in calls} == {(expected_start, expected_end)}

    manifest = _strict_json(output / "manifest.json")
    assert len(manifest["files"]) == len(DOWNLOAD_SYMBOLS) * 2
    assert len({entry["downloaded_at"] for entry in manifest["files"]}) == 1
    assert all(entry["end"] < "2026-01-02T00:00:00Z" for entry in manifest["files"])
    loaded = load_market_directory(output)
    assert tuple(loaded.close.columns) == tuple(sorted(DOWNLOAD_SYMBOLS))


def test_download_symbol_union_includes_revised_reference_seed_and_experimental(
    tmp_path: Path,
) -> None:
    import crypto_mr.cli as cli

    path = tmp_path / "research.yaml"
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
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
    raw["universe"]["reference_candidates"] = revised
    raw["universe"]["experimental_enabled"] = True
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    config = load_config(path)

    symbols = cli._download_symbols(config)

    assert symbols == (*revised, "1000PEPEUSDT")


def test_download_rejects_missing_funding_settlement_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crypto_mr.cli as cli

    class MissingFundingClient:
        def fetch_klines(
            self,
            symbol: str,
            start_ms: int,
            end_ms: int,
            interval: str = "1h",
        ) -> pd.DataFrame:
            del symbol, interval
            index = pd.date_range(
                pd.Timestamp(start_ms, unit="ms", tz="UTC"),
                pd.Timestamp(end_ms, unit="ms", tz="UTC"),
                freq="h",
                inclusive="left",
                name="timestamp",
            )
            return pd.DataFrame(
                {
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "quote_volume": 100_000_000.0,
                },
                index=index,
            )

        def fetch_funding(
            self,
            symbol: str,
            start_ms: int,
            end_ms: int,
        ) -> pd.DataFrame:
            del symbol, end_ms
            start = pd.Timestamp(start_ms, unit="ms", tz="UTC")
            return pd.DataFrame(
                {"funding_rate": [0.0001, 0.0001]},
                index=pd.date_range(start, periods=2, freq="16h", name="timestamp"),
            )

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", MissingFundingClient)
    output = tmp_path / "download"

    exit_code = cli.main(
        [
            "download",
            "--config",
            str(CONFIG_PATH),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(output),
        ]
    )

    assert exit_code != 0
    assert not output.exists()


@pytest.mark.parametrize("missing_hour", ["leading", "trailing", "interior"])
def test_download_rejects_incomplete_hourly_coverage_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_hour: str,
) -> None:
    import crypto_mr.cli as cli

    class PartialPublicClient:
        def fetch_klines(
            self,
            symbol: str,
            start_ms: int,
            end_ms: int,
            interval: str = "1h",
        ) -> pd.DataFrame:
            index = pd.date_range(
                pd.Timestamp(start_ms, unit="ms", tz="UTC"),
                pd.Timestamp(end_ms, unit="ms", tz="UTC"),
                freq="h",
                inclusive="left",
                name="timestamp",
            )
            position = 0 if missing_hour == "leading" else -1 if missing_hour == "trailing" else 12
            index = index.delete(position)
            values = np.arange(len(index), dtype=float) + 100.0
            return pd.DataFrame(
                {
                    "open": values,
                    "high": values + 1.0,
                    "low": values - 1.0,
                    "close": values + 0.5,
                    "volume": np.ones(len(index)),
                    "quote_volume": np.full(len(index), 100_000_000.0),
                    "trades": np.full(len(index), 10),
                },
                index=index,
            )

        def fetch_funding(self, *args: object, **kwargs: object) -> pd.DataFrame:
            return pd.DataFrame(
                columns=["funding_rate"],
                index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
            )

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", PartialPublicClient)
    output = tmp_path / missing_hour

    exit_code = cli.main(
        [
            "download",
            "--config",
            str(CONFIG_PATH),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(output),
        ]
    )

    assert exit_code != 0
    assert not output.exists()


def test_download_rejects_empty_klines_without_complete_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    class EmptyPublicClient:
        def fetch_klines(self, *args: object, **kwargs: object) -> pd.DataFrame:
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume", "quote_volume", "trades"],
                index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
            )

        def fetch_funding(self, *args: object, **kwargs: object) -> pd.DataFrame:
            raise AssertionError("funding should not be fetched after empty klines")

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", EmptyPublicClient)
    output = tmp_path / "download"
    output.mkdir()

    exit_code = cli.main(
        [
            "download",
            "--config",
            str(CONFIG_PATH),
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-02",
            "--output",
            str(output),
        ]
    )

    assert exit_code != 0
    assert list(output.iterdir()) == []
    assert "empty" in capsys.readouterr().err.lower()


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2026/01/01", "2026-01-02"),
        ("2026-1-01", "2026-01-02"),
        ("2026-01-01T01:00:00", "2026-01-02"),
        ("2026-01-02", "2026-01-02"),
        ("2026-01-03", "2026-01-02"),
    ],
)
def test_download_rejects_invalid_or_non_increasing_dates_before_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: str,
    end: str,
) -> None:
    import crypto_mr.cli as cli

    def forbidden() -> object:
        raise AssertionError("invalid dates must fail before creating a client")

    monkeypatch.setattr("crypto_mr.data.BinancePublicClient", forbidden)

    assert (
        cli.main(
            [
                "download",
                "--config",
                str(CONFIG_PATH),
                "--start",
                start,
                "--end",
                end,
                "--output",
                str(tmp_path / "download"),
            ]
        )
        != 0
    )


def test_walk_forward_writes_final_period_baselines_and_json_safe_research_outputs(
    tmp_path: Path,
    cli_market_directory: Path,
    cli_market_data: MarketData,
    cli_backtest_result: BacktestResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crypto_mr.cli as cli

    index = cli_market_data.close.index
    split = WalkForwardSplit(
        train_start=index[0],
        train_end=index[10],
        validation_start=index[11],
        validation_end=index[23],
        test_start=index[24],
        test_end=index[-1],
    )
    report_result = slice_backtest_result(
        cli_backtest_result,
        split.test_start,
        split.test_end,
    )
    metrics = compute_metrics(report_result)
    candidate = CandidateEvaluation(
        params={"residual_hours": 24, "scale_hours": 72, "entry_z": 1.5},
        validation_metrics=metrics,
        validation_sharpe=float(metrics["sharpe"]),
        selection_score=float(metrics["sharpe"]),
        neighbor_median_sharpe=float(metrics["sharpe"]),
        stable=True,
        disqualified=False,
        disqualification_reason=None,
        selected=True,
        selection_reason="highest_stable_validation_sharpe",
    )
    walk_result = WalkForwardResult(
        folds=(
            WalkForwardFoldResult(
                split=split,
                candidates=(candidate,),
                selected_params=dict(candidate.params),
                test_metrics=metrics,
                test_result=report_result,
                warmup_result=cli_backtest_result,
            ),
        ),
        final_selected_params=dict(candidate.params),
        final_test_metrics=metrics,
    )
    calls: dict[str, object] = {}

    def fake_walk_forward(market_data: object, cfg: object) -> WalkForwardResult:
        calls["walk_mode"] = cfg.model.mode
        calls["market_data"] = market_data
        return walk_result

    def fake_baselines(
        market_data: object,
        cfg: object,
        *,
        primary_result: object,
        initial_equity: float = 10_000.0,
    ) -> dict[str, object]:
        calls["baseline_mode"] = cfg.model.mode
        calls["baseline_start"] = market_data.close.index[0]
        calls["baseline_end"] = market_data.close.index[-1]
        calls["primary"] = primary_result
        calls["initial_equity"] = initial_equity
        return {
            name: replace(
                cli_backtest_result,
                metadata={**cli_backtest_result.metadata, "baseline": name},
            )
            for name in BASELINES
        }

    monkeypatch.setattr("crypto_mr.walk_forward.run_walk_forward", fake_walk_forward)
    monkeypatch.setattr("crypto_mr.baselines.run_baselines", fake_baselines)
    output = tmp_path / "walk-forward"

    exit_code = cli.main(
        [
            "walk-forward",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    assert exit_code == 0
    assert calls["walk_mode"] == "off"
    assert calls["market_data"].close.equals(cli_market_data.close)
    assert calls["baseline_mode"] == "off"
    assert calls["baseline_start"] == split.train_start
    assert calls["baseline_end"] == split.test_end
    assert calls["primary"] is cli_backtest_result
    assert calls["initial_equity"] == 10_000.0
    for file_name in (
        "splits.csv",
        "candidate_scores.csv",
        "stability.csv",
        "selected_parameters.json",
        "test_metrics.json",
        "walk_forward.json",
        "baseline_metrics.json",
        "resolved_config.yaml",
        "run_manifest.json",
    ):
        assert (output / file_name).is_file(), file_name
    for path in output.rglob("*.json"):
        _strict_json(path)
    for file_name in BACKTEST_CSV_FILES:
        assert (output / "final_test" / file_name).is_file(), file_name
    for name in BASELINES:
        baseline_dir = output / "baselines" / name
        assert (baseline_dir / "metrics.json").is_file()
        for file_name in BACKTEST_CSV_FILES:
            assert (baseline_dir / file_name).is_file(), f"{name}/{file_name}"
    assert set(_strict_json(output / "baseline_metrics.json")) == set(BASELINES)
    manifest = _strict_json(output / "run_manifest.json")
    assert manifest["baseline_period"] == {
        "start": split.test_start.isoformat(),
        "end": split.test_end.isoformat(),
    }
    final_equity = pd.read_csv(output / "final_test" / "equity.csv")
    assert pd.Timestamp(final_equity.iloc[0]["timestamp"]) == split.test_start
    for name in BASELINES:
        baseline_equity = pd.read_csv(output / "baselines" / name / "equity.csv")
        assert pd.Timestamp(baseline_equity.iloc[0]["timestamp"]) == split.test_start


def test_walk_forward_omitted_mode_respects_cloud_config(
    tmp_path: Path,
    cli_market_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("cloud config must be rejected before walk-forward")

    monkeypatch.setattr("crypto_mr.walk_forward.run_walk_forward", forbidden)
    output = tmp_path / "walk-forward"

    exit_code = cli.main(
        [
            "walk-forward",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
        ]
    )

    assert exit_code != 0
    assert not output.exists()
    assert "effective model mode" in capsys.readouterr().err


def test_walk_forward_expected_runtime_failure_is_sanitized(
    tmp_path: Path,
    cli_market_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    sentinel = "WALK_FORWARD_RUNTIME_SECRET_MUST_NOT_BE_PRINTED"

    def fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError(sentinel)

    monkeypatch.setattr("crypto_mr.walk_forward.run_walk_forward", fail)
    output = tmp_path / "walk-forward"

    exit_code = cli.main(
        [
            "walk-forward",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    stderr = capsys.readouterr().err
    assert exit_code != 0
    assert not output.exists()
    assert stderr == "错误 [walk_forward_error]: Walk-forward 研究执行失败\n"
    assert sentinel not in stderr


def test_baseline_expected_runtime_failure_is_sanitized(
    tmp_path: Path,
    cli_market_directory: Path,
    cli_market_data: MarketData,
    cli_backtest_result: BacktestResult,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import crypto_mr.cli as cli

    sentinel = "BASELINE_RUNTIME_SECRET_MUST_NOT_BE_PRINTED"
    index = cli_market_data.close.index
    walk_result = SimpleNamespace(
        folds=(
            SimpleNamespace(
                split=SimpleNamespace(
                    train_start=index[0],
                    test_start=index[0],
                    test_end=index[-1],
                )
            ),
        ),
        final_selected_params={},
        final_test_result=cli_backtest_result,
        final_warmup_result=cli_backtest_result,
    )

    def fake_walk_forward(*args: object, **kwargs: object) -> object:
        return walk_result

    def fail_baselines(*args: object, **kwargs: object) -> object:
        raise RuntimeError(sentinel)

    monkeypatch.setattr(
        "crypto_mr.walk_forward.run_walk_forward",
        fake_walk_forward,
    )
    monkeypatch.setattr("crypto_mr.baselines.run_baselines", fail_baselines)
    output = tmp_path / "walk-forward"

    exit_code = cli.main(
        [
            "walk-forward",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            "off",
        ]
    )

    stderr = capsys.readouterr().err
    assert exit_code != 0
    assert not output.exists()
    assert stderr == "错误 [baseline_error]: 基准研究执行失败\n"
    assert sentinel not in stderr


@pytest.mark.parametrize("mode", ["cloud", "local"])
def test_walk_forward_rejects_unsupported_model_modes(
    tmp_path: Path,
    cli_market_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    import crypto_mr.cli as cli

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("unsupported model mode must fail before walk-forward")

    monkeypatch.setattr("crypto_mr.walk_forward.run_walk_forward", forbidden)
    output = tmp_path / mode

    exit_code = cli.main(
        [
            "walk-forward",
            "--config",
            str(CONFIG_PATH),
            "--data",
            str(cli_market_directory),
            "--output",
            str(output),
            "--model-mode",
            mode,
        ]
    )

    assert exit_code != 0
    assert not output.exists()
    assert "off" in capsys.readouterr().err


def _strict_json(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"invalid JSON constant: {value}")
        ),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
