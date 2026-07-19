from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    import pandas as pd

    from crypto_mr.artifacts import AtomicOutputDirectory
    from crypto_mr.config import AppConfig
    from crypto_mr.types import MarketData
    from crypto_mr.walk_forward import WalkForwardResult


MODEL_MODES = ("off", "cloud", "local")
T = TypeVar("T")


class CliError(ValueError):
    def __init__(self, code: str, safe_message: str) -> None:
        super().__init__(safe_message)
        self.code = code
        self.safe_message = safe_message


class CliExternalError(CliError):
    pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crypto-mr",
        description="可复现的加密货币均值回归研究工具",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="下载 Binance 公共市场数据")
    download.add_argument("--config", required=True, type=Path)
    download.add_argument("--start", required=True)
    download.add_argument("--end", required=True)
    download.add_argument("--output", required=True, type=Path)
    download.set_defaults(handler=_download)

    backtest = commands.add_parser("backtest", help="运行单次历史回测")
    _add_research_arguments(backtest, default_model_mode=None)
    backtest.add_argument("--events", type=Path)
    backtest.set_defaults(handler=_backtest)

    walk_forward = commands.add_parser("walk-forward", help="运行滚动样本外评估")
    _add_research_arguments(walk_forward, default_model_mode=None)
    walk_forward.set_defaults(handler=_walk_forward)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except CliError as error:
        print(f"错误 [{error.code}]: {error.safe_message}", file=sys.stderr)
        return 1


def _add_research_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_model_mode: str | None,
) -> None:
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model-mode",
        choices=MODEL_MODES,
        default=default_model_mode,
    )


def _call_with_cli_error(
    operation: Callable[[], T],
    *,
    errors: tuple[type[Exception], ...],
    code: str,
    message: str,
) -> T:
    try:
        return operation()
    except errors as error:
        raise CliError(code, message) from error


def _load_cli_config(path: Path) -> AppConfig:
    import yaml

    from crypto_mr.config import load_config

    return _call_with_cli_error(
        lambda: load_config(path),
        errors=(OSError, ValueError, yaml.YAMLError),
        code="config_error",
        message="配置文件校验失败",
    )


def _load_cli_market(path: Path) -> MarketData:
    from crypto_mr.data import load_market_directory

    return _call_with_cli_error(
        lambda: load_market_directory(path),
        errors=(OSError, ValueError),
        code="data_error",
        message="本地市场数据校验失败",
    )


@contextmanager
def _output_directory(
    destination: Path,
) -> Iterator[tuple[AtomicOutputDirectory, Path]]:
    from crypto_mr.artifacts import AtomicOutputDirectory

    transaction = AtomicOutputDirectory(destination)
    try:
        temporary = transaction.__enter__()
    except (OSError, ValueError) as error:
        raise CliError(
            "output_error",
            "输出目录校验或写入失败",
        ) from error
    try:
        yield transaction, temporary
    except BaseException:
        transaction.__exit__(*sys.exc_info())
        raise
    else:
        transaction.__exit__(None, None, None)


def _write_cli_output(operation: Callable[[], None]) -> None:
    _call_with_cli_error(
        operation,
        errors=(OSError, ValueError),
        code="output_error",
        message="输出目录校验或写入失败",
    )


def _commit_cli_output(transaction: AtomicOutputDirectory) -> None:
    _write_cli_output(transaction.commit)


def _download(args: argparse.Namespace) -> int:
    import pandas as pd

    from crypto_mr.data import (
        BinancePublicClient,
        validate_hourly_frame,
        write_market_directory,
    )

    start = _utc_date(args.start, "start")
    end = _utc_date(args.end, "end")
    if start >= end:
        raise CliError("invalid_date_range", "start 必须早于 end，且 end 为排他边界")
    config = _load_cli_config(args.config)
    symbols = _download_symbols(config)
    downloaded_at = pd.Timestamp.now(tz="UTC")
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)

    with _output_directory(args.output) as (transaction, temporary):
        client = BinancePublicClient()
        expected_index: pd.DatetimeIndex | None = None
        for symbol in symbols:
            klines = _retry_public_fetch(
                lambda symbol=symbol: client.fetch_klines(
                    symbol,
                    start_ms,
                    end_ms,
                    interval="1h",
                )
            )
            if klines.empty:
                raise CliError("empty_klines", "kline download is empty")
            _call_with_cli_error(
                lambda: (
                    validate_hourly_frame(klines),
                    _validate_hourly_coverage(
                        klines.index,
                        start,
                        end,
                        f"{symbol} klines",
                    ),
                ),
                errors=(ValueError,),
                code="download_data_error",
                message="下载市场数据校验失败",
            )
            if expected_index is None:
                expected_index = klines.index
            elif not expected_index.equals(klines.index):
                raise CliError(
                    "download_data_error",
                    "下载市场数据校验失败",
                )

            funding = _retry_public_fetch(
                lambda symbol=symbol: client.fetch_funding(symbol, start_ms, end_ms)
            )
            _call_with_cli_error(
                lambda: _validate_download_bounds(
                    funding.index,
                    start,
                    end,
                    f"{symbol} funding",
                ),
                errors=(ValueError,),
                code="download_data_error",
                message="下载市场数据校验失败",
            )
            _write_cli_output(
                lambda: write_market_directory(
                    temporary,
                    symbol,
                    klines,
                    funding,
                    downloaded_at=downloaded_at,
                )
            )
        _load_cli_market(temporary)
        _commit_cli_output(transaction)
    return 0


def _backtest(args: argparse.Namespace) -> int:
    from crypto_mr.artifacts import (
        write_backtest_artifacts,
        write_json,
        write_yaml,
    )
    from crypto_mr.backtest import run_backtest
    from crypto_mr.model_filter import ModelRiskService
    from crypto_mr.model_filter.providers import create_providers

    config = _resolved_config(args.config, args.model_mode)
    events = _load_events(args.events)
    with _output_directory(args.output) as (transaction, temporary):
        market_data = _load_cli_market(args.data)
        model_service = None
        if config.model.mode != "off":
            providers = _call_with_cli_error(
                lambda: create_providers(config.model, environment="research"),
                errors=(OSError, ValueError, RuntimeError),
                code="model_error",
                message="事件模型初始化失败",
            )
            model_service = _call_with_cli_error(
                lambda: ModelRiskService(
                    config.model,
                    providers,
                    cache_path=_model_cache_path(args.output),
                ),
                errors=(OSError, ValueError, RuntimeError),
                code="model_error",
                message="事件模型初始化失败",
            )
        result = _call_with_cli_error(
            lambda: run_backtest(
                market_data,
                config,
                events=events,
                model_service=model_service,
            ),
            errors=(OSError, ValueError, RuntimeError),
            code="backtest_error",
            message="回测研究执行失败",
        )
        symbols = tuple(str(symbol) for symbol in market_data.close.columns)

        def write_outputs() -> None:
            write_backtest_artifacts(temporary, result, symbols)
            write_yaml(
                temporary / "resolved_config.yaml",
                config.model_dump(mode="json"),
            )
            write_json(
                temporary / "run_manifest.json",
                _run_manifest(
                    command="backtest",
                    data_path=args.data,
                    model_mode=config.model.mode,
                    terminal=_terminal_manifest(result),
                ),
            )

        _write_cli_output(write_outputs)
        _commit_cli_output(transaction)
    return 0


def _walk_forward(args: argparse.Namespace) -> int:
    from crypto_mr.artifacts import write_json, write_yaml
    from crypto_mr.baselines import run_baselines
    from crypto_mr.metrics import slice_backtest_result
    from crypto_mr.walk_forward import run_walk_forward

    config = _resolved_config(args.config, args.model_mode)
    if config.model.mode != "off":
        raise CliError(
            "unsupported_model_mode",
            "walk-forward effective model mode 必须为 off；"
            "当前不接受事件模型，可显式使用 --model-mode off 覆盖研究配置",
        )
    with _output_directory(args.output) as (transaction, temporary):
        market_data = _load_cli_market(args.data)

        def run_research() -> tuple[object, object, AppConfig, MarketData]:
            result = run_walk_forward(market_data, config)
            final_fold = result.folds[-1]
            selected_config = _selected_config(config, result.final_selected_params)
            final_market = _slice_market_data(
                market_data,
                final_fold.split.train_start,
                final_fold.split.test_end,
            )
            return result, final_fold, selected_config, final_market

        result, final_fold, selected_config, final_market = _call_with_cli_error(
            run_research,
            errors=(OSError, ValueError, RuntimeError),
            code="walk_forward_error",
            message="Walk-forward 研究执行失败",
        )

        def run_final_baselines() -> dict[str, object]:
            warmup_baselines = run_baselines(
                final_market,
                selected_config,
                primary_result=result.final_warmup_result,
            )
            return {
                name: slice_backtest_result(
                    baseline,
                    final_fold.split.test_start,
                    final_fold.split.test_end,
                )
                for name, baseline in warmup_baselines.items()
            }

        baselines = _call_with_cli_error(
            run_final_baselines,
            errors=(OSError, ValueError, RuntimeError),
            code="baseline_error",
            message="基准研究执行失败",
        )

        def write_outputs() -> None:
            _write_walk_forward_artifacts(
                temporary,
                result,
                baselines,
                final_market,
            )
            write_yaml(
                temporary / "resolved_config.yaml",
                selected_config.model_dump(mode="json"),
            )
            write_json(
                temporary / "run_manifest.json",
                {
                    **_run_manifest(
                        command="walk-forward",
                        data_path=args.data,
                        model_mode=config.model.mode,
                        terminal=_terminal_manifest(result.final_test_result),
                    ),
                    "baseline_period": {
                        "start": final_fold.split.test_start.isoformat(),
                        "end": final_fold.split.test_end.isoformat(),
                    },
                    "baseline_statuses": {
                        name: baseline.status for name, baseline in baselines.items()
                    },
                },
            )

        _write_cli_output(write_outputs)
        _commit_cli_output(transaction)
    return 0


def _write_walk_forward_artifacts(
    root: Path,
    result: WalkForwardResult,
    baselines: dict[str, object],
    final_market: MarketData,
) -> None:
    import pandas as pd

    from crypto_mr.artifacts import (
        write_backtest_artifacts,
        write_frame,
        write_json,
    )
    from crypto_mr.baselines import BASELINES
    from crypto_mr.metrics import compute_metrics

    split_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    stability_rows: list[dict[str, object]] = []
    selected_folds: list[dict[str, object]] = []
    for fold_number, fold in enumerate(result.folds, start=1):
        split_rows.append({"fold": fold_number, **fold.split.to_dict()})
        selected_folds.append(
            {
                "fold": fold_number,
                "selected_params": dict(fold.selected_params),
            }
        )
        for candidate in fold.candidates:
            base = {
                "fold": fold_number,
                **candidate.params,
                "validation_sharpe": candidate.validation_sharpe,
                "selection_score": candidate.selection_score,
                "neighbor_median_sharpe": candidate.neighbor_median_sharpe,
                "stable": candidate.stable,
                "disqualified": candidate.disqualified,
                "disqualification_reason": candidate.disqualification_reason,
                "selected": candidate.selected,
                "selection_reason": candidate.selection_reason,
            }
            metrics = {
                f"validation_{key}": _csv_value(value)
                for key, value in candidate.validation_metrics.items()
            }
            candidate_rows.append({**base, **metrics})
            stability_rows.append(base)

    write_frame(root / "splits.csv", pd.DataFrame(split_rows))
    write_frame(root / "candidate_scores.csv", pd.DataFrame(candidate_rows))
    write_frame(root / "stability.csv", pd.DataFrame(stability_rows))
    write_json(
        root / "selected_parameters.json",
        {
            "folds": selected_folds,
            "final": result.final_selected_params,
        },
    )
    write_json(root / "test_metrics.json", result.final_test_metrics)
    write_json(root / "walk_forward.json", result.to_dict())

    symbols = tuple(str(symbol) for symbol in final_market.close.columns)
    write_backtest_artifacts(root / "final_test", result.final_test_result, symbols)
    baseline_metrics: dict[str, object] = {}
    for name in BASELINES:
        if name not in baselines:
            raise ValueError(f"walk-forward baseline is missing: {name}")
        baseline = baselines[name]
        baseline_metrics[name] = compute_metrics(baseline)
        write_backtest_artifacts(root / "baselines" / name, baseline, symbols)
    write_json(root / "baseline_metrics.json", baseline_metrics)


def _resolved_config(path: Path, model_mode: str | None) -> AppConfig:
    config = _load_cli_config(path)
    if model_mode is None:
        return config
    return config.model_copy(update={"model": config.model.model_copy(update={"mode": model_mode})})


def _selected_config(
    config: AppConfig,
    params: dict[str, float | int],
) -> AppConfig:
    return config.model_copy(update={"signal": config.signal.model_copy(update=dict(params))})


def _download_symbols(config: AppConfig) -> tuple[str, ...]:
    configured = [
        *config.universe.reference_candidates,
        *config.universe.core,
        *config.universe.conditional,
    ]
    if config.universe.experimental_enabled:
        configured.extend(config.universe.experimental)
    return tuple(dict.fromkeys(configured))


def _utc_date(value: str, field: str) -> pd.Timestamp:
    import pandas as pd

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
        raise CliError("invalid_iso_date", f"{field} 必须严格使用 YYYY-MM-DD")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError as error:
        raise CliError("invalid_iso_date", f"{field} 必须严格使用 YYYY-MM-DD") from error
    return pd.Timestamp(parsed, tz="UTC")


def _validate_download_bounds(
    index: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    label: str,
) -> None:
    import pandas as pd

    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC":
        raise ValueError(f"{label} timestamps must be UTC")
    if not index.empty and ((index < start).any() or (index >= end).any()):
        raise ValueError(f"{label} violates the end-exclusive download range")


def _validate_hourly_coverage(
    index: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    label: str,
) -> None:
    import pandas as pd

    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC":
        raise ValueError(f"{label} timestamps must be UTC")
    expected = pd.date_range(
        start,
        end,
        freq="h",
        inclusive="left",
        name=index.name,
    )
    if not index.equals(expected):
        raise ValueError(f"{label} must exactly cover [start, end) with contiguous hourly bars")


def _retry_public_fetch(operation: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    import httpx

    for attempt in range(2):
        try:
            return operation()
        except httpx.HTTPStatusError as error:
            retryable = error.response.status_code == 429 or error.response.status_code >= 500
            if attempt or not retryable:
                raise CliExternalError(
                    "external_error",
                    "公共市场数据请求失败",
                ) from error
        except (httpx.HTTPError, OSError, RuntimeError) as error:
            raise CliExternalError(
                "external_error",
                "公共市场数据请求失败",
            ) from error
    raise AssertionError("unreachable")


def _load_events(path: Path | None) -> list[dict[str, object]]:
    if path is None:
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise CliError(
            "events_error",
            "events JSONL 读取失败",
        ) from error
    events: list[dict[str, object]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(
                line,
                parse_constant=lambda constant: _reject_json_constant(
                    constant,
                    line_number,
                ),
            )
        except json.JSONDecodeError as error:
            raise CliError(
                "invalid_events",
                f"events JSONL 第 {line_number} 行不是有效 JSON",
            ) from error
        if not isinstance(value, dict):
            raise CliError(
                "invalid_events",
                f"events JSONL 第 {line_number} 行必须是 JSON object",
            )
        events.append(value)
    return events


def _reject_json_constant(constant: str, line_number: int) -> None:
    raise CliError(
        "invalid_events",
        f"events JSONL 第 {line_number} 行包含非法 JSON 常量: {constant}",
    )


def _slice_market_data(
    market_data: MarketData,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> MarketData:
    from crypto_mr.types import MarketData

    fields = {}
    for name in (
        "open",
        "high",
        "low",
        "close",
        "quote_volume",
        "funding_rate",
    ):
        frame = getattr(market_data, name)
        fields[name] = frame.loc[(frame.index >= start) & (frame.index <= end)].copy()
    return MarketData(**fields)


def _run_manifest(
    *,
    command: str,
    data_path: Path,
    model_mode: str,
    terminal: dict[str, object],
) -> dict[str, object]:
    import pandas as pd

    return {
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "command": command,
        "input_manifest_sha256": _sha256(Path(data_path) / "manifest.json"),
        "model_mode": model_mode,
        "package_version": _package_version(),
        "git_commit": _git_commit(),
        "terminal": terminal,
    }


def _terminal_manifest(result: object) -> dict[str, object]:
    import pandas as pd

    timestamp = getattr(result, "termination_timestamp", None)
    return {
        "status": getattr(result, "status", "unknown"),
        "bankrupt": bool(getattr(result, "bankrupt", False)),
        "termination_reason": getattr(result, "termination_reason", None),
        "termination_timestamp": pd.Timestamp(timestamp).isoformat() if timestamp else None,
    }


def _package_version() -> str:
    try:
        return metadata.version("crypto-mr")
    except metadata.PackageNotFoundError:
        return "unknown"


def _git_commit() -> str:
    repository = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv_value(value: object) -> object:
    from crypto_mr.artifacts import json_ready

    ready = json_ready(value)
    if isinstance(ready, (dict, list)):
        return json.dumps(ready, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return ready


def _model_cache_path(output: Path) -> Path:
    return output.parent / ".crypto-mr-cache" / "model_cache.jsonl"


if __name__ == "__main__":
    raise SystemExit(main())
