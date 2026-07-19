# 加密货币均值回归与趋势过滤研究系统

这是一个面向 Binance USDT 永续合约的双边量化研究项目。主逻辑是残差均值回归，趋势动能只负责过滤逆势交易和调整风险，不使用 KDJ、RSI、MACD 的指标堆叠。

项目提供公共行情下载、成本感知回测、可选事件模型风控和 `12/3/3` 月 walk-forward 评估。V1 无实盘入口，不包含私有 Binance API、账户查询、下单或撤单功能。

样本外目标夏普接近 1.4，不构成收益保证。

## 安装

要求 Python 3.12。

```bash
python -m pip install -e ".[dev]"
crypto-mr --help
```

帮助页应显示三个研究命令：

```text
download
backtest
walk-forward
```

## 策略边界

候选池不是固定交易池。系统每周一 `00:00 UTC` 使用该时点之前已经完成的 K 线重建交易池，最多选 7 个标的。

`universe.reference_candidates` 是独立的数据下载与参考池种子，不是可交易币池，也不是逐币信号参数。默认下载以下 16 个成熟、分散的 USDT 永续标的：

```text
BTCUSDT ETHUSDT BNBUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT TRXUSDT
LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT ETCUSDT NEARUSDT SUIUSDT
```

每周参考池的流动性排序和最多 15 个标的选择只在这个已经下载的种子内进行。用户可以调整种子，但它必须使用大写 USDT 永续符号、保持唯一、包含全部核心与条件候选，且数量不少于 `reference_minimum`。调整种子不会启用逐币参数或扩大交易候选边界。

核心候选：

```text
BTCUSDT
ETHUSDT
XRPUSDT
DOGEUSDT
LINKUSDT
SUIUSDT
LTCUSDT
```

条件候选：

```text
SOLUSDT
BNBUSDT
```

实验候选默认关闭：

```text
1000PEPEUSDT
```

动态准入同时检查：

- 上市历史至少 180 天。
- 最近 30 个完整 UTC 日的日成交额中位数至少 5000 万 USDT。
- 同期日成交额 P10 至少 2000 万 USDT。
- 缺失率不高于 0.5%。
- 与市场因子的相关性至少 0.75。
- 24 小时方差比小于 1。
- 呈均值回归特征的滚动窗口占比至少 60%。

实际合格标的少于 6 个时，系统停止新增仓位，不会为了凑数量强行交易。

## 信号与仓位

系统先用参考池收益中位数构造市场因子，再估计各币种相对市场的滚动 beta。价格残差经过 24 小时平滑和 72 小时尺度标准化形成 z-score：

- `z <= -1.5`：候选做多。
- `z >= 1.5`：候选做空。
- `|z| <= 0.3`：退出均值回归仓位。
- 最长持仓 48 小时。

24 小时与 96 小时移动平均用于趋势过滤。仓位按逆波动率配置，并受单币权重、单边持仓数、总敞口、净敞口、meme 集群和跳跃风控约束。资金费率过高时会缩减或阻止对应方向的新仓。

## 下载公共行情

`end` 是排他边界。下面命令下载 `[2024-01-01, 2026-07-01)` 的 1 小时 K 线和资金费率：

```bash
crypto-mr download \
  --config configs/research.yaml \
  --start 2024-01-01 \
  --end 2026-07-01 \
  --output data/raw
```

下载命令只使用 Binance 公共 `klines` 和 `fundingRate` 接口，不读取 Binance API key。下载范围是 `reference_candidates`、核心候选、条件候选以及显式开启的实验候选的去重并集。每个标的写入原子 Parquet 文件，根目录的 `manifest.json` 记录文件哈希、时间范围、行数和统一的 UTC 下载时间。每个标的必须从 `start` 到 `end - 1h` 形成无缺失、无重复的连续小时 K 线；后续研究命令会重新核对 manifest、SHA-256 和时间索引。

资金费率保留交易所原始的稀疏结算时间戳，不伪造成每小时结算。每条观测必须是有限值并落在对应小时 K 线索引上；首尾边界和任意相邻观测之间都不得超过固定的 12 小时。缺少官方结算的数据集会在发布前被拒绝。信号侧最多向前使用 12 小时的最近已公布费率，超时后停止新开或增加仓位并产生平仓目标；PnL 只在真实观测时间戳记账。

输出目录必须不存在或为空。任一标的下载失败、返回空 K 线、时间越界或面板不对齐时，命令返回非零状态，不会留下看似完整的数据目录。

## 单次回测

### 纯规则模式

建议先使用不调用模型的基线：

```bash
crypto-mr backtest \
  --config configs/research.yaml \
  --data data/raw \
  --output runs/rule-only \
  --model-mode off
```

`off` 模式不会创建模型 provider，也不会发出模型网络请求。

### 云端事件模型

配置默认使用 DeepSeek 云端模型，并按配置回退到千问和本地服务：

```bash
crypto-mr backtest \
  --config configs/research.yaml \
  --data data/raw \
  --events data/events.jsonl \
  --output runs/cloud-events \
  --model-mode cloud
```

可选环境变量名称：

```text
DEEPSEEK_API_KEY
DASHSCOPE_API_KEY
OPENAI_API_KEY
```

配置选择 `openai` 时，GPT 只作为研究对照。密钥不写入 YAML、结果目录、模型审计或模型缓存。provider 返回的自由文本理由不会发布，只在 `model_actions.csv` 和缓存中保留带固定前缀的 SHA-256 指纹。`event_type` 只允许 `exchange`、`regulatory`、`security`、`unlock`、`project`、`market`、`other` 七类，未知分类会使该 provider 结果失效并安全回退。

缓存位于输出目录同级的 `.crypto-mr-cache/model_cache.jsonl`，可供多个研究运行复用，但不属于任何已发布结果目录。缓存按模型模式、有序 provider 名称/模型/提示版本以及动作 schema 版本隔离；只有完全相同的设置和事件才能复用。缺少当前版本标记或包含不安全字段的旧记录会被原子移除。没有新事件时，系统不会为了“保持智能”而反复调用 API；仍在 `valid_until` 内的安全动作会从本地状态继续生效。

事件文件采用严格 JSONL，每个非空行必须是一个 JSON object，`NaN`、`Infinity` 和 `-Infinity` 会被拒绝。事件发布时间还会在回测事件排程层重新验证，晚于当前时点的事件不能影响决策。

### 本地模型

本地模式要求先单独启动 OpenAI-compatible MLX 服务。服务地址和模型名从配置中的 `local_base_url`、`local_model` 读取，默认地址为 `http://127.0.0.1:8080/v1`。

```bash
crypto-mr backtest \
  --config configs/research.yaml \
  --data data/raw \
  --events data/events.jsonl \
  --output runs/local-events \
  --model-mode local
```

Mac mini M4 16GB 更适合运行量化规则与中小型本地模型风控，不建议让本地大模型直接生成连续仓位或自由改写策略参数。模型层只能执行 `block_new`、同向减仓或 `neutral` 等受限动作；失败时回退到纯规则逻辑。

## Walk-forward

默认研究方式：

```bash
crypto-mr walk-forward \
  --config configs/research.yaml \
  --data data/raw \
  --output runs/walk-forward \
  --model-mode off
```

当前 walk-forward 明确只接受有效模式 `off`。省略参数时沿用 YAML 配置；若配置为 `cloud` 或 `local`，命令会明确报错。显式传入 `--model-mode off` 可以只为本次运行覆盖配置，避免把未纳入历史事件的数据静默忽略。

评估采用：

- 12 个完整月训练可见区间。
- 3 个完整月验证选参。
- 3 个完整月未触碰测试。
- 全局 27 组简单参数网格，不做逐币参数。
- 稳定性硬门槛和破产候选淘汰；存在合格但没有稳定候选时明确失败，不回退到不稳定参数。
- 最终测试期只执行一次。

五个基准与最终主策略使用相同的 `train_start..test_end` 可见历史执行，确保上市、币池和信号都有相同预热；随后主策略和所有基准统一切片到 `test_start..test_end` 才计算指标和写入产物：

```text
equal_weight_buy_hold
btc_eth_buy_hold
random_long_short_same_turnover
mean_reversion_without_trend_filter
trend_filter_without_mean_reversion
```

随机多空基准使用固定种子，并根据实际成交结果校准到主策略换手率。无法在误差边界内匹配时会明确失败。
`mean_reversion_without_trend_filter` 同时移除逐币趋势缩放和 BTC/ETH 全市场趋势压力，主策略逻辑保持不变。

## 回测输出

每次运行必须写入一个新目录。已存在的非空目录会被拒绝。结果先在同级临时目录构建，只有全部成功后才原子发布。

单次回测包含：

| 文件 | 内容 |
| --- | --- |
| `equity.csv` | 每小时权益 |
| `cash.csv` | 每小时现金 |
| `quantities.csv` | 每小时实际数量 |
| `weights.csv` | 每小时实际权重 |
| `target_weights.csv` | 收盘决策产生、等待下一开盘执行的目标权重 |
| `trades.csv` | 成交、费用和滑点 |
| `funding.csv` | 资金费率现金流 |
| `universe.csv` | 按 `timestamp + symbol` 展开的参考池、活跃池和数据健康状态 |
| `rejected_orders.csv` | 缺价、约束或其他拒单 |
| `event_audit.csv` | 事件接受与拒绝原因 |
| `model_actions.csv` | 最终生效的受限风险动作 |
| `model_audit.csv` | provider、模型、提示版本、输入哈希、校验和失败路径 |
| `account_events.csv` | 账户终止和保守核销事件 |
| `pnl.csv` | 逐时、逐币、逐方向 PnL 组成 |
| `symbol_pnl.csv` | 逐币 PnL 矩阵 |
| `market_returns.csv` | 用于 beta 审计的市场收益 |
| `metrics.json` | 15 项核心指标、beta、集中度、破产和 PnL 对账 |
| `resolved_config.yaml` | 本次实际配置和模型模式，不含 key 值 |
| `run_manifest.json` | UTC 创建时间、命令、输入 manifest 哈希、版本、commit 和终止状态 |

空账本也会保留表头，便于自动化读取。所有 JSON 都禁止 `NaN` 和 `Infinity`。
CLI 只向标准错误输出稳定错误代码和受控说明，不回显网络响应、provider
自由文本、事件正文或密钥值；程序断言等内部错误不会被当作普通用户错误吞掉。

walk-forward 额外包含：

- `splits.csv`
- `candidate_scores.csv`
- `stability.csv`
- `selected_parameters.json`
- `test_metrics.json`
- `walk_forward.json`
- `baseline_metrics.json`
- `final_test/` 下的完整主策略审计
- `baselines/<name>/` 下五个基准的完整审计

## 时间、成本与破产语义

K 线索引表示开盘时刻。标记为 `t` 的 1 小时 K 线只有在该小时结束时才完整可见，因此：

1. `t` 收盘后计算信号和目标权重。
2. 目标最早在 `t+1` 开盘成交。
3. 周一币池重建只读取严格早于重建时点的数据。
4. 新闻动作只能使用 `published_at <= 当前时点` 的事件。

回测显式计入 taker 费用、不利滑点和资金费率。缺少已持仓标的的必要价格、盘中最坏权益耗尽或账户权益非正时，系统执行保守核销并终止，后续权益保持为零，不允许账户“复活”。

这些规则使结果更接近可执行研究，但仍不等于实盘成交质量。延迟、盘口深度、交易所故障、限价单排队、ADL、保证金档位和监管变化都可能造成更差结果。

## 验证

```bash
python -m pytest tests/test_cli.py -q
python -m pytest tests/test_data.py tests/test_metrics.py -q
python -m ruff check src tests
python -m ruff format --check src tests
git diff --check
```

设计与实施计划：

- [策略设计](docs/superpowers/specs/2026-07-17-crypto-mean-reversion-momentum-design.md)
- [实施计划](docs/superpowers/plans/2026-07-17-crypto-mean-reversion-momentum-implementation.md)

## 风险声明

本项目仅用于研究和软件验证，不构成投资建议、交易建议或收益承诺。加密货币永续合约具有高波动、杠杆、流动性、资金费率、交易所和模型风险。历史回测、walk-forward 和任何模型输出都不能证明未来收益。V1 无实盘下单入口。
