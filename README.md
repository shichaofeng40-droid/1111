# 加密货币均值回归策略

这是一个加密货币量化策略研究项目：以均值回归作为主信号，以趋势动能作为辅助过滤器。

第一版面向 Binance USDT 永续合约，采用“7 个核心候选 + 2 个条件候选 + 1 个默认关闭实验候选”。实际交易池最多 7 个，只有通过流动性、市场相关性、残差均值回归、资金费率和数据质量检查的标的才能进入，不再为了凑满 10 个币而交易。

项目还预留了可关闭的大模型风险过滤层，用于分析新闻和重大事件。默认使用 DeepSeek 云端 API，并支持切换千问、本地 Qwen，以及在研究模式中使用 GPT 对照；任何模型故障都回退到纯规则策略。

## 当前状态

- 策略最终设计已确认。
- Codex 落地实施计划已编写。
- 暂无实盘交易代码。
- 后续将先实现回测，再考虑实盘。

## 文档

- [均值回归 + 趋势动能过滤策略设计](docs/superpowers/specs/2026-07-17-crypto-mean-reversion-momentum-design.md)
- [Codex 落地实施计划](docs/superpowers/plans/2026-07-17-crypto-mean-reversion-momentum-implementation.md)
