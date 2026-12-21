# Hermes 文档变更记录

> **Document type:** documentation changelog
> **Audience:** maintainers, reviewers, agents
> **Reviewed:** 2026-11-17

文档变更记录采用 Keep a Changelog 风格。这里只记录文档和运行契约变化；产品行为变化应在代码变更和对应 ADR 中记录。

## [Unreleased]

### Added

- 增加项目级 `AGENTS.md`，定义 Agent 接手、开发、验证和生产安全边界。
- 增加 `docs/INDEX.md`，建立文档地图和单一事实源。
- 增加配置、运维、开发、数据契约和调度文档。
- 增加 Hermes 与 Hephaestus-Forge 边界、fail-closed 订单闸门两条 ADR。

### Changed

- 股票分钟任务按证券隔离精确复权因子缺口，记录当日成交状态并跳过缺因子证券，避免单只证券阻止当天其他证券文件发布。
- 分钟任务实际使用过滤后的复权证券名单，并对 TDX 空日历响应进行最多 3 次、间隔 2 秒的重试。
- Tushare 复权接口拒绝请求时，日志保留安全的失败分类，避免只暴露不明错误码或输出账号通知内容。
- 新上市证券在首个有成交日使用当日精确复权快照建立一次独立的本地首因子锚点。其他因子缺口按证券记录和跳过，不编造价格，也不阻断当天其余证券文件。

- 重写 README，改为线上执行服务的真实定位和安全入口。
- 重写架构文档、人工账户快照手册和调度说明。
- 将根目录 `scheduler.md` 保留为旧链接兼容入口。
- 将历史反转策略数据说明标记为 legacy，指向当前数据契约。
- 将订单账本目录改为 `[execution] order_store_dir` 的显式配置；缺失时启动失败并保持订单闸门关闭。

### Unchanged

- 没有修改账户值、生产数据或订单状态；订单账本路径仅增加了显式配置约束。
- 没有启动 QMT、计划任务、ETL 或交易策略。
