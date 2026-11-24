# 数据资产目录使用说明

> **Document type:** dataset discovery and inventory guide  
> **Audience:** data owners, researchers and operators  
> **Generator:** `etl/build_dataset_asset_catalog.py`  
> **Output root:** `D:/tool/dataset/catalog`  
> **Reviewed:** 2026-11-23

## 入口

打开 [`D:/tool/dataset/catalog/index.html`](D:/tool/dataset/catalog/index.html)，可搜索资产名称、来源、目录和用途，按类别和质量状态筛选，并展开查看字段格式、生命周期、刷新节奏、点时限制和质量提示。

- `asset_catalog.json`：机器可读的当前资产清单。
- `asset_catalog.md`：适合代码评审、搜索和归档的表格快照。
- `index.html`：独立离线总览页，不依赖本地 Web 服务。
- `D:/tool/dataset/logs/catalog/asset_catalog.log`：最近生成日志。

清单按本机目录扫描元数据生成，列出 90 项数据目录/配置资产；扫描不打开或复制大行情文件，只读取文件名、大小、修改时间和少数小型 manifest。遇到目录读取上限时会标注扫描结果为下限。它是资产发现入口，不替代源文件质量审计、字段契约或训练数据校验。

## 状态解释

- **可用**：找到非空文件，且没有检测到零字节、临时文件或目录读取问题。它不表示逐日无缺口，也不保证字段完整。
- **需检查**：发现零字节文件、临时文件、极小文件、扫描受限或读取错误。请打开详情并沿目录中的现有日志/manifest 排查。
- **空/缺失**：目前目录没有可统计文件。区分“接口不支持”“任务失败”和“暂时未采集”，不要直接按损坏处理。
- **日期新鲜/数据较旧**：只对标记为日频更新的行情和快照按最近分区日期判断；其它历史和派生资产显示“时效未评估”。日期新鲜也不代表内容正确。
- **日期范围**：通常来自文件或目录名，不表示每天连续；财报采用报告期范围，公司行动采用抽查分区内的事件日期范围，并在口径字段中说明。

## 数据资产分层

目录把主要数据分成原始来源、历史行情、证券/行业参考、公司行动与财务、逐笔/分时、训练样本、推理输入、实验结果、运行状态、缓存和待分类目录。原始输入、可复算派生数据、研究产物与交易状态应保持不同生命周期。

核心训练来源中，`quant_data` 是按交易日保存的分钟行情及截面指标；`source_data/eastmoney/historical_reference` 提供 2018-01-02 起的历史证券/行业/股本/市值估值快照；`source_data/tdx/financial_facts` 有季度财务字段及质量清单；指数日分区和 `source_data/tdx/index_minute` 分开列示。BaoStock 日线样例只有前复权收盘价，不是完整 OHLCV。详细范围和字段口径以各数据集自己的 manifest、README 和生产脚本为准。

## 刷新

资产目录生成任务登记在调度管理器：工作日 23:00（Asia/Shanghai）运行，独立于行情任务成功状态，用于记录当天真实状态；超时 180 秒。目录扫描最多运行 90 秒，单一目录最多扫描 8 秒/200,000 个文件；达到上限会在资产上显示“扫描达到上限”。

手动刷新：

```powershell
$py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
$etl = 'D:/tool/pycharm_workspace/Hermes/etl/build_dataset_asset_catalog.py'
& $py $etl --root D:/tool/dataset --log-file D:/tool/dataset/logs/catalog/asset_catalog.log
```

调度失败必须保持失败状态；可查看调度任务日志及上述 ETL 日志。脚本只写入独立的 `dataset/catalog` 与 `dataset/logs/catalog`，不修改已有数据文件。

## 治理建议

新增正式数据集时，应补齐数据所有者、来源、字段/单位、交易日期与可用时间、复权口径、刷新频率、质量检查、训练用途和保留策略。长期运行的训练与回测产物应关联源版本、ETL 版本、样本/标签窗口及生成时间。历史财报重述、公司行动生效时间、停复牌和指数成分历史如果没有源端证据，应显式标记未知，不能从当前截面推断。
