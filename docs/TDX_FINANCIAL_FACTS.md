# TDX 财务档案与财务事实表

> **Document type:** data-pipeline contract and operator guide  
> **Audience:** data-pipeline owners and operators  
> **Authoritative code:** `etl/tdx_financial_archive_backfill.py`, `etl/tdx_financial_facts.py`  
> **Reviewed:** 2026-11-22

## 数据来源

`easy_tdx` 的在线财务查询需要客户端本地财务表；在本机该接口返回缺少财务表的错误。Hermes 改用通达信官方公开 `gpcw*.zip` 财务归档端点：先核对官方清单里的文件大小和 MD5，再解析归档向量。该方式不依赖 QMT，也不依赖通达信客户端已有的 `vipdoc/cw` 文件。

当前可用报告期为 2017-03-31 至 2026-09-30，共 39 期。下载归档按报告期和 MD5 保存，历史版本不覆盖。

## 本地数据契约

```text
D:/tool/dataset/source_data/tdx/financial_http/<report_date>/<md5>/
    gpcw<report_date>.zip
    records.jsonl.gz
D:/tool/dataset/source_data/tdx/financial_http/current_manifest.json
D:/tool/dataset/source_data/tdx/financial_facts/<report_date>/<md5>/records.csv.gz
D:/tool/dataset/source_data/tdx/financial_facts/field_dictionary.json
D:/tool/dataset/source_data/tdx/financial_facts/manifest.json
D:/tool/dataset/source_data/tdx/financial_facts/quality_report.json
```

CSV 每个源记录一行，含证券代码、从代码推断的市场、报告期、由 FN314 解析的公告日、归档 MD5 和原始 FN1–FN658 数值。向量位置从零开始，FN1 对应第 0 项。字段字典由通达信量化平台公开文档提取；当前 658 个归档槽位中有 470 个能对应公开释义，未定义槽位保留 FN 编号。公开 API 文档的 FN5651–FN5658 是 API 扩展字段，没有对应的归档向量位置。

零值可能表示真实数值，也可能表示通达信归档中的空值；不要把所有零直接视为有效财务值。重复证券记录全部保留，并通过 `code_occurrence` 区分；`quality_report.json` 记录冲突字段、源行号和公告日缺失项。`market_from_code` 按代码前缀推断；归档市场字节未被用于补值。

这些文件是当前可下载的报告快照，不是完整的逐次公告与重述历史。公告日期可用于约束特征可用时点，但不能消除重述版本造成的 point-in-time 偏差。训练样本应保留证券和报告期键，并在下游明确处理重复行、缺失日期和零值语义。

## 回刷与日常例行

一次性回刷 2017 至当前年份：

```powershell
python etl\tdx_financial_archive_backfill.py --from-year 2017 --root D:\tool\dataset --log-file D:\tool\dataset\logs\tdx_financial_facts\archive_backfill.log
python etl\tdx_financial_facts.py --from-year 2017 --root D:\tool\dataset --archive-manifest D:\tool\dataset\source_data\tdx\financial_http\current_manifest.json --log-file D:\tool\dataset\logs\tdx_financial_facts\materialize.log
```

日常任务已注册到 [调度管理器](http://127.0.0.1:1000/)：`tdx-financial-archive-update` 在上海时区工作日 21:00 运行，依赖 `root`；`tdx-financial-facts-build` 在 21:30 运行，依赖归档更新任务。第二项只在归档更新成功后运行；失败时保留失败状态，不把不完整数据报告为成功。无需运行交易服务或访问账户。

例行成功后，检查 `manifest.json` 中 `verified_upstream` 和 `quality_report_current` 均为 `true`，以及对应报告期的 `archive_md5` 与来源归档一致。运行日志放在 `D:/tool/dataset/logs/tdx_financial_facts/`。
