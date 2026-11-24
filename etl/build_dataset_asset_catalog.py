"""Build a searchable, local inventory of the datasets under D:/tool/dataset.

Usage (PowerShell):
  $py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
  $etl = 'D:/tool/pycharm_workspace/Hermes/etl/build_dataset_asset_catalog.py'
  # Refresh the catalog manually.
  & $py $etl --root D:/tool/dataset
  # The generated overview is D:/tool/dataset/catalog/index.html.
  # Machine-readable inventory: D:/tool/dataset/catalog/asset_catalog.json
  # Markdown inventory: D:/tool/dataset/catalog/asset_catalog.md

The scanner reads file names, sizes, timestamps and selected small manifests.
It does not open or copy the large market-data files. Empty files and temporary
files are reported as review flags instead of being silently counted as usable.
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


LOG = logging.getLogger("dataset_asset_catalog")
CHINA = timezone(timedelta(hours=8))
DATE_RE = re.compile(r"(?<!\d)(20\d{6})(?!\d)")
ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2})-(\d{2})-(\d{2})(?!\d)")
MAX_FILES_PER_ASSET = 200_000
MAX_SECONDS_PER_ASSET = 8.0
MAX_TOTAL_SECONDS = 90.0


ROOT_METADATA: dict[str, dict[str, Any]] = {
    "quant_data": {
        "category": "核心行情",
        "title": "A 股分钟行情与截面指标",
        "source": "TDX 行情 + 东方财富历史估值",
        "description": "按交易日保存的全市场股票分钟数据；每个证券含分钟记录及截面指标 i。",
        "use": "分钟级特征、行情回测与当日估值截面。",
        "fields": "JSONL；常见记录含 i（市值/行业/PE/PB）与 d（分钟 OHLCV、成交额等）。具体单位以生产脚本和文件样例为准。",
        "cadence": "交易日收盘后",
        "lifecycle": "生产数据",
        "pit": "截面估值须结合当日来源与可用时间；前复权分钟价格可能随后续公司行动变化。",
        "core": True,
    },
    "daily_price_cache": {
        "category": "行情缓存",
        "title": "日线 close/volume 数组缓存",
        "source": "本地计算/导入缓存，原始来源需结合生成脚本确认",
        "description": "以交易日 dates.json 对齐的 close 和 volume 数组，按证券代码保存。",
        "use": "快速读取日线特征；不替代来源明确、版本化的原始行情。",
        "fields": "dates.json + close/*.npy + volume/*.npy；复权口径以缓存生产脚本为准。",
        "cadence": "缓存刷新，按实际修改时间检查",
        "lifecycle": "缓存",
        "pit": "需确认 close 的复权口径和生成时间。",
        "core": False,
    },
    "baostock_qfq_daily_2017_2021": {
        "category": "历史行情",
        "title": "BaoStock 日线前复权收盘价",
        "source": "BaoStock",
        "description": "按证券保存的历史日线 CSV；抽样文件字段为 date、code、close、adjustflag，调整标记为 2。",
        "use": "可补充历史日收盘价；不能当作完整日线 OHLCV。",
        "fields": "CSV: date, code, close, adjustflag。",
        "cadence": "历史静态数据",
        "lifecycle": "原始历史数据",
        "pit": "样例覆盖 2017-01-03 至 2021-12-31；逐证券覆盖仍需单独核验。",
        "core": True,
    },
    "a_share_metadata": {
        "category": "证券与行业参考",
        "title": "历史证券名称与行业快照",
        "source": "BaoStock 历史快照",
        "description": "按日期保存的证券名称与行业分类快照。",
        "use": "历史证券池、名称变化和行业截面分析。",
        "fields": "JSONL；常见字段含 asof_date、code、name、industry、industry_classification。",
        "cadence": "历史快照，覆盖不连续",
        "lifecycle": "历史参考数据",
        "pit": "快照目录存在缺口；逐日覆盖以日期审计结果为准。",
        "core": True,
    },
    "kpl_data": {
        "category": "题材与事件",
        "title": "题材/龙虎榜等日期分区数据",
        "source": "本地采集脚本，来源按子目录检查",
        "description": "按日期目录保存的题材、异动或股东相关数据。",
        "use": "事件特征与主题研究；需按子目录确认具体口径。",
        "fields": "多种 JSON/CSV 文件，子目录和 schema 不统一。",
        "cadence": "按子目录的采集任务",
        "lifecycle": "事件数据",
        "pit": "文件日期不一定是事件首次可见时间；零字节/极小文件会标记检查。",
        "core": False,
    },
    "northbound_data": {
        "category": "资金与持仓参考",
        "title": "北向交易资格证券列表",
        "source": "本地采集来源待补充",
        "description": "目前检测到资格证券列表文件。",
        "use": "证券筛选条件；当前文件不是历史北向资金流序列。",
        "fields": "JSON 文件，具体字段以内容契约为准。",
        "cadence": "按实际刷新时间检查",
        "lifecycle": "参考数据",
        "pit": "单个当前列表不能代表历史资格变化。",
        "core": False,
    },
    "feature_data": {
        "category": "训练样本与特征",
        "title": "训练标签/特征数据",
        "source": "本地特征生产任务",
        "description": "按日期生成的训练样本或目标文件。",
        "use": "模型训练与验证；应关联生产代码版本和标签定义。",
        "fields": "JSONL/JSON；目录内可有统计清单。",
        "cadence": "由训练数据任务决定",
        "lifecycle": "派生数据",
        "pit": "确认样本时间、标签窗口、泄漏控制及生成版本。",
        "core": False,
    },
    "feature_data_part1": {
        "category": "训练样本与特征",
        "title": "历史训练样本分片",
        "source": "本地特征生产任务",
        "description": "按日期保存的训练样本分片，可能含临时文件。",
        "use": "模型训练；使用前核对临时文件和重复日期。",
        "fields": "JSONL 等日期分区文件。",
        "cadence": "历史分片",
        "lifecycle": "派生数据",
        "pit": "目录中存在 .tmp 文件时标记为待检查。",
        "core": False,
    },
    "train_data": {
        "category": "训练样本与特征",
        "title": "清洗后的训练输入",
        "source": "本地训练数据准备任务",
        "description": "按日期保存的清洗后文本/结构化样本。",
        "use": "训练输入；字段和标签契约需与生成脚本对应。",
        "fields": "文本/CSV 等，依文件后缀和生产者而定。",
        "cadence": "历史静态数据",
        "lifecycle": "派生数据",
        "pit": "请以训练工程的数据版本说明为准。",
        "core": False,
    },
    "train_data_old": {
        "category": "实验与旧版本",
        "title": "旧版训练数据副本",
        "source": "历史生成任务",
        "description": "历史训练数据目录；当前权威版本待确认。",
        "use": "仅在确认版本与 schema 后用于复现。",
        "fields": "多种格式。",
        "cadence": "静态/旧版本",
        "lifecycle": "旧版本",
        "pit": "不应默认与当前 train_data 混用。",
        "core": False,
    },
    "train_data_test": {
        "category": "实验与旧版本",
        "title": "测试训练数据",
        "source": "测试/验证任务",
        "description": "测试数据目录，不应默认作为正式训练集。",
        "use": "验证脚本与格式。",
        "fields": "多种格式。",
        "cadence": "测试数据",
        "lifecycle": "测试",
        "pit": "与正式训练数据分开使用。",
        "core": False,
    },
    "infer_data": {
        "category": "推理输入",
        "title": "推理行情输入文件",
        "source": "本地推理准备任务",
        "description": "按日期保存的推理行情或截面数据。",
        "use": "模型推理输入；核对数据日期和模型版本。",
        "fields": "通常为量价 JSON 文件。",
        "cadence": "交易日",
        "lifecycle": "派生输入",
        "pit": "以文件日期和模型使用记录为准。",
        "core": False,
    },
    "auto_research": {
        "category": "实验与旧版本",
        "title": "自动研究与实验产物",
        "source": "研究/回测任务",
        "description": "包含实验运行、候选策略、论文资料和阶段性 CSV 数据。",
        "use": "实验复现；不能直接视为生产训练资产。",
        "fields": "多种格式，按子目录各自管理。",
        "cadence": "实验驱动",
        "lifecycle": "实验",
        "pit": "只保留目录级摘要，不扫描或读取实验文件内容。",
        "core": False,
        "samples": False,
    },
    "strategy_positions": {
        "category": "交易状态",
        "title": "策略持仓与订单状态",
        "source": "Hermes 实盘运行状态",
        "description": "策略运行状态和交易审计数据，不属于通用训练样本。",
        "use": "运行、对账与审计；禁止按缓存处理。",
        "fields": "依策略状态文件和 SQLite 账本。",
        "cadence": "实盘运行期间更新",
        "lifecycle": "重要运行状态",
        "pit": "仅展示目录级统计，不列出文件名或内容。",
        "core": False,
        "samples": False,
    },
    "strategy_data": {
        "category": "运行派生数据",
        "title": "策略输入与运行派生数据",
        "source": "Hermes/策略数据任务",
        "description": "策略评分、筛选或运行所需数据。",
        "use": "以消费策略和生成脚本定义为准。",
        "fields": "由各策略数据契约定义。",
        "cadence": "交易日或策略任务",
        "lifecycle": "派生数据",
        "pit": "仅展示目录级统计。",
        "core": False,
        "samples": False,
    },
    "backtest_results": {
        "category": "实验与回测",
        "title": "回测结果",
        "source": "回测任务",
        "description": "策略回测输出，不是原始数据。",
        "use": "按策略、参数、数据版本追溯。",
        "fields": "CSV/JSON/图表等。",
        "cadence": "实验驱动",
        "lifecycle": "实验结果",
        "pit": "结果应绑定代码与输入数据版本。",
        "core": False,
    },
    "backtest_summary": {
        "category": "实验与回测",
        "title": "回测汇总",
        "source": "回测任务",
        "description": "回测统计汇总。",
        "use": "比较策略结果；需确认样本区间和成本假设。",
        "fields": "CSV/JSON 等。",
        "cadence": "实验驱动",
        "lifecycle": "实验结果",
        "pit": "应绑定代码与输入数据版本。",
        "core": False,
    },
    "data_quality": {
        "category": "质量审计",
        "title": "数据质量检查报告",
        "source": "本地数据质量脚本",
        "description": "数据缺陷审计、异常样本和复核结果。",
        "use": "定位质量问题；报告日期和规则版本需要保留。",
        "fields": "CSV/JSON 等。",
        "cadence": "按审计任务",
        "lifecycle": "质量元数据",
        "pit": "目录内报告通常是特定日期快照。",
        "core": False,
    },
    "temp": {
        "category": "临时与缓存",
        "title": "临时数据目录",
        "source": "各运行任务",
        "description": "临时验证或阶段性中间文件。",
        "use": "需要负责人确认保留周期，不自动清理。",
        "fields": "混合格式。",
        "cadence": "临时",
        "lifecycle": "临时数据",
        "pit": "目录级统计，不自动删除。",
        "core": False,
        "samples": False,
    },
    "logs": {
        "category": "运行审计",
        "title": "数据/服务运行日志",
        "source": "本地调度与服务",
        "description": "运行日志和任务进度。",
        "use": "排障、复核运行结果和审计。",
        "fields": "文本日志。",
        "cadence": "任务运行时",
        "lifecycle": "运行审计",
        "pit": "只展示目录级统计，不读取日志内容。",
        "core": False,
        "samples": False,
    },
    "server_log": {
        "category": "运行审计",
        "title": "服务日志",
        "source": "本地服务",
        "description": "服务运行日志。",
        "use": "运维排障。",
        "fields": "文本日志。",
        "cadence": "服务运行时",
        "lifecycle": "运行审计",
        "pit": "只展示目录级统计，不读取日志内容。",
        "core": False,
        "samples": False,
    },
    "scheduler": {
        "category": "运行审计",
        "title": "调度器相关文件",
        "source": "本机调度器",
        "description": "调度器运行或备份文件。正式任务定义以运行中的调度器 API 为准。",
        "use": "调度管理。",
        "fields": "数据库/配置文件。",
        "cadence": "调度器运行时",
        "lifecycle": "运行元数据",
        "pit": "不读取数据库或配置内容。",
        "core": False,
        "samples": False,
    },
}

TDX_DATASETS: dict[str, dict[str, Any]] = {
    "index_daily": {"category": "指数行情", "title": "TDX 历史指数日线", "use": "指数价格、成交量/额和市场状态特征；每个指数单独记录其实际可用起止日期。"},
    "auction": {"category": "实时/近期行情", "title": "集合竞价", "use": "竞价特征；当前归档仅近期。"},
    "board_affiliation": {"category": "证券与行业参考", "title": "个股所属板块", "use": "板块分类截面；历史日期快照有限。"},
    "board_members": {"category": "证券与行业参考", "title": "板块成分", "use": "当前板块成员；不是历史指数成分。"},
    "board_summary": {"category": "实时/近期行情", "title": "板块汇总行情", "use": "板块截面行情；当前归档仅近期。"},
    "boards": {"category": "证券与行业参考", "title": "板块名录", "use": "当前板块名称和代码。"},
    "capital_flow": {"category": "资金与持仓参考", "title": "资金流向", "use": "近期资金流特征；历史长度以源接口返回为准。"},
    "chart_sampling": {"category": "逐笔与分时", "title": "图表采样", "use": "分时/图表采样；检查空文件和采样范围。"},
    "chart_sampling_from_tick_chart": {"category": "逐笔与分时", "title": "由分时图生成的采样", "use": "采样级别数据，不等同逐笔委托。"},
    "company_documents": {"category": "公司资料", "title": "公司资料正文", "use": "公司说明资料；需按资料类型理解时点。"},
    "corporate_actions": {"category": "公司行动与财务", "title": "除权除息与股本事件", "use": "公司行动事件；文件日期是采集日，内容可能包含多年历史事件。"},
    "extended_bars": {"category": "扩展市场", "title": "扩展市场 K 线", "use": "扩展品种 K 线；按 instrument/period 区分。"},
    "extended_instruments": {"category": "扩展市场", "title": "扩展市场证券名录", "use": "扩展市场品种参考。"},
    "extended_markets": {"category": "扩展市场", "title": "扩展市场名录", "use": "若为空表示当前没有已归档记录。"},
    "extended_minute_trend": {"category": "扩展市场", "title": "扩展市场分时", "use": "分时行情；若为空需检查接口与任务状态。"},
    "extended_quotes": {"category": "扩展市场", "title": "扩展市场报价", "use": "盘口快照；若为空需检查接口与任务状态。"},
    "extended_transactions": {"category": "扩展市场", "title": "扩展市场成交明细", "use": "近期成交明细；若为空需检查接口与任务状态。"},
    "finance": {"category": "公司行动与财务", "title": "财务概况", "use": "采集时点财务概况；不能直接当作历史点时值。"},
    "financial_archives": {"category": "公司行动与财务", "title": "旧格式财务归档目录", "use": "目前为空；已使用 financial_http 原始归档和 financial_facts 展开数据。"},
    "financial_catalog": {"category": "公司行动与财务", "title": "财务归档目录", "use": "财报文件目录及可用报告期。"},
    "financial_facts": {"category": "公司行动与财务", "title": "展开后的季度财务事实", "use": "基本面训练样本；按公告日期过滤，处理重复代码和缺失公告日期。"},
    "financial_http": {"category": "公司行动与财务", "title": "官方财报压缩包版本", "use": "保留原始归档与校验版本；版本观测时间不是原始公告时间。"},
    "financial_reports": {"category": "公司行动与财务", "title": "财务报告输出", "use": "当前为空时表示尚无独立报告文件归档。"},
    "fund_flow": {"category": "资金与持仓参考", "title": "资金流快照", "use": "近期资金流特征；源接口口径需单独确认。"},
    "history_fund_flow": {"category": "资金与持仓参考", "title": "历史资金流窗口", "use": "历史窗口长度有限；日常归档可积累未来数据。"},
    "mac_tick_chart": {"category": "逐笔与分时", "title": "MAC 分时图数据", "use": "分时走势；不等同交易所完整逐笔委托。"},
    "market_statistics": {"category": "实时/近期行情", "title": "市场统计", "use": "当前市场统计；若为空需检查采集失败日志。"},
    "minute_trend": {"category": "逐笔与分时", "title": "历史分时走势", "use": "历史分时；不等同完整分钟 OHLC/成交额。"},
    "price_limits": {"category": "实时/近期行情", "title": "涨跌停价格", "use": "按日价格限制；近期快照。"},
    "quotes": {"category": "实时/近期行情", "title": "全市场行情快照", "use": "当日盘口/行情；不能当作历史日线序列。"},
    "report_files": {"category": "公司行动与财务", "title": "公开报告文件索引", "use": "可下载报告文件元数据。"},
    "securities": {"category": "证券与行业参考", "title": "证券名录快照", "use": "名录快照；不能独立恢复任意历史上市状态。"},
    "symbol_info": {"category": "证券与行业参考", "title": "个股资料与状态快照", "use": "证券资料快照；历史状态需结合日期版本。"},
    "transactions": {"category": "逐笔与分时", "title": "成交明细", "use": "近期历史成交明细；覆盖窗口受服务端限制。"},
    "unusual": {"category": "实时/近期行情", "title": "盘中异动", "use": "异动事件；通常为近期窗口。"},
}

OUTPUT_NAMES = {"asset_catalog.json", "asset_catalog.md", "index.html"}


def _date_tokens(text: str) -> list[str]:
    result = DATE_RE.findall(text)
    result.extend("".join(match) for match in ISO_DATE_RE.findall(text))
    return result


def _scan_paths(
    paths: list[Path],
    root: Path,
    recursive: bool,
    deadline: float,
) -> dict[str, Any]:
    files = 0
    total_bytes = 0
    empty_files = 0
    tiny_files = 0
    temp_files = 0
    errors = 0
    truncated = False
    date_tokens: set[str] = set()
    latest_mtime: float | None = None
    formats: Counter[str] = Counter()
    stack = list(reversed(paths))
    while stack:
        if files >= MAX_FILES_PER_ASSET or time.monotonic() >= deadline:
            truncated = True
            break
        current = stack.pop()
        try:
            if current.is_symlink():
                continue
            if current.is_file():
                info = current.stat()
                files += 1
                total_bytes += info.st_size
                empty_files += int(info.st_size == 0)
                tiny_files += int(0 < info.st_size <= 2)
                temp_files += int(current.suffix.lower() in {".tmp", ".part", ".partial"})
                latest_mtime = max(latest_mtime or info.st_mtime, info.st_mtime)
                suffix = current.suffix.lower() or "[no extension]"
                formats[suffix] += 1
                try:
                    date_tokens.update(_date_tokens(current.relative_to(root).as_posix()))
                except ValueError:
                    date_tokens.update(_date_tokens(current.name))
                continue
            if not current.is_dir():
                continue
            if not recursive and current not in paths:
                continue
            with os.scandir(current) as entries:
                children = sorted((Path(entry.path) for entry in entries), key=lambda p: p.name)
            for child in reversed(children):
                try:
                    if child.is_symlink():
                        continue
                    if child.is_file():
                        stack.append(child)
                    elif recursive and child.is_dir():
                        stack.append(child)
                except OSError:
                    errors += 1
        except OSError:
            errors += 1

    dates = sorted(date_tokens)
    modified = (
        datetime.fromtimestamp(latest_mtime, CHINA).isoformat(timespec="seconds")
        if latest_mtime is not None
        else None
    )
    return {
        "file_count": files,
        "total_bytes": total_bytes,
        "empty_files": empty_files,
        "tiny_files": tiny_files,
        "temporary_files": temp_files,
        "scan_errors": errors,
        "scan_truncated": truncated,
        "date_range_from_names": [dates[0], dates[-1]] if dates else None,
        "latest_modified_at": modified,
        "formats": dict(formats.most_common(8)),
    }


def _collect(path: Path, root: Path, *, recursive: bool = True) -> dict[str, Any]:
    if not path.exists():
        return {
            "file_count": 0,
            "total_bytes": 0,
            "empty_files": 0,
            "tiny_files": 0,
            "temporary_files": 0,
            "scan_errors": 0,
            "scan_truncated": False,
            "date_range_from_names": None,
            "latest_modified_at": None,
            "formats": {},
        }
    deadline = min(time.monotonic() + MAX_SECONDS_PER_ASSET, _GLOBAL_DEADLINE)
    paths = [path]
    if path.is_dir() and not recursive:
        try:
            paths = [Path(entry.path) for entry in os.scandir(path) if entry.is_file(follow_symlinks=False)]
        except OSError:
            paths = []
    return _scan_paths(paths, root, recursive, deadline)


def _load_json(path: Path, max_bytes: int = 12 * 1024 * 1024) -> dict[str, Any] | None:
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else None
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _manifest_metrics(asset_id: str, path: Path) -> dict[str, Any]:
    if asset_id == "source-data-eastmoney-historical_reference":
        manifest = _load_json(path / "manifest.json")
        if not manifest:
            return {}
        partitions = manifest.get("partitions") or {}
        return {
            "manifest_partitions": manifest.get("partition_count", len(partitions)),
            "manifest_records": sum(int(item.get("records", 0)) for item in partitions.values()),
            "manifest_date_range": [manifest.get("first_partition"), manifest.get("last_partition")],
            "manifest_verified": True,
        }
    if asset_id == "source-data-tdx-financial_facts":
        manifest = _load_json(path / "manifest.json")
        quality = _load_json(path / "quality_report.json")
        if not manifest:
            return {}
        reports = manifest.get("reports") or {}
        aggregate = (quality or {}).get("aggregate") or {}
        return {
            "report_periods": len(reports),
            "report_date_range": [min(reports), max(reports)] if reports else None,
            "source_records": aggregate.get("source_rows"),
            "financial_fields_per_record": 658 if reports else None,
            "quality_report_current": manifest.get("quality_report_current"),
            "conflicting_duplicate_codes": aggregate.get("conflicting_duplicate_codes"),
            "announcement_dates_missing": aggregate.get("announce_date_unavailable_rows"),
        }
    if asset_id == "source-data-tdx-financial_http":
        manifest = _load_json(path / "current_manifest.json")
        if not manifest:
            return {}
        archives = manifest.get("archives") or manifest.get("files") or manifest.get("reports") or {}
        return {
            "upstream_verified": manifest.get("verified_upstream"),
            "reported_archive_count": len(archives) if isinstance(archives, (dict, list)) else None,
            "upstream_retrieved_at": manifest.get("retrieved_at"),
        }
    return {}


def _corporate_action_metrics(path: Path) -> dict[str, Any]:
    """Read one small compressed partition to distinguish event dates from file dates."""
    candidates = sorted(path.glob("20*.jsonl.gz"))
    if not candidates:
        return {}
    sample = candidates[-1]
    if sample.stat().st_size > 8 * 1024 * 1024:
        return {"event_date_scan": "skipped; sample archive exceeds 8 MB"}
    events = 0
    codes: set[str] = set()
    dates: list[str] = []
    try:
        with gzip.open(sample, "rt", encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                data = item.get("data") or {}
                code = str(data.get("code") or "")
                if code:
                    codes.add(code)
                for record in data.get("rows") or []:
                    events += 1
                    value = str(record.get("date") or "")[:10].replace("-", "")
                    if re.fullmatch(r"\d{8}", value):
                        dates.append(value)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"event_date_scan": "failed"}
    return {
        "sample_partition": sample.stem.split(".", 1)[0],
        "sample_partition_events": events,
        "sample_partition_securities": len(codes),
        "sample_content_event_date_range": [min(dates), max(dates)] if dates else None,
        "sample_content_scan": "one partition only; other partitions may repeat the same history",
    }


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_").lower() or "asset"


def _status(stats: dict[str, Any], path_exists: bool) -> tuple[str, list[str]]:
    flags: list[str] = []
    if not path_exists or stats["file_count"] == 0:
        return "empty", ["当前没有可统计文件"]
    if stats["empty_files"]:
        flags.append(f"{stats['empty_files']} 个零字节文件")
    if stats.get("tiny_files"):
        flags.append(f"{stats['tiny_files']} 个 1–2 字节文件（可能是空结果）")
    if stats["temporary_files"]:
        flags.append(f"{stats['temporary_files']} 个临时/未完成文件")
    if stats["scan_errors"]:
        flags.append(f"{stats['scan_errors']} 个目录读取异常")
    if stats["scan_truncated"]:
        flags.append("扫描达到文件数或耗时上限，统计为下限")
    return ("review" if flags else "available"), flags


def _add_asset(
    assets: list[dict[str, Any]],
    root: Path,
    path: Path,
    *,
    asset_id: str,
    title: str,
    category: str,
    source: str,
    description: str,
    use: str,
    fields: str,
    cadence: str,
    lifecycle: str,
    pit: str,
    core: bool = False,
    recursive: bool = True,
    samples: bool = True,
) -> None:
    stats = _collect(path, root, recursive=recursive)
    status, flags = _status(stats, path.exists())
    relative = path.relative_to(root).as_posix() if path != root else "."
    row: dict[str, Any] = {
        "id": asset_id,
        "title": title,
        "category": category,
        "path": relative,
        "absolute_path": str(path.resolve()),
        "source": source,
        "description": description,
        "recommended_use": use,
        "field_contract": fields,
        "refresh_expectation": cadence,
        "lifecycle": lifecycle,
        "pit_caveat": pit,
        "core_asset": core,
        **stats,
        "status": status,
        "quality_flags": flags,
    }
    if stats["date_range_from_names"]:
        row["coverage"] = stats["date_range_from_names"]
    manifest = _manifest_metrics(asset_id, path) if path.is_dir() else {}
    if asset_id == "source-data-tdx-corporate_actions" and path.is_dir():
        manifest.update(_corporate_action_metrics(path))
    if manifest:
        row["manifest_metrics"] = manifest
        report_range = manifest.get("report_date_range") or manifest.get("manifest_date_range")
        if report_range and all(report_range):
            row["coverage"] = report_range
            row["coverage_basis"] = "来源清单中的报告期/分区日期"
        event_range = manifest.get("sample_content_event_date_range")
        if event_range and all(event_range):
            row["coverage"] = event_range
            row["coverage_basis"] = "抽查单个分区的事件日期；其它分区可能重复此历史"
    if row.get("coverage") and not row.get("coverage_basis"):
        row["coverage_basis"] = "文件或目录名中的日期范围，不代表逐日连续"
    if path.name == "daily_price_cache":
        dates_path = path / "dates.json"
        try:
            dates = json.loads(dates_path.read_text(encoding="utf-8-sig"))
            if isinstance(dates, list) and dates:
                row["coverage"] = [str(dates[0]), str(dates[-1])]
                row["coverage_basis"] = "dates.json 交易日历"
                row["manifest_metrics"] = {"trading_dates": len(dates), "array_fields": ["close", "volume"]}
        except (OSError, UnicodeError, json.JSONDecodeError):
            row["quality_flags"].append("dates.json 无法解析")
            row["status"] = "review"
    row["freshness"] = "unknown"
    daily_tdx_datasets = {
        "auction", "board_affiliation", "board_members", "board_summary", "boards",
        "capital_flow", "chart_sampling", "chart_sampling_from_tick_chart", "company_documents",
        "corporate_actions", "extended_bars", "extended_instruments", "extended_markets",
        "extended_minute_trend", "extended_quotes", "extended_transactions", "finance",
        "financial_catalog", "fund_flow", "history_fund_flow", "mac_tick_chart", "minute_trend",
        "price_limits", "quotes", "report_files", "securities", "symbol_info", "transactions", "unusual",
    }
    tdx_dataset = path.name if path.parent.name == "tdx" else ""
    daily_asset = (
        row["path"] == "quant_data"
        or row["path"] == "index_data"
        or row["path"] == "source_data/eastmoney/historical_reference"
        or row["path"] == "daily_price_cache"
        or tdx_dataset in daily_tdx_datasets
        or row["path"] in {"index_data/tdx/index_minute", "index_data/tdx/index_bars"}
    )
    date_range = row.get("coverage") or row.get("date_range_from_names")
    freshness_date = None
    if row.get("manifest_metrics", {}).get("sample_partition"):
        freshness_date = row["manifest_metrics"]["sample_partition"]
    elif row.get("manifest_metrics", {}).get("manifest_date_range"):
        freshness_date = row["manifest_metrics"]["manifest_date_range"][-1]
    elif row.get("date_range_from_names"):
        freshness_date = row["date_range_from_names"][-1]
    elif date_range:
        freshness_date = date_range[-1]
    if date_range and date_range[-1]:
        try:
            latest = datetime.strptime(freshness_date or date_range[-1], "%Y%m%d").date()
            age_days = (datetime.now(CHINA).date() - latest).days
            if daily_asset:
                row["latest_data_age_days"] = age_days
                row["freshness"] = "fresh" if age_days <= 5 else "stale"
        except ValueError:
            pass
    if samples and path.is_dir():
        row["sample_paths"] = _sample_paths(path, root, max_items=3)
    else:
        row["sample_paths"] = []
    assets.append(row)


def _sample_paths(path: Path, root: Path, max_items: int) -> list[str]:
    samples: list[str] = []
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_file(follow_symlinks=False):
                    samples.append(Path(entry.path).relative_to(root).as_posix())
                    if len(samples) >= max_items:
                        break
    except OSError:
        return []
    return samples


def _asset_defaults(name: str) -> dict[str, Any]:
    meta = ROOT_METADATA.get(name)
    if meta:
        return meta
    if name.startswith("backtest_results"):
        return {**ROOT_METADATA["backtest_results"], "title": f"回测结果：{name}"}
    if name.startswith("backtest_summary"):
        return {**ROOT_METADATA["backtest_summary"], "title": f"回测汇总：{name}"}
    if name.startswith("temp_"):
        return {
            "category": "临时与缓存", "title": f"临时目录：{name}", "source": "本地任务",
            "description": "临时或阶段性输出目录，自动目录清理未启用。", "use": "先核对所有者和引用再处理。",
            "fields": "混合格式，需按文件检查。", "cadence": "临时", "lifecycle": "临时数据",
            "pit": "只展示统计，不自动清理。", "core": False, "samples": False,
        }
    return {
        "category": "待分类目录", "title": f"待登记：{name}", "source": "待确认",
        "description": "目录用途尚未登记到数据资产说明。", "use": "请确认所有者、来源、schema 和保留策略。",
        "fields": "待确认。", "cadence": "待确认", "lifecycle": "待分类",
        "pit": "用途和质量尚未审核。", "core": False, "samples": False,
    }


def build_assets(root: Path) -> list[dict[str, Any]]:
    global _GLOBAL_DEADLINE
    _GLOBAL_DEADLINE = time.monotonic() + MAX_TOTAL_SECONDS
    assets: list[dict[str, Any]] = []

    # D:/tool/dataset top-level files (stock pools, code maps and local caches).
    root_files = [p for p in root.iterdir() if p.is_file() and p.name not in OUTPUT_NAMES]
    if root_files:
        _add_asset(
            assets, root, root, asset_id="root-reference-files", title="股票池、代码映射与根目录配置",
            category="参考配置", source="本地 ETL/运行配置",
            description="根目录下的股票池、指数池、代码映射和辅助缓存文件。",
            use="证券筛选和任务输入；配置内容不在目录中展开。",
            fields="JSON/TXT/Pickle 等，需按生产者 schema 确认。",
            cadence="由对应生成任务更新", lifecycle="参考配置/缓存",
            pit="股票池是选股结果，不等于历史证券名录。", core=False,
            recursive=False, samples=False,
        )
        # Direct-file stats above must exclude directories; recompute for the exact file list.
        assets[-1].update(_scan_paths(root_files, root, False, _GLOBAL_DEADLINE))
        assets[-1]["sample_paths"] = []
        assets[-1]["status"], assets[-1]["quality_flags"] = _status(assets[-1], True)

    # Index data has independently managed daily archives and TDX index partitions.
    index_root = root / "index_data"
    if index_root.is_dir():
        direct_files = [p for p in index_root.iterdir() if p.is_file()]
        if direct_files:
            _add_asset(
                assets, root, index_root, asset_id="index-data-daily-archive", title="指数日分区归档（根目录）",
                category="指数行情", source="本地历史指数下载脚本",
                description="hs_index_base_YYYYMMDD.json 文件集合。",
                use="指数行情研究；空文件需先排除或修复后再纳入样本。",
                fields="JSON，目录内历史格式可能包含多种字段。",
                cadence="历史回刷/交易日更新", lifecycle="历史行情归档",
                pit="文件名日期是分区日期；不能默认所有文件非空或同一复权口径。",
                core=True, recursive=False, samples=False,
            )
            assets[-1].update(_scan_paths(direct_files, root, False, _GLOBAL_DEADLINE))
            assets[-1]["coverage"] = assets[-1].get("date_range_from_names")
            assets[-1]["status"], assets[-1]["quality_flags"] = _status(assets[-1], True)
        tdx_root = index_root / "tdx"
        if tdx_root.is_dir():
            for child in sorted(tdx_root.iterdir()):
                if not child.is_dir():
                    continue
                title = "TDX 指数分钟线" if child.name == "index_minute" else "TDX 指数日/分钟 K 线"
                _add_asset(
                    assets, root, child, asset_id=f"index-data-tdx-{_slug(child.name)}", title=title,
                    category="指数行情", source="TDX", description=f"TDX 指数数据分区：{child.name}。",
                    use="指数因子与市场状态特征。", fields="gzip JSONL，schema 以数据契约为准。",
                    cadence="交易日", lifecycle="来源数据", pit="确认复权口径和指数清单版本。", core=True,
                )
        for child in sorted(index_root.iterdir()):
            if child.is_dir() and child.name != "tdx":
                _add_asset(
                    assets, root, child, asset_id=f"index-data-{_slug(child.name)}", title=f"指数数据：{child.name}",
                    category="指数行情", source="本地采集", description=f"指数数据子目录 {child.name}。",
                    use="先核对其 schema、交易日和复权口径。", fields="待核对。",
                    cadence="待确认", lifecycle="来源数据", pit="按目录契约确认。", core=False,
                )

    # Source datasets are split by provider/dataset, avoiding one opaque source_data row.
    source_root = root / "source_data"
    if source_root.is_dir():
        direct_files = [p for p in source_root.iterdir() if p.is_file()]
        if direct_files:
            _add_asset(
                assets, root, source_root, asset_id="source-data-root-files", title="来源数据辅助文件",
                category="原始来源数据", source="多个来源", description="source_data 根目录的辅助文件。",
                use="与具体来源子目录联合使用。", fields="文件格式依后缀而定。",
                cadence="不定期", lifecycle="来源元数据", pit="检查来源文件名和版本。", core=False,
                recursive=False, samples=False,
            )
            assets[-1].update(_scan_paths(direct_files, root, False, _GLOBAL_DEADLINE))
            assets[-1]["status"], assets[-1]["quality_flags"] = _status(assets[-1], True)
        for provider in sorted(source_root.iterdir()):
            if not provider.is_dir():
                continue
            if provider.name == "tdx":
                for dataset in sorted(provider.iterdir()):
                    if not dataset.is_dir():
                        continue
                    meta = TDX_DATASETS.get(dataset.name, {})
                    title = meta.get("title", f"TDX：{dataset.name}")
                    _add_asset(
                        assets, root, dataset,
                        asset_id=f"source-data-tdx-{_slug(dataset.name)}",
                        title=title,
                        category=meta.get("category", "TDX 来源数据"),
                        source="通达信 / easy_tdx",
                        description=f"TDX {dataset.name} 数据集。",
                        use=meta.get("use", "需查看字段字典和具体接口口径。"),
                        fields="gzip JSONL；每行含 source、dataset、partition、observed_at、data。",
                        cadence="以 scheduler 中的对应采集任务为准",
                        lifecycle="来源快照",
                        pit="文件分区日期通常是采集/请求日期；历史业务日期需查 data 字段。",
                        core=dataset.name in {"financial_facts", "corporate_actions", "securities"},
                    )
            elif provider.name == "eastmoney":
                children = [p for p in sorted(provider.iterdir()) if p.is_dir()]
                for dataset in children:
                    title = "历史证券与估值快照" if dataset.name == "historical_reference" else f"Eastmoney：{dataset.name}"
                    _add_asset(
                        assets, root, dataset,
                        asset_id=f"source-data-eastmoney-{_slug(dataset.name)}",
                        title=title,
                        category="证券与行业参考" if dataset.name == "historical_reference" else "原始来源数据",
                        source="东方财富数据中心",
                        description="按历史交易日保存的证券名录、名称、行业、股本、市值和估值。" if dataset.name == "historical_reference" else f"Eastmoney 数据集 {dataset.name}。",
                        use="历史截面和估值因子；严格点时训练应处理公告可用时间。" if dataset.name == "historical_reference" else "按字段字典核对后使用。",
                        fields="gzip JSONL；字段单位和来源定义见 manifest.json。" if dataset.name == "historical_reference" else "以目录清单为准。",
                        cadence="工作日 22:00 增量刷新",
                        lifecycle="历史来源数据",
                        pit="observed_at 是实际抓取时间，不是历史字段的发布日期。",
                        core=dataset.name == "historical_reference",
                    )
            else:
                meta = {
                    "baostock": ("BaoStock 原始/派生数据", "历史行情或参考快照，schema 依子目录确认。"),
                    "quant_data": ("来源行情备份", "与根目录量价数据区分，核对来源及版本。"),
                    "train_data": ("训练数据来源目录", "训练样本或中间产物，需与正式训练路径核对。"),
                    "inference_data": ("推理数据来源目录", "推理输入或中间产物。"),
                    "portfolio_train_data": ("组合训练数据", "组合/持仓模型训练输入，确认点时与账户脱敏要求。"),
                }
                title, use = meta.get(provider.name, (f"来源数据：{provider.name}", "需补充数据所有者和 schema。"))
                _add_asset(
                    assets, root, provider, asset_id=f"source-data-{_slug(provider.name)}", title=title,
                    category="训练样本与特征" if "train" in provider.name else "原始来源数据",
                    source=provider.name, description=f"source_data 下的 {provider.name} 子目录。",
                    use=use, fields="按子目录和生产者 schema 确认。", cadence="依来源任务",
                    lifecycle="来源/派生数据", pit="需确认 event_date 与 observed_at 的区别。",
                    core=False, samples=provider.name not in {"portfolio_train_data"},
                )

    # Every remaining top-level directory is visible as a separate governed asset.
    reserved = {"catalog", "source_data", "index_data"}
    for child in sorted(root.iterdir()):
        if child.name in reserved or not child.is_dir():
            continue
        meta = _asset_defaults(child.name)
        _add_asset(
            assets, root, child,
            asset_id=f"dataset-{_slug(child.name)}",
            title=meta["title"], category=meta["category"],
            source=meta.get("source", "待确认"), description=meta["description"],
            use=meta["use"], fields=meta["fields"], cadence=meta["cadence"],
            lifecycle=meta["lifecycle"], pit=meta["pit"], core=meta.get("core", False),
            samples=meta.get("samples", True),
        )

    for asset in assets:
        path = asset["path"]
        if path in {"quant_data", "source_data/eastmoney/historical_reference", "source_data/tdx/financial_facts", "source_data/tdx/corporate_actions", "strategy_positions"}:
            rank, label, reason = 1, "一级 · 核心", "训练基础或实盘状态依赖，优先保障完整性与可追溯性。"
        elif asset["core_asset"] or asset["category"] in {"证券与行业参考", "指数行情", "质量审计", "参考配置", "推理输入", "运行派生数据"}:
            rank, label, reason = 2, "二级 · 重要", "支撑样本构建、市场基准、质量控制或策略输入。"
        elif asset["category"] in {"临时与缓存", "实验与旧版本", "实验与回测", "行情缓存", "运行审计", "待分类目录"} or "cache" in path or "backtest" in path or "test" in path:
            rank, label, reason = 4, "四级 · 辅助", "缓存、实验、旧版本或待确认目录，按实际用途维护。"
        else:
            rank, label, reason = 3, "三级 · 扩展", "扩展研究或派生资产，按消费需求保障。"
        asset.update(importance_rank=rank, importance=label, importance_reason=reason)
    assets.sort(key=lambda row: (row["importance_rank"], row["category"], row["title"].casefold()))
    return assets


def _human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def _write_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as target:
            target.write(value)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _markdown(catalog: dict[str, Any]) -> str:
    rows = [
        "# 数据资产目录",
        "",
        f"更新时间：{catalog['generated_at']}",
        f"数据根目录：`{catalog['root']}`",
        "",
        f"资产 {catalog['summary']['asset_count']} 项；可用 {catalog['summary']['available_count']} 项；需检查 {catalog['summary']['review_count']} 项；空目录/空资产 {catalog['summary']['empty_count']} 项。",
        "",
        "| 重要性 | 类别 | 数据资产 | 生命周期 | 日期覆盖（按分区名） | 文件数 | 数据量 | 状态 | 目录 |",
        "|---|---|---|---|---:|---:|---:|---|---|",
    ]
    for asset in catalog["assets"]:
        coverage = asset.get("coverage") or asset.get("date_range_from_names") or ["—", "—"]
        date_text = f"{coverage[0]} – {coverage[-1]}" if coverage else "—"
        if asset.get("coverage_basis"):
            date_text += f" ({asset['coverage_basis']})"
        title = str(asset["title"]).replace("|", "\\|")
        rows.append(
            f"| {asset['importance']} | {asset['category']} | {title} | {asset['lifecycle']} | {date_text} | "
            f"{asset['file_count']:,} | {_human_bytes(asset['total_bytes'])} | {asset['status']} | `{asset['path']}` |"
        )
    rows.extend(["", "## 使用原则", "", "- 目录存在和文件数大于零不等于数据完整；请查看质量标记和字段契约。", "- `observed_at` 是采集时间，不自动代表历史业务数据当时已可见。", "- 缓存、训练样本和回测结果与原始来源数据分开使用。", "- 本清单只扫描目录元信息和少量小型 manifest，不读取行情文件全量内容。", ""])
    return "\n".join(rows)


def _html_page(catalog: dict[str, Any]) -> str:
    payload = json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    title = html.escape("D 盘数据资产总览")
    generated = html.escape(catalog["generated_at"])
    script = r"""
const data = __DATA__;
const esc = value => String(value ?? "—").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
const fmt = n => { const x=Number(n||0); if(x<1024)return `${Math.round(x)} B`; const u=["KB","MB","GB","TB"]; let v=x/1024,i=0; while(v>=1024&&i<u.length-1){v/=1024;i++} return `${v.toFixed(1)} ${u[i]}`; };
const coverage = a => { const d=a.coverage||a.date_range_from_names; return d&&d.length ? `${d[0]} – ${d[d.length-1]}` : "—"; };
const cats=[...new Set(data.assets.map(a=>a.category))].sort();
const select=document.querySelector("#category"); cats.forEach(c=>{const o=document.createElement("option");o.value=c;o.textContent=c;select.appendChild(o)});
const summary=data.summary;
document.querySelector("#cards").innerHTML=[
 [`登记资产`,summary.asset_count], [`核心来源/训练资产`,summary.core_count], [`可用`,summary.available_count], [`需检查`,summary.review_count], [`已过期/待更新`,summary.stale_count], [`索引数据量`,fmt(summary.total_bytes)]
].map(([k,v])=>`<div class="card"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join("");
function render(){
 const q=document.querySelector("#search").value.trim().toLowerCase(),cat=select.value,status=document.querySelector("#status").value;
 const rows=data.assets.filter(a=>(cat==="all"||a.category===cat)&&(status==="all"||a.status===status)&&(!q||[a.title,a.category,a.path,a.description,a.source,a.recommended_use].join(" ").toLowerCase().includes(q)));
 document.querySelector("#count").textContent=`显示 ${rows.length} / ${data.assets.length} 项`;
 document.querySelector("#rows").innerHTML=rows.map(a=>{
  const flags=(a.quality_flags||[]).map(x=>`<li>${esc(x)}</li>`).join("");
  const contract=a.manifest_metrics?`<pre>${esc(JSON.stringify(a.manifest_metrics,null,2))}</pre>`:"";
  const samples=(a.sample_paths||[]).length?`<div><b>文件示例：</b>${a.sample_paths.map(esc).join(" · ")}</div>`:"";
  const freshness=a.freshness||"unknown";
  const freshnessLabel=freshness==="fresh"?"日期新鲜":freshness==="stale"?"数据较旧":"时效未评估";
  return `<tr><td title="${esc(a.importance_reason)}"><b>${esc(a.importance)}</b></td><td><b>${esc(a.title)}</b><small>${esc(a.source)} · ${esc(a.lifecycle)}</small></td><td>${esc(a.category)}</td><td>${esc(coverage(a))}${a.coverage_basis?`<small>${esc(a.coverage_basis)}</small>`:""}</td><td>${Number(a.file_count||0).toLocaleString()}</td><td>${fmt(a.total_bytes)}</td><td><span class="badge ${esc(a.status)}">${a.status==="available"?"可用":a.status==="review"?"需检查":"空/缺失"}</span> <span class="badge ${esc(freshness)}">${freshnessLabel}</span>${a.latest_data_age_days!==undefined?`<small>数据日期距今 ${a.latest_data_age_days} 天</small>`:""}${a.latest_modified_at?`<small>文件修改 ${esc(a.latest_modified_at)}</small>`:""}</td><td><details><summary>字段与说明</summary><div class="detail"><div><b>目录：</b><code>${esc(a.absolute_path||a.path)}</code></div><p>${esc(a.description)}</p><div><b>建议用途：</b>${esc(a.recommended_use)}</div><div><b>字段/格式：</b>${esc(a.field_contract)}</div><div><b>日期口径：</b>${esc(a.coverage_basis||"目录/文件名日期，具体需按数据契约确认")}</div><div><b>更新节奏：</b>${esc(a.refresh_expectation)}</div><div><b>点时限制：</b>${esc(a.pit_caveat)}</div>${flags?`<b>质量提示</b><ul>${flags}</ul>`:""}${contract}${samples}</div></details></td></tr>`
 }).join("");
}
document.querySelectorAll("#search,#category,#status").forEach(x=>x.addEventListener(x.tagName==="INPUT"?"input":"change",render));render();
""".replace("__DATA__", payload)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>
:root{{--bg:#f3f6fb;--panel:#fff;--ink:#172235;--muted:#667085;--line:#e3e8f0;--blue:#2357a5}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}}
header{{background:#142b4a;color:white;padding:24px clamp(18px,4vw,54px)}}header h1{{margin:0;font-size:26px}}header p{{margin:5px 0 0;color:#cad7ea}}
main{{max-width:1500px;margin:22px auto;padding:0 18px}}.cards{{display:grid;grid-template-columns:repeat(6,minmax(120px,1fr));gap:12px;margin-bottom:18px}}.card{{background:var(--panel);padding:15px;border:1px solid var(--line);border-radius:10px;box-shadow:0 2px 8px #19365b08}}.card span{{display:block;color:var(--muted);font-size:12px}}.card strong{{display:block;margin-top:6px;font-size:22px}}
.toolbar{{display:flex;gap:10px;flex-wrap:wrap;background:var(--panel);padding:12px;border:1px solid var(--line);border-radius:10px 10px 0 0}}input,select{{border:1px solid #cbd4e0;border-radius:7px;padding:9px 11px;background:white;color:var(--ink)}}input{{min-width:250px;flex:1}}.count{{margin-left:auto;color:var(--muted);align-self:center}}
.table-wrap{{overflow:auto;background:white;border:1px solid var(--line);border-top:0;border-radius:0 0 10px 10px}}table{{border-collapse:collapse;width:100%;min-width:1050px}}th,td{{padding:12px 11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{position:sticky;top:0;background:#f8fafc;color:#475467;font-size:12px;z-index:1}}td small{{display:block;color:var(--muted);margin-top:3px}}.badge{{display:inline-block;padding:3px 8px;border-radius:20px;font-size:12px;white-space:nowrap}}.badge.available{{background:#e7f5ed;color:#187348}}.badge.review{{background:#fff1d9;color:#985e00}}.badge.empty{{background:#fde8e8;color:#a33232}}details summary{{color:var(--blue);cursor:pointer;white-space:nowrap}}.detail{{min-width:280px;max-width:520px;color:#344054}}.detail p{{margin:6px 0}}code,pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;padding:5px;border-radius:5px}}pre{{font-size:11px;max-height:220px;overflow:auto}}ul{{margin:4px 0;padding-left:20px;color:#965a00}}footer{{color:var(--muted);padding:16px 4px;font-size:12px}}
.badge.fresh{{background:#e7f5ed;color:#187348}}.badge.stale{{background:#fde8e8;color:#a33232}}.badge.unknown{{background:#eef1f5;color:#667085}}
@media(max-width:900px){{.cards{{grid-template-columns:repeat(3,1fr)}}}}@media(max-width:560px){{.cards{{grid-template-columns:repeat(2,1fr)}}header h1{{font-size:22px}}}}
</style></head><body><header><h1>D 盘数据资产总览</h1><p>按来源、用途、日期范围、规模和质量状态查看 · 清单更新时间：{generated}</p></header>
<main><section class="cards" id="cards"></section><section class="toolbar"><input id="search" placeholder="搜索名称、来源、目录或用途"><select id="category"><option value="all">全部类别</option></select><select id="status"><option value="all">全部状态</option><option value="available">可用</option><option value="review">需检查</option><option value="empty">空/缺失</option></select><span class="count" id="count"></span></section>
<div class="table-wrap"><table><thead><tr><th>重要性↓</th><th>资产 / 来源</th><th>类别</th><th>日期覆盖</th><th>文件数</th><th>数据量</th><th>状态 / 最近修改</th><th>详情</th></tr></thead><tbody id="rows"></tbody></table></div>
<footer>注意：目录存在不等于字段完整。历史回测请检查数据可用时间、复权口径和 manifest 质量信息；缓存与实验目录不等于原始资产。</footer></main><script>{script}</script></body></html>"""


def generate(root: Path) -> dict[str, Any]:
    global _GLOBAL_DEADLINE
    started = time.monotonic()
    assets = build_assets(root)
    counts = Counter(asset["status"] for asset in assets)
    summary = {
        "asset_count": len(assets),
        "core_count": sum(bool(asset["core_asset"]) for asset in assets),
        "available_count": counts["available"],
        "review_count": counts["review"],
        "empty_count": counts["empty"],
        "stale_count": sum(asset.get("freshness") == "stale" for asset in assets),
        "total_bytes": sum(int(asset["total_bytes"]) for asset in assets),
        "scan_truncated_count": sum(bool(asset["scan_truncated"]) for asset in assets),
        "scan_errors_count": sum(int(asset["scan_errors"]) for asset in assets),
    }
    catalog = {
        "schema_version": 1,
        "catalog_name": "D:/tool/dataset asset catalog",
        "generated_at": datetime.now(CHINA).isoformat(timespec="seconds"),
        "root": str(root),
        "summary": summary,
        "scan_elapsed_seconds": round(time.monotonic() - started, 2),
        "assets": assets,
    }
    output = root / "catalog"
    _write_atomic(output / "asset_catalog.json", json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
    _write_atomic(output / "asset_catalog.md", _markdown(catalog))
    _write_atomic(output / "index.html", _html_page(catalog))
    return catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\tool\dataset"))
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    root = args.root.resolve()
    if not root.is_dir():
        LOG.error("dataset root not found: %s", root)
        return 2
    try:
        catalog = generate(root)
    except Exception:
        LOG.exception("dataset catalog generation failed")
        return 1
    summary = catalog["summary"]
    LOG.info(
        "catalog refreshed: assets=%s available=%s review=%s empty=%s size=%s elapsed=%.2fs",
        summary["asset_count"], summary["available_count"], summary["review_count"],
        summary["empty_count"], _human_bytes(summary["total_bytes"]), catalog["scan_elapsed_seconds"],
    )
    LOG.info("overview: %s", root / "catalog" / "index.html")
    return 0


_GLOBAL_DEADLINE = time.monotonic() + MAX_TOTAL_SECONDS

if __name__ == "__main__":
    raise SystemExit(main())
