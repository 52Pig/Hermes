"""Materialize verified TDX financial archive vectors as flat quarterly tables.

The archive-download step is separate:
    python tdx_financial_archive_backfill.py --from-year 2017 --to-year 2026
Then materialize and verify current archive versions:
    python tdx_financial_facts.py --from-year 2017 --to-year 2026 --verify-upstream

Output is published under dataset/source_data/tdx/financial_facts. Existing
partition files are validated and never overwritten. Missing archive versions,
bad hashes or malformed rows fail the task. Repeated source securities are kept
with source row and occurrence numbers, and conflicts are reported.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import logging
import os
import re
import tempfile
import time
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import Request, urlopen


LOG = logging.getLogger("tdx_financial_facts")
LISTING_URL = "http://down.tdx.com.cn:8001/tdxfin/gpcw.txt"
FIELD_DOC_URL = "https://help.tdx.com.cn/quant/docs/markdown/TdxQuant.md/mindoc-1h10m001ic888.html"
MAX_REPORTS = 48
MAX_ROWS_PER_REPORT = 10000
EXPECTED_FIELDS = 658
ANNOUNCEMENT_FN = 314
MAX_RUNTIME_SECONDS = 900
METADATA_COLUMNS = (
    "source_record_number", "code_occurrence", "report_date", "code", "market_from_code", "announce_date",
    "announce_date_raw", "archive_md5", "observed_at",
)
OUTPUT_SCHEMA_VERSION = 2


class _TableParser(HTMLParser):
    """Small stdlib HTML table reader for the official financial-field page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: List[List[List[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._row: List[str] = []
        self._cell: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag == "table":
            self._in_table = True
            self.tables.append([])
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._row = []
        elif self._in_row and tag in ("td", "th"):
            self._in_cell = True
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._in_cell and tag in ("td", "th"):
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = []
            self._in_cell = False
        elif self._in_row and tag == "tr":
            if self._row:
                self.tables[-1].append(self._row)
            self._row = []
            self._in_row = False
        elif self._in_table and tag == "table":
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell.append(data)


def _atomic_text(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tdx-financial-", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        writer(Path(temporary))
        os.replace(temporary, str(path))
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _get_bytes(url: str, timeout: int, max_bytes: int) -> bytes:
    request = Request(url, headers={"User-Agent": "Hermes-TDX-financial-import/1.0"})
    with urlopen(request, timeout=timeout) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise RuntimeError("response exceeded configured size limit: " + url)
    return data


def _period_from_name(name: str) -> Optional[str]:
    match = re.fullmatch(r"gpcw(\d{8})\.zip", name, flags=re.IGNORECASE)
    if not match:
        return None
    period = match.group(1)
    try:
        date(int(period[:4]), int(period[4:6]), int(period[6:8]))
    except ValueError:
        return None
    return period


def _current_listing(from_year: int, to_year: int) -> Dict[str, Dict[str, object]]:
    payload = _get_bytes(LISTING_URL, timeout=20, max_bytes=2_000_000)
    text = payload.decode("utf-8-sig", errors="strict")
    selected: Dict[str, Dict[str, object]] = {}
    today = int(datetime.now().strftime("%Y%m%d"))
    for raw_line in text.splitlines():
        pieces = raw_line.strip().split(",")
        if len(pieces) < 3:
            continue
        name, digest, size_text = pieces[:3]
        period = _period_from_name(name)
        if not period or not from_year <= int(period[:4]) <= to_year or int(period) > today:
            continue
        if not re.fullmatch(r"[0-9a-fA-F]{32}", digest):
            raise RuntimeError("invalid MD5 in TDX file list: " + name)
        try:
            size = int(size_text)
        except ValueError as exc:
            raise RuntimeError("invalid size in TDX file list: " + name) from exc
        if size <= 0:
            raise RuntimeError("invalid size in TDX file list: " + name)
        if period in selected:
            raise RuntimeError("duplicate current archive in TDX file list: " + period)
        selected[period] = {"name": name, "md5": digest.lower(), "size": size}
    if not selected:
        raise RuntimeError("TDX file list returned no archives in the requested year range")
    if len(selected) > MAX_REPORTS:
        raise RuntimeError("archive count exceeded the configured maximum")
    return dict(sorted(selected.items()))


def _load_dictionary(path: Path, refresh: bool) -> Dict[str, dict]:
    if path.is_file() and not refresh:
        with path.open("r", encoding="utf-8") as source:
            payload = json.load(source)
        fields = payload.get("fields")
        if not isinstance(fields, list) or not fields:
            raise RuntimeError("field dictionary is malformed: " + str(path))
        return {item["fn"]: item for item in fields if isinstance(item, dict) and "fn" in item}

    page = _get_bytes(FIELD_DOC_URL, timeout=20, max_bytes=5_000_000)
    parser = _TableParser()
    parser.feed(page.decode("utf-8", errors="strict"))
    documented: Dict[str, str] = {}
    for table in parser.tables:
        for row in table:
            if len(row) >= 4 and re.fullmatch(r"FN\d+", row[0]):
                documented[row[0]] = html.unescape(row[3]).strip()
    if len(documented) < 400:
        raise RuntimeError("official TDX field page did not yield enough field definitions")

    fields = []
    for number in range(1, EXPECTED_FIELDS + 1):
        fn = "FN%d" % number
        fields.append({
            "fn": fn,
            "archive_index_zero_based": number - 1,
            "archive_layout": "float32_vector",
            "official_name_zh": documented.get(fn),
            "definition_status": "documented" if fn in documented else "undocumented",
            "source": FIELD_DOC_URL if fn in documented else None,
        })
    # The official page also documents API-only fields in the FN5651 range.
    for fn, title in sorted(documented.items(), key=lambda item: int(item[0][2:])):
        if int(fn[2:]) > EXPECTED_FIELDS:
            fields.append({
                "fn": fn,
                "archive_index_zero_based": None,
                "archive_layout": "api_only_not_present_in_gpcw_vector",
                "official_name_zh": title,
                "definition_status": "documented_api_only",
                "source": FIELD_DOC_URL,
            })
    payload = {
        "schema_version": 1,
        "source": "TongDaXin Quant official get_financial_data field documentation",
        "source_url": FIELD_DOC_URL,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "archive_mapping": "gpcw float vector position 0 maps to FN1, position 313 maps to FN314",
        "documented_definition_count": len(documented),
        "fields": fields,
    }

    def write_dictionary(temp: Path) -> None:
        with temp.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(payload, out, ensure_ascii=False, indent=2)
            out.write("\n")

    _atomic_text(path, write_dictionary)
    return {item["fn"]: item for item in fields}


def _market_from_code(code: str) -> str:
    if not re.fullmatch(r"\d{6}", code):
        return ""
    # Beijing Stock Exchange introduced the 920xxx range in 2024.
    if code.startswith("920"):
        return "BJ"
    if code[0] in "569":
        return "SH"
    if code[0] in "0123":
        return "SZ"
    if code[0] in "48":
        return "BJ"
    return ""


def _announcement_date(raw_value) -> Tuple[str, str]:
    if raw_value is None:
        return "", ""
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError):
        return "", str(raw_value)
    if numeric == 0 or not numeric.is_integer():
        return "", str(int(numeric)) if numeric.is_integer() else str(raw_value)
    raw = "%06d" % int(numeric)
    try:
        parsed = date(2000 + int(raw[:2]), int(raw[2:4]), int(raw[4:6]))
    except ValueError:
        return "", raw
    return parsed.isoformat(), raw


def _find_archive(root: Path, period: str, expected_md5: Optional[str]) -> Tuple[Path, str, int]:
    base = root / "source_data" / "tdx" / "financial_http" / period
    if not base.is_dir():
        raise RuntimeError("missing local financial archive directory: " + str(base))
    versions = sorted(path for path in base.iterdir() if path.is_dir())
    if expected_md5:
        versions = [path for path in versions if path.name.lower() == expected_md5.lower()]
    archives = []
    for version in versions:
        archives.extend(version.glob("gpcw*.zip"))
    if len(archives) != 1:
        raise RuntimeError("expected exactly one archive version for %s, found %d" % (period, len(archives)))
    archive = archives[0]
    digest = hashlib.md5()
    size = 0
    with archive.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    actual_md5 = digest.hexdigest()
    if archive.parent.name.lower() != actual_md5:
        raise RuntimeError("archive directory MD5 does not match content: " + str(archive))
    if expected_md5 and actual_md5 != expected_md5.lower():
        raise RuntimeError("local archive is not the current TDX version: " + period)
    return archive, actual_md5, size


def _write_partition(source_path: Path, output_path: Path, period: str, archive_md5: str,
                     allow_replace: bool = False, expected_count: Optional[int] = None) -> Dict[str, int]:
    source_count = 0
    occurrences: Dict[str, int] = {}
    field_hashes: Dict[str, str] = {}
    duplicate_codes = set()
    conflicting_codes = set()
    duplicate_code_rows = 0
    field_count = None
    missing_announcement = 0
    mapped_market = 0
    unmapped_market = 0
    observed_at = ""
    header = list(METADATA_COLUMNS) + ["FN%d" % n for n in range(1, EXPECTED_FIELDS + 1)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tdx-financial-", suffix=".csv.gz.tmp", dir=str(output_path.parent))
    os.close(fd)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="") as compressed:
            writer = csv.writer(compressed, lineterminator="\n")
            writer.writerow(header)
            with gzip.open(source_path, "rt", encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if line_number > MAX_ROWS_PER_REPORT:
                        raise RuntimeError("row count exceeded configured maximum in " + str(source_path))
                    row = json.loads(line)
                    if str(row.get("report_date")) != period:
                        raise RuntimeError("report date mismatch in " + str(source_path))
                    code = str(row.get("code", ""))
                    if not re.fullmatch(r"\d{6}", code):
                        raise RuntimeError("invalid security code in " + str(source_path))
                    fields = row.get("fields")
                    if not isinstance(fields, list) or len(fields) != EXPECTED_FIELDS:
                        raise RuntimeError("expected %d source fields for %s %s" % (EXPECTED_FIELDS, period, code))
                    if field_count is None:
                        field_count = len(fields)
                    occurrence = occurrences.get(code, 0) + 1
                    occurrences[code] = occurrence
                    if occurrence > 1:
                        duplicate_code_rows += 1
                        duplicate_codes.add(code)
                    vector_hash = hashlib.sha256(
                        json.dumps(fields, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    ).hexdigest()
                    if code in field_hashes and field_hashes[code] != vector_hash:
                        conflicting_codes.add(code)
                    else:
                        field_hashes.setdefault(code, vector_hash)
                    announcement, raw_announcement = _announcement_date(fields[ANNOUNCEMENT_FN - 1])
                    if not announcement:
                        missing_announcement += 1
                    market = _market_from_code(code)
                    if market:
                        mapped_market += 1
                    else:
                        unmapped_market += 1
                    observed_at = observed_at or str(row.get("observed_at", ""))
                    values = []
                    for value in fields:
                        if value is None:
                            values.append("")
                        elif isinstance(value, (int, float)):
                            values.append(repr(value))
                        else:
                            raise RuntimeError("non-numeric source value for %s %s" % (period, code))
                    writer.writerow([
                        source_count + 1, occurrence, period, code, market, announcement, raw_announcement,
                        archive_md5, row.get("observed_at", ""),
                    ] + values)
                    source_count += 1
        if source_count == 0:
            raise RuntimeError("no records in " + str(source_path))
        if expected_count is not None and source_count != expected_count:
            raise RuntimeError("source row count disagrees with the pinned archive manifest for " + period)
        # Validate the complete compressed table before making it visible.
        with gzip.open(temporary, "rt", encoding="utf-8", newline="") as check:
            reader = csv.reader(check)
            written_header = next(reader, None)
            if written_header != header:
                raise RuntimeError("CSV header validation failed for " + period)
            checked = 0
            for data_row in reader:
                if len(data_row) != len(header):
                    raise RuntimeError("CSV field count validation failed for " + period)
                checked += 1
            if checked != source_count:
                raise RuntimeError("CSV record count validation failed for " + period)
        if output_path.exists() and not allow_replace:
            raise RuntimeError("refusing to overwrite existing output: " + str(output_path))
        os.replace(temporary, str(output_path))
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return {
        "record_count": source_count,
        "unique_securities": len(occurrences),
        "duplicate_code_rows": duplicate_code_rows,
        "duplicate_codes": len(duplicate_codes),
        "conflicting_duplicate_codes": len(conflicting_codes),
        "field_count": field_count or 0,
        "announce_date_missing": missing_announcement,
        "market_mapped": mapped_market,
        "market_unmapped": unmapped_market,
        "observed_at": observed_at,
    }


def _setup_logging(path: Optional[Path]) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(path), encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_existing_partition(path: Path, period: str, archive_md5: str) -> Dict[str, int]:
    expected_header = list(METADATA_COLUMNS) + ["FN%d" % n for n in range(1, EXPECTED_FIELDS + 1)]
    count = 0
    occurrences: Dict[str, int] = {}
    duplicate_code_rows = 0
    duplicate_codes = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != expected_header:
            raise RuntimeError("existing partition has an unexpected header: " + str(path))
        for row in reader:
            if len(row) != len(expected_header) or row[2] != period or row[7] != archive_md5:
                raise RuntimeError("existing partition failed validation: " + str(path))
            code = row[3]
            expected_occurrence = occurrences.get(code, 0) + 1
            if row[0] != str(count + 1) or row[1] != str(expected_occurrence):
                raise RuntimeError("existing partition source row order failed validation: " + str(path))
            occurrences[code] = expected_occurrence
            if expected_occurrence > 1:
                duplicate_code_rows += 1
                duplicate_codes.add(code)
            count += 1
            if count > MAX_ROWS_PER_REPORT:
                raise RuntimeError("existing partition exceeds row limit: " + str(path))
    if count == 0:
        raise RuntimeError("existing partition is empty: " + str(path))
    return {
        "record_count": count,
        "unique_securities": len(occurrences),
        "duplicate_code_rows": duplicate_code_rows,
        "duplicate_codes": len(duplicate_codes),
    }


def _write_manifest(path: Path, reports: Dict[str, dict], verified_upstream: bool,
                    checked_at: Optional[str], quality_report_current: bool = False) -> None:
    manifest = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "dataset": "TongDaXin financial archive facts",
        "verified_upstream": verified_upstream,
        "upstream_checked_at": checked_at,
        "field_dictionary": "field_dictionary.json",
        "quality_report": "quality_report.json",
        "quality_report_current": quality_report_current,
        "reports": dict(sorted(reports.items())),
    }

    def write(temp: Path) -> None:
        with temp.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2)
            out.write("\n")

    _atomic_text(path, write)


def _write_readme(path: Path) -> None:
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if "quality_report.json" not in existing:
            with path.open("a", encoding="utf-8", newline="\n") as out:
                out.write("\n## 质量报告\n\n`quality_report.json` 列出每期重复代码、差异字段和公告日期不可用记录。训练前请先处理这些异常，不要按代码直接去重。\n")
        return
    text = """# 通达信财报历史快照

本目录保存通达信公开 `gpcw*.zip` 财务归档的平铺版本，按报告期和归档 MD5 分区。每行对应源文件中的一条记录，`FN1` 至 `FN658` 按通达信归档向量原顺序展开；字段名、官方中文释义、是否有归档位置见 `field_dictionary.json`。`manifest.json` 记录每期来源文件、校验值、源行数和公告日期覆盖情况。

## 字段约定

- `source_record_number` 是源文件行号，`code_occurrence` 是同一代码在该报告期内的出现序号；源文件中的重复证券行全部保留，不合并。
- `report_date` 是报告期，`code` 是六位证券代码。
- `market_from_code` 按证券代码前缀推断为 `SH`、`SZ` 或 `BJ`；无法判断时留空。通达信归档中的市场字节不可靠，因此不直接用它填交易所。
- `announce_date` 由 `FN314` 的 `YYMMDD` 值转换为日期，`announce_date_raw` 保留原始六位值。零值或无效日期不猜测，转换结果留空。
- `archive_md5` 标识来源归档版本；同一报告期后续若通达信发布修订版本，会使用新的 MD5 分区，旧版本不覆盖。
- `quality_report.json` 列出每期重复代码、冲突字段和公告日期不可用记录，便于训练前显式处理。
- 数值按源文件的 float32 值保留，不做单位换算或空值填补。通达信文档说明空值可能以 0 表示，因此 0 既可能是真实数值，也可能代表缺失/不适用。
- 文档未解释的归档位置以 `FN###` 标识；通达信 API 文档中的 `FN5651` 等扩展字段没有对应的 gpcw 向量位置，不伪造归档值。
- 同一证券代码如果出现多条且字段值有差异，应先按 `source_record_number` 回查原始归档；不要在模型样本中不加判断地重复计权。

## 来源与使用限制

字段释义来自[通达信量化平台财务数据文档](https://help.tdx.com.cn/quant/docs/markdown/TdxQuant.md/mindoc-1h10m001ic888.html)。这些文件是归档时可获取的报告快照，不是完整的逐次公告/重述历史；即使有公告日期，也不能据此宣称数据完全 point-in-time 无偏。训练时应按公告日期控制可用时点，并注意退市股票覆盖和字段零值歧义。

## 更新

先运行 `tdx_financial_archive_backfill.py` 下载/校验官方归档并写出精确版本清单，再运行：

```text
python tdx_financial_archive_backfill.py --from-year 2017 --root D:/tool/dataset --log-file D:/tool/dataset/logs/tdx_financial_facts/archive_backfill.log
python tdx_financial_facts.py --from-year 2017 --root D:/tool/dataset --archive-manifest D:/tool/dataset/source_data/tdx/financial_http/current_manifest.json --log-file D:/tool/dataset/logs/tdx_financial_facts/materialize.log
```

脚本校验官方清单中的 MD5 和文件大小，拒绝覆盖已有分区，并逐期记录完成进度。新财报期按新的报告日期增加分区；修订版使用新的 MD5 子目录。
"""
    _atomic_text(path, lambda temp: temp.write_text(text, encoding="utf-8"))


def _build_quality_report(output_root: Path, reports: Dict[str, dict],
                          field_dictionary: Dict[str, dict], started: float) -> dict:
    per_report = {}
    aggregate = {
        "source_rows": 0,
        "unique_securities": 0,
        "duplicate_code_rows": 0,
        "duplicate_codes": 0,
        "conflicting_duplicate_codes": 0,
        "announce_date_unavailable_rows": 0,
        "unmapped_market_rows": 0,
    }
    dataset_root = output_root.parents[2]
    for period, meta in sorted(reports.items()):
        if time.monotonic() - started >= MAX_RUNTIME_SECONDS:
            raise RuntimeError("financial facts quality audit exceeded the 15-minute runtime limit")
        path = dataset_root / meta["table_path"]
        code_rows: Dict[str, List[str]] = {}
        missing_dates = []
        unmapped_markets = []
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                code = row["code"]
                code_rows.setdefault(code, []).append(row["source_record_number"])
                if not row["announce_date"]:
                    missing_dates.append({
                        "code": code,
                        "source_record_number": int(row["source_record_number"]),
                        "announce_date_raw": row["announce_date_raw"],
                    })
                if not row["market_from_code"]:
                    unmapped_markets.append(code)
        duplicates = {code: rows for code, rows in code_rows.items() if len(rows) > 1}
        differences: Dict[str, set] = {code: set() for code in duplicates}
        if duplicates:
            first_vectors = {}
            with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    code = row["code"]
                    if code not in duplicates:
                        continue
                    vector = [row["FN%d" % n] for n in range(1, EXPECTED_FIELDS + 1)]
                    if code not in first_vectors:
                        first_vectors[code] = vector
                    else:
                        for index, (first, current) in enumerate(zip(first_vectors[code], vector), 1):
                            if first != current:
                                differences[code].add("FN%d" % index)
        duplicate_details = []
        for code, source_rows in sorted(duplicates.items()):
            conflicting_fields = []
            for fn in sorted(differences[code], key=lambda value: int(value[2:])):
                definition = field_dictionary.get(fn, {})
                conflicting_fields.append({
                    "fn": fn,
                    "official_name_zh": definition.get("official_name_zh"),
                })
            duplicate_details.append({
                "code": code,
                "source_record_numbers": [int(value) for value in source_rows],
                "occurrences": len(source_rows),
                "conflicting_fields": conflicting_fields,
            })
        stats = {
            "source_rows": sum(len(rows) for rows in code_rows.values()),
            "unique_securities": len(code_rows),
            "duplicate_code_rows": sum(len(rows) - 1 for rows in duplicates.values()),
            "duplicate_codes": len(duplicates),
            "conflicting_duplicate_codes": sum(1 for code in duplicates if differences[code]),
            "announce_date_unavailable_rows": len(missing_dates),
            "unmapped_market_rows": len(unmapped_markets),
        }
        for key, value in stats.items():
            if key in aggregate:
                aggregate[key] += value
        if stats["source_rows"] != meta.get("record_count"):
            raise RuntimeError("quality audit row count disagrees with manifest for " + period)
        if stats["conflicting_duplicate_codes"] != meta.get("conflicting_duplicate_codes"):
            raise RuntimeError("quality audit duplicate count disagrees with manifest for " + period)
        per_report[period] = {
            **stats,
            "duplicate_security_records": duplicate_details,
            "announce_date_unavailable": missing_dates,
            "unmapped_market_codes": unmapped_markets,
        }
    if time.monotonic() - started >= MAX_RUNTIME_SECONDS:
        raise RuntimeError("financial facts quality audit exceeded the 15-minute runtime limit")
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "report_date_range": [min(per_report), max(per_report)] if per_report else [],
        "period_count": len(per_report),
        "aggregate": aggregate,
        "reports": per_report,
    }

    def write_quality(temp: Path) -> None:
        with temp.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
            out.write("\n")

    _atomic_text(output_root / "quality_report.json", write_quality)
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-year", type=int, default=2017)
    parser.add_argument("--to-year", type=int, default=datetime.now().year)
    parser.add_argument("--root", type=Path, default=Path("D:/tool/dataset"))
    parser.add_argument("--archive-manifest", type=Path,
                        help="consume the exact official versions pinned by the preceding backfill task")
    parser.add_argument("--verify-upstream", action="store_true",
                        help="compare each local archive with the current official TDX list")
    parser.add_argument("--refresh-dictionary", action="store_true",
                        help="refresh field names from TDX's public field documentation")
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if not 2000 <= args.from_year <= args.to_year <= datetime.now().year:
        parser.error("invalid year range")
    if args.verify_upstream and args.archive_manifest:
        parser.error("use --verify-upstream or --archive-manifest, not both")
    _setup_logging(args.log_file)

    output_root = args.root / "source_data" / "tdx" / "financial_facts"
    dictionary_path = output_root / "field_dictionary.json"
    manifest_path = output_root / "manifest.json"
    field_dictionary = _load_dictionary(dictionary_path, args.refresh_dictionary)
    if "FN314" not in field_dictionary or field_dictionary["FN314"].get("archive_index_zero_based") != 313:
        raise RuntimeError("field dictionary does not confirm FN314 archive position")
    started = time.monotonic()

    archive_manifest = None
    if args.archive_manifest:
        if not args.archive_manifest.is_file():
            raise RuntimeError("archive version manifest is missing: " + str(args.archive_manifest))
        with args.archive_manifest.open("r", encoding="utf-8") as source:
            archive_manifest = json.load(source)
        if not archive_manifest.get("verified_upstream") or not archive_manifest.get("retrieved_at"):
            raise RuntimeError("archive version manifest is not marked as upstream-verified")
        if args.from_year < int(archive_manifest.get("from_year", 0)) or args.to_year > int(archive_manifest.get("to_year", 0)):
            raise RuntimeError("requested years fall outside the archive manifest coverage")
        selected = {}
        for period, item in archive_manifest.get("reports", {}).items():
            if not re.fullmatch(r"\d{8}", period) or not args.from_year <= int(period[:4]) <= args.to_year:
                continue
            if _period_from_name(str(item.get("archive_name", ""))) != period:
                raise RuntimeError("archive manifest period/name mismatch: " + period)
            digest = str(item.get("archive_md5", "")).lower()
            size = item.get("archive_bytes")
            if not re.fullmatch(r"[0-9a-f]{32}", digest) or not isinstance(size, int) or size <= 0:
                raise RuntimeError("invalid archive version entry: " + period)
            record_count = item.get("record_count")
            if not isinstance(record_count, int) or not 0 < record_count <= MAX_ROWS_PER_REPORT:
                raise RuntimeError("invalid source record count in archive manifest: " + period)
            selected[period] = {
                "name": item["archive_name"], "md5": digest, "size": size,
                "record_count": record_count,
                "archive_path": item.get("archive_path"),
                "records_path": item.get("records_path"),
            }
        if not selected:
            raise RuntimeError("archive manifest has no versions in the requested year range")
    else:
        selected = {}

    official = _current_listing(args.from_year, args.to_year) if args.verify_upstream else {}
    if args.verify_upstream:
        selected = official
    elif not args.archive_manifest:
        if not manifest_path.is_file():
            raise RuntimeError("first run requires --verify-upstream to pin official archive versions")
        with manifest_path.open("r", encoding="utf-8") as source:
            previous = json.load(source)
        selected = {
            period: {"name": item["archive_name"], "md5": item["archive_md5"], "size": item["archive_bytes"]}
            for period, item in previous.get("reports", {}).items()
            if args.from_year <= int(period[:4]) <= args.to_year
        }
        if not selected:
            raise RuntimeError("manifest has no archive versions in the requested year range")

    if len(selected) > MAX_REPORTS:
        raise RuntimeError("archive count exceeded the configured maximum")
    reports: Dict[str, dict] = {}
    previous_manifest = {}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as source:
            previous_manifest = json.load(source)
        reports.update(previous_manifest.get("reports", {}))
    checked_at = (
        datetime.now(timezone.utc).isoformat() if args.verify_upstream
        else archive_manifest.get("retrieved_at") if archive_manifest
        else None
    )
    upstream_verified = bool(
        args.verify_upstream
        or (archive_manifest and archive_manifest.get("verified_upstream"))
        or previous_manifest.get("verified_upstream", False)
    )
    for number, (period, listing_item) in enumerate(sorted(selected.items(), reverse=True), 1):
        if time.monotonic() - started >= MAX_RUNTIME_SECONDS:
            raise RuntimeError("financial facts materializer exceeded the 15-minute runtime limit")
        archive, digest, archive_size = _find_archive(args.root, period, listing_item["md5"])
        if archive_size != int(listing_item["size"]):
            raise RuntimeError("official size mismatch for " + period)
        source_records = archive.parent / "records.jsonl.gz"
        if not source_records.is_file():
            raise RuntimeError("missing parsed source records: " + str(source_records))
        if archive_manifest:
            archive_relative = str(archive.relative_to(args.root)).replace("\\", "/")
            records_relative = str(source_records.relative_to(args.root)).replace("\\", "/")
            if listing_item.get("archive_path") != archive_relative or listing_item.get("records_path") != records_relative:
                raise RuntimeError("archive paths disagree with the pinned source manifest: " + period)
        target_dir = output_root / period / digest
        target = target_dir / "records.csv.gz"
        rebuild_old_schema = False
        if target.exists():
            previous = reports.get(period, {})
            if previous.get("archive_md5") != digest or previous.get("table_path") != str(target.relative_to(args.root)).replace("\\", "/"):
                raise RuntimeError("output exists without a matching manifest entry; refusing to overwrite: " + str(target))
            if previous.get("table_sha256") != _sha256(target):
                raise RuntimeError("existing output hash does not match the manifest: " + str(target))
            if previous.get("output_schema_version") == OUTPUT_SCHEMA_VERSION:
                counts = _validate_existing_partition(target, period, digest)
                if counts.get("record_count") != previous.get("record_count"):
                    raise RuntimeError("existing output row count does not match the manifest: " + str(target))
                if listing_item.get("record_count") is not None and counts["record_count"] != listing_item["record_count"]:
                    raise RuntimeError("existing output row count disagrees with the pinned archive manifest: " + period)
                LOG.info("[%d/%d] already validated %s (%d rows; %d securities)", number, len(selected), period,
                         counts["record_count"], counts["unique_securities"])
                continue
            rebuild_old_schema = True
            LOG.info("[%d/%d] migrating verified older table schema for %s", number, len(selected), period)
        LOG.info("[%d/%d] materializing %s (%s bytes)", number, len(selected), period, archive_size)
        counts = _write_partition(source_records, target, period, digest, allow_replace=rebuild_old_schema,
                                  expected_count=listing_item.get("record_count"))
        if counts["conflicting_duplicate_codes"]:
            LOG.warning("%s contains %d duplicate codes with differing field vectors; all rows are retained",
                        period, counts["conflicting_duplicate_codes"])
        reports[period] = {
            "archive_name": archive.name,
            "archive_md5": digest,
            "archive_bytes": archive_size,
            "archive_url": LISTING_URL.rsplit("/", 1)[0] + "/" + archive.name,
            "table_path": str(target.relative_to(args.root)).replace("\\", "/"),
            "table_bytes": target.stat().st_size,
            "table_sha256": _sha256(target),
            "source_records_sha256": _sha256(source_records),
            "output_schema_version": OUTPUT_SCHEMA_VERSION,
            "report_date": period,
            "field_layout": "FN1..FN658, vector index = FN number - 1",
            **counts,
        }
        LOG.info("%s: %d source rows, %d securities, %d numeric fields, %d duplicate codes (%d conflicting), %d announcement dates missing; %.2f MB gzip",
                 period, counts["record_count"], counts["unique_securities"], counts["field_count"],
                 counts["duplicate_codes"], counts["conflicting_duplicate_codes"],
                 counts["announce_date_missing"], target.stat().st_size / 1_000_000)
        _write_manifest(manifest_path, reports, upstream_verified,
                        checked_at or (previous_manifest.get("upstream_checked_at") if manifest_path.exists() else None))

    if time.monotonic() - started >= MAX_RUNTIME_SECONDS:
        raise RuntimeError("financial facts materializer exceeded the 15-minute runtime limit")
    quality = _build_quality_report(output_root, reports, field_dictionary, started)
    LOG.info("Quality audit: %d rows; %d repeated codes (%d conflicting); %d unavailable announcement dates",
             quality["source_rows"], quality["duplicate_codes"],
             quality["conflicting_duplicate_codes"], quality["announce_date_unavailable_rows"])
    _write_manifest(manifest_path, reports, upstream_verified,
                    checked_at or (previous_manifest.get("upstream_checked_at") if manifest_path.exists() else None),
                    quality_report_current=True)
    _write_readme(output_root / "README.md")
    if archive_manifest and reports.keys() == archive_manifest["reports"].keys():
        from build_tdx_financial_pit_view import build as build_pit
        from build_tdx_financial_restatement_catalog import publish
        from finalize_tdx_financial_training_view import build as build_training

        training = output_root.parent / "financial_facts_training"
        metadata = training / "manifest.json"
        prior = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
        tables = {date: item["table_sha256"] for date, item in reports.items()}
        if tables != prior.get("source_tables") or not (training / "records.csv.gz").is_file():
            build_pit(args.root)
            build_training(args.root)
        publish(args.root)
    LOG.info("Completed %d report partitions; manifest: %s", len(reports), manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
