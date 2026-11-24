"""Export canonical historical data from the installed TongDaXin TDXQuant client.

The script writes one source-of-truth archive under
dataset/source_data/tdxquant_canonical. It never copies the existing TDX
minute, financial or index archives. The terminal must be running and logged
in; professional financial tables must be downloaded in the terminal first.

Examples:
  D:/tool/pyclient/python396/python.exe etl/tdxquant_canonical_export.py --mode gb --root D:/tool/dataset
  D:/tool/pyclient/python396/python.exe etl/tdxquant_canonical_export.py --mode constituents --root D:/tool/dataset
  D:/tool/pyclient/python396/python.exe etl/tdxquant_canonical_export.py --mode financial --root D:/tool/dataset --symbols 600000.SH
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG = logging.getLogger("tdxquant_canonical_export")
CHINA = timezone(timedelta(hours=8))
CLIENT_ROOT = Path(r"D:\tool\tdx64_client")
PLUGIN_ROOT = CLIENT_ROOT / "PYPlugins" / "sys"
DEFAULT_ROOT = Path(r"D:\tool\dataset")
INDEX_MODES = {"CSI300": "23", "CSI500": "24", "CSI1000": "25"}
FINANCIAL_FIELDS = ["Fn193", "Fn194", "Fn195", "Fn196", "Fn197"]


def init_tq() -> Any:
    if not PLUGIN_ROOT.is_dir():
        raise FileNotFoundError(f"TDXQuant plugin not found: {PLUGIN_ROOT}")
    sys.path.insert(0, str(PLUGIN_ROOT))
    from tqcenter import tq
    result = tq.initialize(__file__)
    LOG.info("TDXQuant version=%s initialized=%s", tq.get_version(), result)
    return tq


def atomic_gzip(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tdxquant-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        with gzip.open(temp, "rt", encoding="utf-8") as source:
            if sum(1 for line in source if line.strip()) != len(rows):
                raise ValueError(f"staged row count mismatch: {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_manifest(root: Path, mode: str, metadata: dict[str, Any]) -> None:
    path = root / "source_data" / "tdxquant_canonical" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "schema_version": 1, "dataset": "TDXQuant canonical export",
        "source": "D:/tool/tdx64_client/PYPlugins/sys/tqcenter.py",
        "modes": {},
    }
    existing["generated_at"] = datetime.now(CHINA).isoformat()
    existing["modes"][mode] = metadata
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_symbols(root: Path, explicit: list[str] | None) -> list[str]:
    if explicit:
        return sorted(set(explicit))
    path = root / "source_data" / "tdx" / "securities" / "20261119.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError("pass --symbols or provide the TDX securities snapshot")
    result: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            data = json.loads(line).get("data", {})
            market = {0: "SZ", 1: "SH", 2: "BJ"}.get(data.get("market"))
            code = str(data.get("code", ""))
            if market and len(code) == 6:
                result.add(f"{code}.{market}")
    return sorted(result)


def export_gb(tq: Any, root: Path, symbols: list[str], dates: list[str]) -> int:
    target = root / "source_data" / "tdxquant_canonical" / "share_capital" / "by_symbol.jsonl.gz"
    existing: dict[str, dict[str, Any]] = {}
    if target.exists():
        with gzip.open(target, "rt", encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                existing[item["symbol"]] = item
    rows = []
    for index, symbol in enumerate(symbols, 1):
        if symbol in existing and all(any(row.get("Date") == int(day) for row in existing[symbol].get("rows", [])) for day in dates):
            rows.append(existing[symbol])
            continue
        try:
            values = tq.get_gb_info(stock_code=symbol, date_list=dates, count=len(dates))
            rows.append({"symbol": symbol, "rows": values, "source": "tdxquant.get_gb_info",
                         "observed_at": datetime.now(CHINA).isoformat()})
        except Exception as exc:
            rows.append({"symbol": symbol, "rows": [], "error": f"{type(exc).__name__}: {exc}",
                         "source": "tdxquant.get_gb_info", "observed_at": datetime.now(CHINA).isoformat()})
        if index % 100 == 0 or index == len(symbols):
            LOG.info("gb progress %s/%s", index, len(symbols))
    rows.extend(existing[symbol] for symbol in existing if symbol not in {row.get("symbol") for row in rows})
    atomic_gzip(target, rows)
    write_manifest(root, "gb", {"file": str(target), "symbols": len(symbols), "requested_dates": dates})
    return 0


def export_constituents(tq: Any, root: Path) -> int:
    rows = []
    observed = datetime.now(CHINA).isoformat()
    for name, list_type in INDEX_MODES.items():
        values = tq.get_stock_list(list_type, list_type=1)
        rows.append({"index": name, "list_type": list_type, "asof": observed,
                     "has_weights": False, "members": values, "source": "tdxquant.get_stock_list"})
        LOG.info("%s members=%s", name, len(values))
    target = root / "source_data" / "tdxquant_canonical" / "index_constituents" / "current.jsonl.gz"
    atomic_gzip(target, rows)
    write_manifest(root, "constituents", {"file": str(target), "indexes": list(INDEX_MODES), "historical": False})
    return 0


def export_financial(tq: Any, root: Path, symbols: list[str], start: str, end: str) -> int:
    rows = []
    for index, symbol in enumerate(symbols, 1):
        values = tq.get_financial_data(stock_list=[symbol], field_list=FINANCIAL_FIELDS,
                                       start_time=start, end_time=end, report_type="announce_time")
        frame = values.get(symbol)
        payload = frame.to_dict(orient="records") if hasattr(frame, "to_dict") else values
        if not payload or all(item.get("announce_time") is None for item in payload if isinstance(item, dict)):
            raise RuntimeError(f"TDXQuant professional financial data unavailable for {symbol}; download it in the terminal first")
        rows.append({"symbol": symbol, "rows": payload, "fields": FINANCIAL_FIELDS,
                     "source": "tdxquant.get_financial_data", "observed_at": datetime.now(CHINA).isoformat()})
        if index % 25 == 0 or index == len(symbols):
            LOG.info("financial progress %s/%s", index, len(symbols))
    target = root / "source_data" / "tdxquant_canonical" / "financial_announce" / "by_symbol.jsonl.gz"
    atomic_gzip(target, rows)
    write_manifest(root, "financial", {"file": str(target), "symbols": len(symbols),
                                       "fields": FINANCIAL_FIELDS, "requested_range": [start, end],
                                       "professional_data_required": True})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["gb", "constituents", "financial", "daily"], required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--symbols", nargs="*")
    parser.add_argument("--start", default="20170101")
    parser.add_argument("--end", default="20261231")
    parser.add_argument("--dates", nargs="*", default=["20170101", "20200101", "20260101"])
    parser.add_argument("--max-symbols", type=int)
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler()] + ([logging.FileHandler(args.log_file, encoding="utf-8")] if args.log_file else []),
                        force=True)
    tq = init_tq()
    try:
        if args.mode == "constituents":
            return export_constituents(tq, args.root.resolve())
        symbols = load_symbols(args.root.resolve(), args.symbols)
        if args.max_symbols:
            symbols = symbols[:args.max_symbols]
        if args.mode == "daily":
            rc = export_constituents(tq, args.root.resolve())
            return rc or export_gb(tq, args.root.resolve(), symbols, [datetime.now(CHINA).strftime("%Y%m%d")])
        if args.mode == "gb":
            return export_gb(tq, args.root.resolve(), symbols, args.dates)
        return export_financial(tq, args.root.resolve(), symbols, args.start, args.end)
    finally:
        tq.close()


if __name__ == "__main__":
    raise SystemExit(main())
