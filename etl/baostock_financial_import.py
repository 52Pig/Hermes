"""Backfill BaoStock point-in-time financial indicator records.

Examples (use the Python environment that has baostock installed):
    python baostock_financial_import.py --year 2026 --quarter 3
    python baostock_financial_import.py --year 2023 --quarter 4 --batch-size 50

Records are grouped by report quarter and API family under
dataset/source_data/baostock/financial. Each completed batch is published
atomically and retained on reruns. A failed API response yields a nonzero exit.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


LOG = logging.getLogger("baostock_financial_import")
DATASET = Path("D:/tool/dataset")
TABLES: tuple[tuple[str, str], ...] = (
    ("profitability", "query_profit_data"),
    ("balance_metrics", "query_balance_data"),
    ("cashflow_metrics", "query_cash_flow_data"),
    ("growth_metrics", "query_growth_data"),
    ("operation_metrics", "query_operation_data"),
    ("dupont_metrics", "query_dupont_data"),
)
MAX_ROWS_PER_SECURITY_QUERY = 100


def normalize_code(value: str) -> str | None:
    value = str(value).strip().lower()
    if re.fullmatch(r"(?:sh|sz|bj)\.\d{6}", value):
        return value
    if not re.fullmatch(r"\d{6}", value):
        return None
    prefix = value[0]
    market = "sh" if prefix in "569" else "bj" if prefix in "48" else "sz"
    return f"{market}.{value}"


def load_universe(root: Path) -> list[str]:
    codes: set[str] = set()
    daily_dir = root / "baostock_qfq_daily_2017_2021"
    if daily_dir.is_dir():
        for path in daily_dir.glob("*.csv"):
            code = normalize_code(path.stem)
            if code:
                codes.add(code)
    tdx_roster = root / "source_data" / "tdx" / "securities" / "20261119.jsonl.gz"
    if tdx_roster.is_file():
        with gzip.open(tdx_roster, "rt", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line).get("data", {})
                market = {0: "sz", 1: "sh", 2: "bj"}.get(item.get("market"))
                code = str(item.get("code", ""))
                if market and re.fullmatch(r"\d{6}", code):
                    codes.add(f"{market}.{code}")
    if not codes:
        raise RuntimeError(f"No BaoStock securities found under {root}")
    return sorted(codes)


def publish_batch(path: Path, records: list[dict]) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".baostock-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with gzip.open(tmp_name, "wt", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        try:
            os.link(tmp_name, path)
        except FileExistsError:
            pass
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def read_result(rs) -> tuple[list[dict], str, str]:
    if str(rs.error_code) != "0":
        raise RuntimeError(f"BaoStock error {rs.error_code}: {rs.error_msg}")
    fields = list(rs.fields)
    rows = []
    while True:
        # Check the response state on every step. A bad session/result must
        # never be fed repeatedly into next(), which can otherwise spin.
        if str(rs.error_code) != "0":
            raise RuntimeError(f"BaoStock iteration error {rs.error_code}: {rs.error_msg}")
        if not rs.next():
            if str(rs.error_code) != "0":
                raise RuntimeError(f"BaoStock iteration error {rs.error_code}: {rs.error_msg}")
            break
        rows.append(dict(zip(fields, rs.get_row_data())))
        if len(rows) > MAX_ROWS_PER_SECURITY_QUERY:
            raise RuntimeError(
                f"BaoStock returned more than {MAX_ROWS_PER_SECURITY_QUERY} rows "
                "for one security/report quarter; refusing to continue"
            )
        if str(rs.error_code) != "0":
            raise RuntimeError(f"BaoStock iteration error {rs.error_code}: {rs.error_msg}")
    return rows, str(rs.error_code), str(rs.error_msg)


def query_with_retry(call: Callable, code: str, year: int, quarter: int) -> list[dict]:
    last_error = None
    for attempt in range(5):
        try:
            result, _, _ = read_result(call(code, year, quarter))
            return result
        except Exception as exc:
            last_error = exc
            # BaoStock occasionally drops its anonymous session during long
            # runs. Re-login before retrying so the batch can resume cleanly.
            if "10001001" in str(exc) or "not logged" in str(exc).lower():
                login = bs.login()
                if str(login.error_code) != "0":
                    last_error = RuntimeError(
                        f"session expired and relogin failed: {login.error_code} {login.error_msg}"
                    )
            if attempt < 4:
                time.sleep(min(2.0 * (attempt + 1), 10.0))
    raise RuntimeError(f"{code}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--quarter", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--root", type=Path, default=DATASET)
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.year < 2000 or args.year > datetime.now().year or args.batch_size < 1:
        parser.error("invalid year or batch size")

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")

    import baostock as bs

    globals()["bs"] = bs

    universe = load_universe(args.root)
    LOG.info("Universe: %d unique securities from historical files and current TDX roster", len(universe))
    login = bs.login()
    if str(login.error_code) != "0":
        raise RuntimeError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
    errors = []
    period = f"{args.year}Q{args.quarter}"
    observed_at = datetime.now(timezone.utc).isoformat()
    try:
        chunks = [universe[i:i + args.batch_size] for i in range(0, len(universe), args.batch_size)]
        for table_name, api_name in TABLES:
            call = getattr(bs, api_name)
            for batch_no, symbols in enumerate(chunks, 1):
                output = args.root / "source_data" / "baostock" / "financial" / table_name / period / f"part-{batch_no:04d}.jsonl.gz"
                if output.exists():
                    continue
                records = []
                try:
                    for offset, code in enumerate(symbols, 1):
                        rows = query_with_retry(call, code, args.year, args.quarter)
                        records.append({
                            "schema_version": 1,
                            "source": "baostock",
                            "dataset": table_name,
                            "report_period": period,
                            "requested_code": code,
                            "observed_at": observed_at,
                            "rows": rows,
                        })
                        if offset % 25 == 0 or offset == len(symbols):
                            LOG.info("%s %s batch %d/%d: %d/%d securities",
                                     period, table_name, batch_no, len(chunks), offset, len(symbols))
                    publish_batch(output, records)
                except Exception as exc:
                    errors.append(f"{table_name} batch {batch_no}: {type(exc).__name__}: {exc}")
                    LOG.error("Batch failed; no file published: %s", errors[-1])
                    break
            if errors:
                break
    finally:
        bs.logout()
    if errors:
        raise RuntimeError("BaoStock import incomplete: " + "; ".join(errors))
    LOG.info("Completed %s for %d securities", period, len(universe))
    return 0


if __name__ == "__main__":
    sys.exit(main())
