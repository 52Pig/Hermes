"""Run a bounded, isolated BaoStock financial API probe.

Example:
    python baostock_safe_probe.py --table profitability --code sh.600000 \
        --year 2020 --quarter 4 --timeout-seconds 20

The query runs in a child process. Login/query errors are checked before row
iteration, iteration is capped, and the parent kills a hung child on timeout.
This script is diagnostic only and never writes dataset files.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


TABLES = {
    "profitability": "query_profit_data",
    "balance_metrics": "query_balance_data",
    "cashflow_metrics": "query_cash_flow_data",
    "growth_metrics": "query_growth_data",
    "operation_metrics": "query_operation_data",
    "dupont_metrics": "query_dupont_data",
}


def worker(table: str, code: str, year: int, quarter: int, max_rows: int) -> int:
    import baostock as bs

    login = bs.login()
    if str(login.error_code) != "0":
        print(f"Login failed: {login.error_code} {login.error_msg}", file=sys.stderr)
        return 2
    try:
        result = getattr(bs, TABLES[table])(code, year, quarter)
        if str(result.error_code) != "0":
            raise RuntimeError(f"BaoStock error {result.error_code}: {result.error_msg}")
        fields = list(result.fields)
        rows = []
        while True:
            if str(result.error_code) != "0":
                raise RuntimeError(
                    f"BaoStock iteration error {result.error_code}: {result.error_msg}"
                )
            if not result.next():
                break
            rows.append(dict(zip(fields, result.get_row_data())))
            if len(rows) > max_rows:
                raise RuntimeError(f"row limit exceeded ({max_rows})")
        if str(result.error_code) != "0":
            raise RuntimeError(f"BaoStock iteration error {result.error_code}: {result.error_msg}")
        print(json.dumps({"table": table, "code": code, "year": year,
                          "quarter": quarter, "rows": rows}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"Probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        bs.logout()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", choices=tuple(TABLES), required=True)
    parser.add_argument("--code", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--quarter", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--timeout-seconds", type=int, default=20)
    parser.add_argument("--max-rows", type=int, default=10)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    code = args.code.lower()
    if not re.fullmatch(r"(?:sh|sz|bj)\.\d{6}", code):
        parser.error("code must look like sh.600000")
    if not 2000 <= args.year <= 2100 or args.timeout_seconds < 1 or args.max_rows < 1:
        parser.error("invalid year, timeout, or row limit")
    if args._worker:
        return worker(args.table, code, args.year, args.quarter, args.max_rows)

    command = [sys.executable, str(Path(__file__).resolve()), "--_worker",
               "--table", args.table, "--code", code, "--year", str(args.year),
               "--quarter", str(args.quarter), "--max-rows", str(args.max_rows)]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace",
                                timeout=args.timeout_seconds, check=False)
    except subprocess.TimeoutExpired:
        print(f"Probe timed out after {args.timeout_seconds}s; worker process terminated.",
              file=sys.stderr)
        return 124
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
