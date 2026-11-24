"""Run resumable BaoStock financial-indicator backfills from newest to oldest.

Example:
    python baostock_financial_backfill.py --from-year 2017 --to-year 2026 \
        --root D:\\tool\\dataset

Each year/quarter is delegated to baostock_financial_import.py. Existing
completed partitions are retained and skipped, so rerunning resumes safely.
The process exits nonzero on the first failed quarter; rerun after resolving
the reported source/network issue.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path


LOG = logging.getLogger("baostock_financial_backfill")
FAMILIES = (
    "profitability",
    "balance_metrics",
    "cashflow_metrics",
    "growth_metrics",
    "operation_metrics",
    "dupont_metrics",
)


def quarter_is_complete(root: Path, year: int, quarter: int, parts: int) -> bool:
    period = f"{year}Q{quarter}"
    for family in FAMILIES:
        folder = root / "source_data" / "baostock" / "financial" / family / period
        files = [folder / f"part-{i:04d}.jsonl.gz" for i in range(1, parts + 1)]
        if not all(path.is_file() and path.stat().st_size > 0 for path in files):
            return False
        # Validate gzip integrity, rather than treating mere file presence as success.
        try:
            for path in files:
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    first = stream.readline()
                    if not first:
                        return False
        except (OSError, EOFError):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-year", type=int, default=2017)
    parser.add_argument("--to-year", type=int, default=datetime.now().year)
    parser.add_argument("--root", type=Path, default=Path("D:/tool/dataset"))
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--quarter-timeout-seconds", type=int, default=21600,
                        help="hard timeout per quarter; default 6 hours")
    args = parser.parse_args()
    if (args.from_year < 2000 or args.to_year > datetime.now().year
            or args.from_year > args.to_year or args.quarter_timeout_seconds < 1):
        parser.error("invalid year range")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Universe size is stable for this importer; the final batch may be shorter.
    universe = 5475
    parts = (universe + args.batch_size - 1) // args.batch_size
    # Financial reports arrive after the quarter closes. Avoid scheduling an
    # impossible current/future reporting period (e.g. Q4 in November).
    month = datetime.now().month
    if month >= 10:
        latest_year, latest_quarter = datetime.now().year, 3
    elif month >= 7:
        latest_year, latest_quarter = datetime.now().year, 2
    elif month >= 4:
        latest_year, latest_quarter = datetime.now().year, 1
    else:
        latest_year, latest_quarter = datetime.now().year - 1, 4
    periods = [
        (year, quarter)
        for year in range(args.to_year, args.from_year - 1, -1)
        for quarter in range(min(4, latest_quarter if year == latest_year else 4), 0, -1)
        if year <= latest_year
    ]
    importer = Path(__file__).with_name("baostock_financial_import.py")
    log_dir = args.log_dir or args.root / "logs" / "baostock_import"

    for year, quarter in periods:
        period = f"{year}Q{quarter}"
        if quarter_is_complete(args.root, year, quarter, parts):
            LOG.info("%s already complete; skipping", period)
            continue
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"financial_{period}.log"
        command = [
            sys.executable, "-u", str(importer),
            "--year", str(year), "--quarter", str(quarter),
            "--batch-size", str(args.batch_size), "--root", str(args.root),
            "--log-file", str(log_path),
        ]
        LOG.info("Starting %s; output log: %s", period, log_path)
        try:
            with log_path.open("a", encoding="utf-8") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=args.quarter_timeout_seconds, check=False)
                code = process.returncode
        except subprocess.TimeoutExpired:
            LOG.error("%s exceeded %d seconds; child process was terminated; rerun to resume",
                      period, args.quarter_timeout_seconds)
            return 124
        if code:
            LOG.error("%s failed with exit code %d; completed partitions were retained", period, code)
            return code
        LOG.info("%s completed", period)
    LOG.info("Backfill range %d–%d completed", args.from_year, args.to_year)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
