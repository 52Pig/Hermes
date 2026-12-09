# TDX index minute archive; no QMT dependency. Run with easy_tdx's Python.
# Daily after 16:30 China time:
#   python 2_rt_download_hs_index_base_from_tdx.py --latest
# One or several days (repeat --date):
#   python 2_rt_download_hs_index_base_from_tdx.py --date 20261119 --date 20261120
# Inclusive range; exchange holidays are skipped:
#   python 2_rt_download_hs_index_base_from_tdx.py --start-date 20261116 --end-date 20261119
# Reverse backfill from TDX's oldest retained minute bar to latest close:
#   python 2_rt_download_hs_index_base_from_tdx.py --backfill
# Output: ROOT/index_data/tdx/index_minute/YYYYMMDD.jsonl.gz, one record per pool code.
# rows retain native datetime/OHLC/vol/amount/float_shares (no unit conversion).
# QFQ is requested; index adjustments normally have no corporate-action effect.
# Missing/invalid codes are explicit, never fabricated. Any such code returns exit 1.
# Re-running merges validated local rows and repairs incomplete partitions.
# TDX minute history is finite; --backfill scans to the oldest retained bars.
# Existing index_bars archives supply validated minute rows before network requests.
# --root overrides D:/tool/dataset; --workers defaults to 4. Logs also go to
# ROOT/logs/tdx_import/index_minute.log. No scheduler settings are modified here.

import argparse
import gzip
import json
import logging
import math
import os
import re
import sqlite3
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from tdx_import_storage import CHINA, DATASET

LOG = logging.getLogger("tdx_index")


def read(path):
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            yield from map(json.loads, stream)


def validate(rows, date):
    if len(rows) != 240:
        raise ValueError(f"expected 240 minutes, got {len(rows)}")
    times = [datetime.fromisoformat(row["datetime"]) for row in rows]
    if times != sorted(set(times)) or any(t.strftime("%Y%m%d") != date for t in times):
        raise ValueError("invalid trading session timestamps")
    if any(
        not (570 <= t.hour * 60 + t.minute <= 690 or 780 <= t.hour * 60 + t.minute <= 900)
        for t in times
    ):
        raise ValueError("minute timestamp outside trading sessions")
    for row in rows:
        o, h, low, c, v, a = (row[k] for k in ("open", "high", "low", "close", "vol", "amount"))
        if not all(math.isfinite(x) for x in (o, h, low, c, v, a)):
            raise ValueError("non-finite OHLC/volume/amount")
        if not (0 < low <= min(o, c) <= max(o, c) <= h and v >= 0 and a >= 0):
            raise ValueError("invalid OHLC/volume/amount")


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tdx-index-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with gzip.open(name, "wt", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def run_date(args, date, pool, api, hosts):
    target = args.root / "index_data/tdx/index_minute" / f"{date}.jsonl.gz"
    cached = {}
    fallback = {}
    for path in (args.root / "index_data/tdx/index_bars" / f"{date}.jsonl.gz", target):
        for record in read(path):
            data = record["data"]
            if data.get("period") != "MIN_1" or record.get("adjustment") != "qfq":
                continue
            try:
                validate(data["rows"], date)
            except (ValueError, KeyError, TypeError):
                if data.get("rows"):
                    fallback[(data["market"], data["code"])] = record
                continue
            cached[(data["market"], data["code"])] = record
    if all(pair in cached and cached[pair]["data"].get("status") == "complete" for pair in pool):
        LOG.info("%s: already complete (%s indexes)", date, len(pool))
        return False

    def fetch(pair):
        market, code = pair
        if pair in cached:
            return cached[pair]
        error = "no minute data on configured hosts"
        observed_at = datetime.now(CHINA).isoformat()
        for host in hosts:
            matched = []
            try:
                with api.MacClient(
                    host, timeout=5, auto_reconnect=False, heartbeat_interval=0
                ) as client:
                    for offset in range(0, 100_000, 700):
                        frame = client.get_stock_kline(
                            market,
                            code,
                            api.Period.MIN_1,
                            start=offset,
                            count=700,
                            adjust=api.Adjust.QFQ,
                        )
                        if frame.empty:
                            break
                        dates = frame.datetime.dt.strftime("%Y%m%d")
                        matched[:0] = json.loads(
                            frame[dates == date].to_json(orient="records", date_format="iso")
                        )
                        if dates.min() < date or len(frame) < 700:
                            break
                    validate(matched, date)
                    return {
                        "schema_version": 1,
                        "source": "tdx",
                        "dataset": "index_minute",
                        "partition": date,
                        "observed_at": datetime.now(CHINA).isoformat(),
                        "adjustment": "qfq",
                        "data": {
                            "market": market,
                            "code": code,
                            "period": "MIN_1",
                            "rows": matched,
                        },
                    }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if matched:
                    fallback[pair] = {
                        "schema_version": 1,
                        "source": "tdx",
                        "dataset": "index_minute",
                        "partition": date,
                        "observed_at": observed_at,
                        "adjustment": "qfq",
                        "data": {
                            "market": market,
                            "code": code,
                            "period": "MIN_1",
                            "rows": matched,
                            "status": "invalid_data",
                            "error": error,
                        },
                    }
        if (market, code) in fallback:
            record = fallback[(market, code)]
            record = {**record, "dataset": "index_minute", "data": dict(record["data"])}
            record["data"]["status"] = "invalid_data"
            record["data"]["error"] = error
            return record
        LOG.error("%s %s/%s unavailable: %s", date, market, code, error)
        return {
            "schema_version": 1,
            "source": "tdx",
            "dataset": "index_minute",
            "partition": date,
            "observed_at": datetime.now(CHINA).isoformat(),
            "adjustment": "qfq",
            "data": {
                "market": market,
                "code": code,
                "period": "MIN_1",
                "rows": [],
                "status": "unavailable",
                "error": error,
            },
        }

    records = []
    LOG.info("%s: pool=%s validated cached=%s", date, len(pool), len(cached))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, record in enumerate(executor.map(fetch, pool), 1):
            record = {**record, "dataset": "index_minute", "data": dict(record["data"])}
            if record["data"]["rows"] and record["data"].get("status") != "invalid_data":
                record["data"]["status"] = "complete"
            records.append(record)
            if index % 100 == 0 or index == len(pool):
                LOG.info("%s: checked %s/%s", date, index, len(pool))
    failed = sum(r["data"]["status"] != "complete" for r in records)
    write(target, records)
    LOG.info(
        "%s: published %s; complete=%s unavailable=%s", date, target, len(pool) - failed, failed
    )
    return bool(failed)


def backfill(args, start_date, end_date, calendar, pool, api, hosts):
    output = args.root / "index_data/tdx/index_minute"
    output.mkdir(parents=True, exist_ok=True)
    existing_complete_dates = set()
    for path in output.glob("20*.jsonl.gz"):
        date = path.name[:8]
        if not (start_date <= date <= end_date):
            continue
        states = []
        for record in read(path):
            data = record["data"]
            if data.get("period") == "MIN_1" and data.get("status") == "complete":
                try:
                    validate(data["rows"], date)
                except (ValueError, KeyError, TypeError):
                    states.append("invalid_data")
                else:
                    states.append("complete")
            else:
                states.append(data.get("status", "unavailable"))
        if len(states) == len(pool) and all(state == "complete" for state in states):
            existing_complete_dates.add(date)
    fd, db_path = tempfile.mkstemp(prefix=".tdx-index-backfill-", suffix=".sqlite", dir=output)
    os.close(fd)
    db = sqlite3.connect(db_path)
    try:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("""CREATE TABLE bars (
            date TEXT, market INTEGER, code TEXT, datetime TEXT, row TEXT,
            PRIMARY KEY(date, market, code, datetime)
        ) WITHOUT ROWID""")

        def store_rows(rows):
            db.executemany("INSERT OR IGNORE INTO bars VALUES (?,?,?,?,?)", rows)

        # Seed validated local history first; the API only needs to fill older gaps.
        for folder in ("index_bars", "index_minute"):
            for path in (args.root / "index_data/tdx" / folder).glob("*.jsonl.gz"):
                date = path.name[:8]
                if not (start_date <= date <= end_date):
                    continue
                for record in read(path):
                    data = record["data"]
                    if data.get("period") != "MIN_1":
                        continue
                    try:
                        validate(data["rows"], date)
                    except (ValueError, KeyError, TypeError):
                        if not data.get("rows"):
                            continue
                    store_rows(
                        (
                            date,
                            data["market"],
                            data["code"],
                            row["datetime"],
                            json.dumps(row, ensure_ascii=False, allow_nan=False),
                        )
                        for row in data["rows"]
                    )
            db.commit()

        def fetch(pair):
            market, code = pair
            error = "no minute history returned"
            for host in hosts:
                try:
                    collected = []
                    with api.MacClient(
                        host, timeout=8, auto_reconnect=False, heartbeat_interval=0
                    ) as client:
                        reached_start = False
                        for offset in range(0, 100_000, 700):
                            frame = client.get_stock_kline(
                                market,
                                code,
                                api.Period.MIN_1,
                                start=offset,
                                count=700,
                                adjust=api.Adjust.QFQ,
                            )
                            if frame.empty:
                                reached_start = True
                                break
                            dates = frame.datetime.dt.strftime("%Y%m%d")
                            selected = frame[(dates >= start_date) & (dates <= end_date)]
                            if not selected.empty:
                                for row in json.loads(
                                    selected.to_json(orient="records", date_format="iso")
                                ):
                                    collected.append(
                                        (
                                            row["datetime"][:10].replace("-", ""),
                                            market,
                                            code,
                                            row["datetime"],
                                            json.dumps(row, ensure_ascii=False, allow_nan=False),
                                        )
                                    )
                            if dates.min() <= start_date:
                                reached_start = True
                                break
                        else:
                            error = "history page limit reached before requested start date"
                    if not reached_start:
                        continue
                    if not collected:
                        error = "no minute history returned by this host"
                        continue
                    return pair, collected, None
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            return pair, [], error

        LOG.info(
            "Backfill %s through %s: indexes=%s hosts=%s", start_date, end_date, len(pool), hosts
        )
        for offset in range(0, len(pool), args.workers * 2):
            batch = pool[offset : offset + args.workers * 2]
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                for pair, rows, error in executor.map(fetch, batch):
                    if error:
                        LOG.warning("History query failed for %s/%s: %s", *pair, error)
                    if rows:
                        store_rows(rows)
                    db.commit()
                    LOG.info(
                        "History scanned %s/%s indexes: %s/%s bars=%s%s",
                        min(offset + batch.index(pair) + 1, len(pool)),
                        len(pool),
                        *pair,
                        len(rows),
                        " error=" + error if error else "",
                    )

        earliest, latest = db.execute("SELECT MIN(date), MAX(date) FROM bars").fetchone()
        if not earliest:
            raise RuntimeError("TDX returned no index minute history in requested range")
        dates = [date for date in calendar if earliest <= date <= min(latest, end_date)]
        dates = [date for date in dates if date not in existing_complete_dates]
        observed_at = datetime.now(CHINA).isoformat()
        incomplete = 0
        for date in reversed(dates):

            def records(date=date):
                nonlocal incomplete
                for market, code in pool:
                    items = [
                        json.loads(row[0])
                        for row in db.execute(
                            "SELECT row FROM bars WHERE date=? AND market=? AND code=? "
                            "ORDER BY datetime",
                            (date, market, code),
                        )
                    ]
                    status = "complete"
                    error = None
                    if items:
                        try:
                            validate(items, date)
                        except (ValueError, KeyError, TypeError) as exc:
                            status, error = "invalid_data", str(exc)
                    else:
                        status, error = "unavailable", "no minute bars returned for this index/date"
                    if status != "complete":
                        incomplete += 1
                    data = {
                        "market": market,
                        "code": code,
                        "period": "MIN_1",
                        "rows": items,
                        "status": status,
                    }
                    if error:
                        data["error"] = error
                    yield {
                        "schema_version": 1,
                        "source": "tdx",
                        "dataset": "index_minute",
                        "partition": date,
                        "observed_at": observed_at,
                        "adjustment": "qfq",
                        "data": data,
                    }

            target = output / f"{date}.jsonl.gz"
            if target.exists():
                temp_path = target.with_name(f".{date}.tdx-index-refresh.tmp.gz")
                write(temp_path, records())
                os.replace(temp_path, target)
                LOG.info("Refreshed %s", target)
            else:
                write(target, records())
                LOG.info("Published %s", target)
        LOG.info(
            "Backfill finished: dates=%s earliest=%s latest=%s incomplete index-days=%s",
            len(dates),
            earliest,
            latest,
            incomplete,
        )
        return bool(incomplete)
    finally:
        db.close()
        Path(db_path).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Strict TDX index minute collector")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--latest", action="store_true")
    group.add_argument("--date", action="append")
    group.add_argument("--start-date")
    group.add_argument("--backfill", action="store_true")
    parser.add_argument("--end-date")
    parser.add_argument("--root", type=Path, default=DATASET)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if bool(args.start_date) != bool(args.end_date):
        parser.error("--start-date and --end-date must be paired")
    log = args.root / "logs/tdx_import/index_minute.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    from logging.handlers import RotatingFileHandler

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(log, maxBytes=5_000_000, backupCount=4, encoding="utf-8"),
        ],
    )
    sys.path.insert(0, "D:/tool/easy_tdx/src")
    import easy_tdx as api
    from easy_tdx.config import get_mac_hosts

    now = datetime.now(CHINA)
    with api.MacClient.from_best_host(
        timeout=5, auto_reconnect=False, heartbeat_interval=0
    ) as client:
        daily = client.get_stock_kline(1, "000001", api.Period.DAILY, count=700)
    if daily.empty:
        raise RuntimeError("empty exchange calendar")
    calendar = sorted(set(daily.datetime.dt.strftime("%Y%m%d")))
    cutoff = (
        now.strftime("%Y%m%d") if now.hour >= 16 else (now - timedelta(days=1)).strftime("%Y%m%d")
    )
    if args.latest:
        dates = [max(d for d in calendar if d <= cutoff)]
    elif args.backfill:
        dates = []
    elif args.date:
        dates = sorted(set(args.date))
    else:
        start = datetime.strptime(args.start_date, "%Y%m%d")
        end = datetime.strptime(args.end_date, "%Y%m%d")
        if start > end:
            parser.error("start date exceeds end date")
        dates = [
            (start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end - start).days + 1)
        ]
    for date in dates:
        datetime.strptime(date, "%Y%m%d")
        if date < calendar[0] or date > cutoff:
            parser.error(f"date outside retained calendar or not yet closed: {date}")
    entries = json.loads((args.root / "index_pools.json").read_text(encoding="utf-8-sig"))
    pool = set()
    for key, value in entries.items():
        symbol = value.get("code", key) if isinstance(value, dict) else key
        match = re.fullmatch(r"(\d{6})\.(SH|SZ|BJ)", symbol)
        if not match:
            raise ValueError(f"invalid index identity: {symbol}")
        pool.add(({"SH": 1, "SZ": 0, "BJ": 2}[match[2]], match[1]))
    if not pool:
        raise ValueError("empty index pool")
    if args.backfill:
        return int(
            backfill(
                args,
                calendar[0],
                max(d for d in calendar if d <= cutoff),
                calendar,
                sorted(pool),
                api,
                get_mac_hosts(),
            )
        )
    failed = False
    for date in dates:
        if date not in calendar:
            LOG.info("%s: exchange closed; skipped", date)
            continue
        try:
            failed |= run_date(args, date, sorted(pool), api, get_mac_hosts())
        except Exception:
            LOG.exception("%s: collection failed", date)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
