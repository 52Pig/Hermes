"""Scheduled TDX archive. See docs/TDX_IMPORT.md for usage and data contracts."""

import argparse
import hashlib
import logging
import re
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

from tdx_import_storage import CHINA, DATASET, publish

LOG = logging.getLogger("tdx_import")
PROFILES = ("market", "intraday", "reference", "extended", "files")
HISTORICAL = {"transactions", "minute_trend", "index_bars", "securities", "corporate_actions", "boards", "board_members", "board_summary", "board_affiliation", "symbol_info"}


def retry(call, *args, **kwargs):
    for attempt in range(3):
        try:
            return call(*args, **kwargs)
        except (OSError, TDX_ERROR):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


TDX_ERROR = OSError


def rows(data):
    if hasattr(data, "to_json"):
        from tdx_import_storage import encode
        return encode(data)
    return data


class Importer:
    def __init__(self, args, date):
        self.args = args
        self.date = date
        self.failures = []

    def save(self, name, producer, adjustment="none", required=True, partition=None):
        if self.args.only and name not in self.args.only:
            return
        if self.args.historical and name not in HISTORICAL:
            return
        target = partition or self.date
        base = "index_data/tdx" if name == "index_bars" else "source_data/tdx"
        path = self.args.root / base / name / f"{target}.jsonl.gz"
        if path.exists():
            LOG.info("Already published %s", path)
            return

        def stream():
            for row in producer():
                yield {
                    "schema_version": 1, "source": "tdx", "dataset": name,
                    "partition": target, "observed_at": datetime.now(CHINA).isoformat(),
                    "adjustment": adjustment, "data": row,
                }

        try:
            publish(path, stream(), required=required)
            LOG.info("Published %s", path)
        except Exception as exc:
            self.failures.append(name)
            LOG.error("Import failed for %s: %s: %s", name, type(exc).__name__, exc)

    def per_symbol(self, universe, call, *args, retry_request=True, **kwargs):
        total = len(universe)
        request = retry if retry_request else lambda fn, *a, **kw: fn(*a, **kw)
        for index, (market, code) in enumerate(universe, 1):
            try:
                data = request(call, market, code, *args, **kwargs)
            except Exception as exc:
                LOG.error("Request failed for %s/%s (%s/%s): %s: %s",
                          market, code, index, total, type(exc).__name__, exc)
                raise
            if index == 1 or index % 250 == 0 or index == total:
                LOG.info("Downloaded %s/%s securities", index, total)
            yield {"market": market, "code": code, "rows": rows(data)}


def page_transactions(mac, market, code, date):
    offset = 0
    while True:
        batch = retry(mac.get_transactions, market, code, start=offset, count=2000, date=date)
        if batch.empty:
            return
        yield from rows(batch)
        if len(batch) < 2000:
            return
        offset += len(batch)
        if offset >= 200_000:
            raise RuntimeError(f"transaction limit reached for {market}/{code}")


def stock_universe(quotes, symbols):
    available = {(int(row.market), str(row.code)) for row in quotes.itertuples(index=False)}
    if not available:
        raise RuntimeError("empty TDX A-share universe")
    if symbols:
        missing = set(symbols) - available
        if missing:
            raise ValueError(f"symbols not in TDX A-share universe: {sorted(missing)}")
        available = set(symbols)
    return sorted(available)


def market_import(job, mac, standard, quotes, universe, api):
    selected = set(universe)
    job.save("quotes", lambda: rows(quotes), "source_native")
    job.save("price_limits", lambda: (
        {"market": int(q.market), "code": str(q.code), "rows": rows(retry(
            standard.get_price_limits, api.Market(q.market), str(q.code), q.name, q.pre_close
        ))}
        for q in quotes.itertuples(index=False) if (int(q.market), str(q.code)) in selected
    ), "source_native")
    job.save("market_statistics", lambda: rows(retry(standard.get_market_stat)))
    job.save("auction", lambda: job.per_symbol(universe, mac.get_auction), "source_native")
    job.save("unusual", lambda: (
        {"market": int(m), "rows": rows(retry(mac.get_unusual, m))}
        for m in (api.Market.SH, api.Market.SZ, api.Market.BJ)
    ), "source_native")
    job.save("fund_flow", lambda: job.per_symbol(universe, standard.get_fund_flow))
    job.save("history_fund_flow", lambda: job.per_symbol(
        universe, standard.get_history_fund_flow, 0, 20
    ))
    job.save("capital_flow", lambda: job.per_symbol(universe, mac.get_capital_flow))

    def index_bars():
        config = job.args.root / "index_pools.json"
        import json
        pool = json.loads(config.read_text(encoding="utf-8-sig"))
        markets = {"SH": api.Market.SH, "SZ": api.Market.SZ, "BJ": api.Market.BJ}
        pairs = set()
        for key, entry in pool.items():
            symbol = str(entry.get("code", key)) if isinstance(entry, dict) else str(key)
            match = re.fullmatch(r"(\d{6})\.(SH|SZ|BJ)", symbol)
            if match:
                pairs.add((int(markets[match[2]]), match[1]))
        for market, code in sorted(pairs):
            for period in (api.Period.MIN_1, api.Period.DAILY):
                offset = 0
                matched = []
                while True:
                    frame = retry(mac.get_stock_kline, market, code, period,
                                  start=offset, count=700, adjust=api.Adjust.QFQ)
                    if frame.empty:
                        break
                    dates = frame["datetime"].dt.strftime("%Y%m%d")
                    matched[:0] = rows(frame[dates == job.date])
                    if dates.min() < job.date or len(frame) < 700:
                        break
                    offset += len(frame)
                    if offset >= 100_000:
                        raise RuntimeError(f"index history search limit reached: {market}/{code}")
                if matched:
                    yield {"market": market, "code": code, "period": period.name, "rows": matched}

    job.save("index_bars", index_bars, "qfq")


def intraday_import(job, mac, standard, universe):
    date = int(job.date)
    job.save("minute_trend", lambda: job.per_symbol(
        universe, standard.get_history_minute_time_data, date
    ), "source_native")
    job.save("transactions", lambda: (
        {"market": market, "code": code, "rows": list(page_transactions(mac, market, code, date))}
        for market, code in universe
    ), "source_native")
    job.save("mac_tick_chart", lambda: job.per_symbol(
        universe, mac.get_tick_chart, date
    ), "source_native")
    # MacClient already retries transport failures and switches hosts.
    job.save("chart_sampling", lambda: job.per_symbol(
        universe, mac.get_chart_sampling, retry_request=False
    ), "source_native")


def reference_import(job, mac, standard, universe):
    job.save("securities", lambda: rows(retry(standard.get_security_list_all)))
    job.save("finance", lambda: job.per_symbol(universe, standard.get_finance_info))
    job.save("corporate_actions", lambda: job.per_symbol(universe, standard.get_xdxr_info))
    job.save("symbol_info", lambda: job.per_symbol(universe, mac.get_symbol_info))

    def boards():
        return rows(retry(mac.get_board_list))

    job.save("boards", boards)
    job.save("board_members", lambda: (
        {"board": code, "rows": rows(retry(mac.get_board_members, code))}
        for code in sorted({str(board["code"]) for board in boards()})
    ))
    job.save("board_summary", lambda: (
        retry(mac.get_board_summary, code)
        for code in sorted({str(board["code"]) for board in boards()})
    ), "source_native")
    job.save("board_affiliation", lambda: job.per_symbol(universe, mac.get_belong_board))

    def company():
        for market, code in universe:
            categories = retry(standard.get_company_info_category, market, code)
            for row in categories.itertuples(index=False):
                yield {"market": market, "code": code, "category": row._asdict(),
                       "content": retry(standard.get_company_info_content, market, code,
                                        row.filename, int(row.start), int(row.length))}

    job.save("company_documents", company)


def extended_import(job, client, mac_ex, api):
    def instruments():
        total = retry(client.get_instrument_count)
        for offset in range(0, total, 100):
            page = retry(client.get_instrument_info, offset, min(100, total - offset))
            if len(page) != min(100, total - offset):
                raise RuntimeError(f"incomplete extended instrument list at offset {offset}")
            yield from page

    catalog = None

    def universe():
        nonlocal catalog
        if catalog is None:
            catalog = list(instruments())
        return catalog

    job.save("extended_markets", lambda: retry(client.get_markets))
    job.save("extended_instruments", universe)
    job.save("extended_quotes", lambda: (
        {"market": symbol.market, "code": symbol.code, "quote": quote}
        for symbol in universe()
        if (quote := retry(client.get_instrument_quote, symbol.market, symbol.code)) is not None
    ), "source_native")
    job.save("extended_minute_trend", lambda: job.per_symbol(
        [(s.market, s.code) for s in universe()], client.get_history_minute_time_data, int(job.date)
    ), "source_native")

    def trades():
        for item in universe():
            offset = 0
            while offset < 200_000:
                batch = retry(client.get_history_transaction_data, item.market, item.code,
                              int(job.date), offset, 1800)
                if batch:
                    yield {"market": item.market, "code": item.code, "offset": offset, "rows": batch}
                if len(batch) < 1800:
                    break
                offset += len(batch)
            else:
                raise RuntimeError(f"extended transaction limit reached: {item.market}/{item.code}")

    job.save("extended_transactions", trades, "source_native")

    def extended_bars():
        # MAC extended market identifiers come from its own catalog.
        for market in api.ExMarket:
            if market in (api.ExMarket.TEMP_STOCK, api.ExMarket.HK_STOCK_GGT,
                          api.ExMarket.CODE_MIRROR):
                continue
            total = retry(mac_ex.goods_count, int(market))
            for offset in range(0, total, 100):
                page = retry(mac_ex.goods_list, int(market), start=offset, count=min(100, total-offset))
                if len(page) != min(100, total-offset):
                    raise RuntimeError(f"incomplete MAC extended roster: {market}/{offset}")
                for item in page.itertuples(index=False):
                    for period, count in ((api.Period.MIN_1, 700), (api.Period.DAILY, 10)):
                        frame = retry(mac_ex.goods_kline, int(market), str(item.code), period,
                                      count=count, adjust=api.Adjust.QFQ)
                        if not frame.empty:
                            yield {"market": int(market), "code": str(item.code),
                                   "period": period.name, "rows": rows(frame)}

    job.save("extended_bars", extended_bars, "qfq")


def file_import(job, standard):
    for filename in ("block_zs.dat", "block_gn.dat", "block_fg.dat"):
        job.save("block_files", lambda: rows(retry(standard.get_block_info, filename)),
                 partition=f"{job.date}/{filename}")
    job.save("report_files", lambda: [
        {"filename": "tdxhy.cfg", "payload_hex": retry(standard.get_report_file, "tdxhy.cfg").hex()}
    ])
    listing = retry(standard.get_financial_file_list)
    if listing.empty:
        raise RuntimeError("empty financial archive list")
    job.save("financial_catalog", lambda: rows(listing))
    for row in listing.itertuples(index=False):
        name = str(row.filename).replace("\\", "/").split("/")[-1]
        version = str(row.hash)
        if not re.fullmatch(r"gpcw\d{8}\.zip", name, flags=re.I) or not re.fullmatch(r"[a-fA-F0-9]{32}", version):
            raise ValueError(f"unexpected financial archive identity: {name}")

        def original():
            payload = retry(standard.get_financial_file, row.filename)
            if hashlib.md5(payload).hexdigest() != version.lower():
                raise ValueError(f"financial archive checksum mismatch: {name}")
            return [{"filename": name, "md5": version, "payload_hex": payload.hex()}]

        job.save("financial_archives", original, partition=f"{name}/{version}")

        def financial_records(row=row):
            frame = retry(standard.get_financial_records, row.filename)
            return rows(frame)
        job.save("financial_reports", financial_records, partition=f"{name}/{version}")


def symbol(value):
    market, sep, code = value.partition(":")
    if not sep or market not in {"0", "1", "2"} or not re.fullmatch(r"\d{6}", code):
        raise argparse.ArgumentTypeError("expected MARKET:CODE, e.g. 1:600000")
    return int(market), code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--root", type=Path, default=DATASET)
    parser.add_argument("--date", type=lambda s: datetime.strptime(s, "%Y%m%d").strftime("%Y%m%d"))
    parser.add_argument("--from-date", type=lambda s: datetime.strptime(s, "%Y%m%d").strftime("%Y%m%d"))
    parser.add_argument("--to-date", type=lambda s: datetime.strptime(s, "%Y%m%d").strftime("%Y%m%d"))
    parser.add_argument("--tdx-src", type=Path, default=Path("D:/tool/easy_tdx/src"))
    parser.add_argument("--only", action="append", help="select a dataset within the profile")
    parser.add_argument("--symbol", type=symbol, action="append", help="isolated sample universe")
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.symbol and args.root.resolve() == DATASET.resolve():
        parser.error("--symbol requires a separate output root")
    sys.path.insert(0, str(args.tdx_src))
    import easy_tdx as api
    global TDX_ERROR
    TDX_ERROR = api.TdxError
    handlers = [logging.StreamHandler()]
    if args.log_file:
        from logging.handlers import RotatingFileHandler
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=4, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(CHINA)
    today = now.strftime("%Y%m%d")
    if args.date and (args.from_date or args.to_date):
        parser.error("--date cannot be combined with --from-date/--to-date")
    if args.to_date and not args.from_date:
        parser.error("--to-date requires --from-date")
    start_target = args.from_date or args.date or today
    target = args.to_date or args.date or today
    if start_target > target:
        parser.error("--from-date must be on or before --to-date")
    if target > today:
        parser.error("date range cannot end in the future")
    if target > today or (target == today and now.hour < 16):
        parser.error("use a past date or run after 16:00 China time")
    args.historical = target != today or start_target != target
    if args.historical and args.profile not in {"market", "intraday", "reference"}:
        parser.error("historical mode requires market, intraday or reference profile")
    if args.historical and args.profile == "reference" and (not args.only or not set(args.only) <= HISTORICAL):
        parser.error("historical reference mode requires supported --only datasets")
    if args.historical and args.profile != "reference" and (
        not args.only or not set(args.only) <= {"transactions", "minute_trend", "index_bars"}
    ):
        parser.error("historical market/intraday mode requires supported --only datasets")
    if args.from_date and args.profile not in {"reference"}:
        parser.error("--from-date is supported for the reference profile only")
    with ExitStack() as stack:
        mac = stack.enter_context(api.MacClient.from_best_host(heartbeat_interval=0))
        daily = retry(mac.get_stock_kline, api.Market.SH, "000001", api.Period.DAILY, count=30)
        if args.from_date:
            cursor = datetime.strptime(args.from_date, "%Y%m%d").date()
            targets = []
            end = datetime.strptime(target, "%Y%m%d").date()
            while cursor <= end:
                targets.append(cursor.strftime("%Y%m%d"))
                cursor += timedelta(days=1)
        else:
            targets = [target]
        for target in targets:
            args.historical = target != today
            job = Importer(args, target)
            if args.profile in {"market", "intraday"} and (args.from_date or not args.historical):
                # Use exchange sessions for backfill; range mode skips weekends/holidays.
                if daily.empty:
                    raise RuntimeError("empty TDX exchange calendar")
                if target not in set(daily["datetime"].dt.strftime("%Y%m%d")):
                    if args.from_date:
                        continue
                    LOG.info("No A-share session on %s", target)
                    return 0
            if args.profile == "extended":
                extended_import(job, stack.enter_context(api.ExTdxClient.from_best_host()),
                                stack.enter_context(api.MacExClient.from_best_host()), api)
            else:
                standard = stack.enter_context(api.TdxClient.from_best_host(heartbeat_interval=0))
                if args.profile == "files":
                    file_import(job, standard)
                else:
                    quotes = retry(mac.get_stock_quotes_list, api.Category.A, count=10_000,
                                   sort_type=api.SortType.CODE, sort_order=api.SortOrder.ASC)
                    universe = stock_universe(quotes, args.symbol)
                    if args.profile == "market":
                        market_import(job, mac, standard, quotes, universe, api)
                    elif args.profile == "intraday":
                        intraday_import(job, mac, standard, universe)
                    else:
                        reference_import(job, mac, standard, universe)
            if job.failures:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
