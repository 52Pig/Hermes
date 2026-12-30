import importlib.util
import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "etl"
    / "2_rt_download_hs_quant_base_from_tdx.py"
)
SPEC = importlib.util.spec_from_file_location("tdx_quant_minute", SCRIPT)
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


class DailyRows:
    def __init__(self, rows):
        self.rows = rows
        self.empty = not rows

    def itertuples(self, index=False):
        return iter(self.rows)

    def __getitem__(self, key):
        if key == "datetime":
            return [row.datetime for row in self.rows]
        raise KeyError(key)


def daily_row(day, volume=0, amount=0):
    return SimpleNamespace(
        datetime=datetime.strptime(day, "%Y%m%d"),
        vol=volume,
        amount=amount,
    )


class DailyActivityTests(unittest.TestCase):
    def test_last_factor_on_or_before_uses_latest_valid_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "000001.SZ.csv"
            path.write_text(
                "code,date,adj_factor\n"
                "000001.SZ,20261130,140.0\n"
                "000001.SZ,20261221,142.0\n",
                encoding="utf-8",
            )
            self.assertEqual(
                PIPELINE._last_factor_on_or_before(path, "000001.SZ", "20261222"),
                ("20261221", 142.0),
            )

    def test_write_factor_snapshot_is_atomic_and_schema_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "20261222.csv"
            PIPELINE._write_factor_snapshot(path, {"000001.SZ": 142.0699}, "20261222")
            with path.open(encoding="utf-8", newline="") as source:
                self.assertEqual(list(csv.DictReader(source)), [
                    {"code": "000001.SZ", "date": "20261222", "adj_factor": "142.0699"}
                ])

    def test_calendar_retries_a_transient_empty_response(self):
        client = Mock()
        client.get_stock_kline.side_effect = [
            DailyRows([]),
            DailyRows([daily_row("20261221")]),
        ]

        with patch.object(PIPELINE.time, "sleep") as sleep:
            dates = PIPELINE._calendar(
                client, SimpleNamespace(SH=1), SimpleNamespace(DAILY=1), False
            )

        self.assertEqual(dates, ["20261221"])
        self.assertEqual(client.get_stock_kline.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_calendar_stops_after_bounded_empty_responses(self):
        client = Mock()
        client.get_stock_kline.return_value = DailyRows([])

        with patch.object(PIPELINE.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
                PIPELINE._calendar(
                    client, SimpleNamespace(SH=1), SimpleNamespace(DAILY=1), False
                )

        self.assertEqual(client.get_stock_kline.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_notice_confirmation_is_bounded_and_uses_proxy_host(self):
        with patch.object(PIPELINE, "urlopen") as urlopen:
            class Response:
                def __init__(self, body):
                    self.body = body

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, _):
                    return self.body

            status = Response(b'{"required":true,"challenge":"c","version":"v"}')
            confirmed = Response(b'{"valid_until":"2026-12-23T00:00:00+08:00"}')
            urlopen.side_effect = [status, confirmed]
            with patch.object(PIPELINE, "Request") as request:
                self.assertTrue(PIPELINE._confirm_tushare_notice("http://tl.kaixin8.top/api", "secret"))
                self.assertEqual(request.call_args_list[0].args[0], "https://tl.kaixin8.top/account/notice/status")
                self.assertEqual(request.call_args_list[1].args[0], "https://tl.kaixin8.top/account/notice/confirm")

    def test_missing_or_empty_daily_response_is_inactive(self):
        self.assertFalse(PIPELINE._has_daily_activity(None, "20261210"))
        self.assertFalse(PIPELINE._has_daily_activity(DailyRows([]), "20261210"))

    def test_zero_activity_placeholder_is_inactive(self):
        daily = DailyRows([daily_row("20261210")])
        self.assertFalse(PIPELINE._has_daily_activity(daily, "20261210"))

    def test_activity_on_another_day_does_not_count(self):
        daily = DailyRows([daily_row("20261209", volume=100, amount=1000)])
        self.assertFalse(PIPELINE._has_daily_activity(daily, "20261210"))

    def test_nonzero_volume_or_amount_counts_as_activity(self):
        with_volume = DailyRows([daily_row("20261210", volume=100)])
        with_amount = DailyRows([daily_row("20261210", amount=1000)])
        self.assertTrue(PIPELINE._has_daily_activity(with_volume, "20261210"))
        self.assertTrue(PIPELINE._has_daily_activity(with_amount, "20261210"))

    def test_missing_factor_securities_are_removed_without_stopping_other_codes(self):
        roster = {
            "000001": {"name": "平安银行"},
            "301639": {"name": "未上市占位代码"},
            "600000": {"name": "浦发银行"},
        }

        active, inactive = PIPELINE._exclude_missing_factor_codes(
            roster,
            {"301639": False, "600000": True},
        )

        self.assertEqual(active, ["600000"])
        self.assertEqual(inactive, ["301639"])
        self.assertEqual(roster, {"000001": {"name": "平安银行"}})

    def test_first_active_date_uses_only_nonzero_daily_rows(self):
        daily = DailyRows([
            daily_row("20261210"),
            daily_row("20261211", volume=100),
            daily_row("20261212", amount=200),
        ])
        self.assertEqual(PIPELINE._first_active_date(daily), "20261211")

    def test_new_listing_bootstraps_only_on_its_first_active_day(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)
            anchor_dir = archive / "new_listing_anchors"
            path = anchor_dir / "920113.BJ.csv"
            daily = DailyRows([daily_row("20261211", volume=100, amount=1000)])
            resolution = PIPELINE._resolve_missing_factor(
                "920113.BJ", "20261211", path, 1.0, daily
            )
            self.assertEqual(resolution, "bootstrapped")
            with path.open(newline="", encoding="utf-8") as source:
                self.assertEqual(list(csv.DictReader(source)), [
                    {"code": "920113.BJ", "date": "20261211", "adj_factor": "1.0"}
                ])
            self.assertEqual(
                PIPELINE._adjustment_factors(
                    "20261211",
                    {"920113": {"code": "920113.BJ"}},
                    archive,
                    {"920113.BJ": 1.0},
                    anchor_dir,
                )["920113"],
                (1.0, 1.0, 1.0, "20261211"),
            )
            self.assertFalse((archive / "920113.BJ.csv").exists())

    def test_existing_full_history_factor_file_takes_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)
            anchor_dir = archive / "new_listing_anchors"
            anchor_dir.mkdir()
            archive_file = archive / "920113.BJ.csv"
            anchor_file = anchor_dir / "920113.BJ.csv"
            archive_file.touch()
            anchor_file.touch()
            self.assertEqual(
                PIPELINE._factor_file_path("920113.BJ", archive, anchor_dir),
                archive_file,
            )

    def test_previously_active_missing_factor_is_skipped_without_guessing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "920113.BJ.csv"
            daily = DailyRows([
                daily_row("20261210", volume=100, amount=1000),
                daily_row("20261211", volume=200, amount=2000),
            ])
            resolution = PIPELINE._resolve_missing_factor(
                "920113.BJ", "20261211", path, 1.0, daily
            )
            self.assertEqual(resolution, "active_gap")
            self.assertFalse(path.exists())

    def test_missing_snapshot_factor_does_not_create_a_guessed_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "920113.BJ.csv"
            daily = DailyRows([daily_row("20261211", volume=100, amount=1000)])
            resolution = PIPELINE._resolve_missing_factor(
                "920113.BJ", "20261211", path, None, daily
            )
            self.assertEqual(resolution, "active_gap")
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
