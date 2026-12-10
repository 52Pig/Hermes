import importlib.util
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace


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


def daily_row(day, volume=0, amount=0):
    return SimpleNamespace(
        datetime=datetime.strptime(day, "%Y%m%d"),
        vol=volume,
        amount=amount,
    )


class DailyActivityTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
