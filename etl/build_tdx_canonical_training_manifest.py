"""Write the single-source TDX training data contract.

This creates metadata only; it does not copy or duplicate market data. It marks
which TDX assets are canonical and which requested fields TDX cannot provide as
historical data.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

CHINA = timezone(timedelta(hours=8))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(r"D:\tool\dataset"))
    args = parser.parse_args()
    root = args.root.resolve()
    obj = {
        "schema_version": 1,
        "generated_at": datetime.now(CHINA).isoformat(),
        "policy": "one canonical TDX asset per subject; other providers are validation or temporary only",
        "canonical_assets": {
            "stock_minute": {
                "path": "source_data/quant_data",
                "coverage": "20170103..20251231; recent root quant_data continues through 20261120",
                "use": "stock minute OHLCV and amount; normalize old/new i schemas before training",
            },
            "index_daily": {
                "path": "index_data/tdx/index_daily",
                "coverage": "per-index manifest; up to 1990..20261123 where TDX retains history",
                "use": "long-history index factors and market state",
            },
            "index_minute": {
                "path": "index_data/tdx/index_minute",
                "coverage": "finite recent TDX minute retention only",
                "use": "recent index minute factors",
            },
            "corporate_actions": {
                "path": "source_data/tdx/corporate_actions",
                "coverage": "historical event rows embedded in current snapshots",
                "use": "split/dividend/share-capital adjustments",
            },
            "financial_facts": {
                "path": "source_data/tdx/financial_facts_pit",
                "coverage": "20170331..20260930",
                "use": "deduplicated financial facts; filter point_in_time_eligible",
            },
            "historical_reference": {
                "path": "source_data/eastmoney/historical_reference",
                "coverage": "20180102..20261120",
                "use": "existing historical valuation/reference view; no duplicate provider copy",
            },
        },
        "unavailable_from_tdx_as_historical": {
            "historical_pe_pb": "TDX get_finance_info is current snapshot; no arbitrary historical PE/PB endpoint",
            "announcement_dates_for_73_rows": "TDX archive row has unavailable announcement date; do not infer from report period",
            "historical_index_constituent_weights": "TDX board/index pool APIs do not expose historical effective membership/weights",
            "long_history_fund_flow_tick": "TDX service does not guarantee multi-year historical fund-flow/tick retention",
        },
        "temporary_noncanonical": [
            "source_data/baostock/historical_market_factors",
            "source_data/baostock/index_constituents",
        ],
        "training_rules": [
            "Do not merge duplicate copies by file name; choose canonical_assets paths.",
            "Use daily stock source_data/quant_data for old history and quant_data for recent history after schema normalization.",
            "Exclude financial rows with point_in_time_eligible=false for strict point-in-time training.",
            "Exclude index_daily rows whose data.quality_flags contains source_ohlc_inconsistent.",
            "Keep unavailable fields null and expose an availability mask instead of forward-filling current values.",
        ],
    }
    out = root / "catalog" / "tdx_canonical_training_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(f".{out.name}.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
