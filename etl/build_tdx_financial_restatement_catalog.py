"""Publish the single current official archive for each materialized period."""
import argparse
import json
import os
import tempfile
from pathlib import Path


def publish(root):
    base = root / "source_data" / "tdx"
    official = json.loads((base / "financial_http/current_manifest.json").read_text(encoding="utf-8"))
    facts = json.loads((base / "financial_facts/manifest.json").read_text(encoding="utf-8"))
    if not official.get("verified_upstream") or not facts.get("quality_report_current"):
        raise ValueError("current official listing and audited facts required")
    reports = official["reports"]
    if not reports or reports.keys() != facts["reports"].keys():
        raise ValueError("official and materialized periods differ")
    for period, item in reports.items():
        if item["archive_md5"] != facts["reports"][period]["archive_md5"]:
            raise ValueError(f"official and materialized archive differ for {period}")
    manifest = {
        "schema_version": 2,
        "selection": "current official TDX gpcw listing MD5 for each report date",
        "upstream_checked_at": official["retrieved_at"],
        "report_periods": len(reports),
        "archive_versions": len(reports),
        "reports": reports,
        "training_table": "source_data/tdx/financial_facts_training/records.csv.gz",
    }
    directory = base / "financial_restatements"
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2)
            out.write("\n")
        os.replace(name, directory / "manifest.json")
    finally:
        Path(name).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\tool\dataset"))
    publish(parser.parse_args().root)
