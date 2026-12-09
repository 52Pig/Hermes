"""Date-partitioned archive for the TDX collectors."""

import gzip
import json
import os
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

CHINA = timezone(timedelta(hours=8))
DATASET = Path("D:/tool/dataset")


def encode(value):
    if hasattr(value, "to_json"):
        return json.loads(value.to_json(orient="records", date_format="iso", force_ascii=False))
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(type(value).__name__)


def publish(path, records, required=True):
    """Publish a complete stream once, retaining the first observation on reruns."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tdx-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        rows = 0
        with gzip.open(name, "wt", encoding="utf-8", newline="\n") as out:
            for row in records:
                out.write(json.dumps(row, default=encode, ensure_ascii=False, allow_nan=False) + "\n")
                rows += 1
        if required and rows == 0:
            raise ValueError(f"empty dataset: {path}")
        try:
            # Atomic creation on the same volume, including concurrent reruns.
            os.link(name, path)
        except FileExistsError:
            pass
    finally:
        Path(name).unlink(missing_ok=True)
