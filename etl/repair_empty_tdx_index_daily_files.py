"""Repair legacy empty hs_index_base_YYYYMMDD.json files from TDX minute archives."""
from __future__ import annotations
import argparse, gzip, json, os, tempfile
from pathlib import Path

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(r'D:\tool\dataset'))
    args = parser.parse_args(); root = args.root.resolve()
    legacy = root / 'index_data'; minute = root / 'index_data' / 'tdx' / 'index_minute'
    repaired, skipped = [], []
    for target in sorted(legacy.glob('hs_index_base_*.json')):
        if target.stat().st_size != 0: continue
        day = target.stem[-8:]; source = minute / f'{day}.jsonl.gz'
        if not source.exists(): skipped.append((day, 'missing index_minute')); continue
        output = {}
        with gzip.open(source, 'rt', encoding='utf-8') as stream:
            for line in stream:
                item = json.loads(line); data = item.get('data', {}); rows = data.get('rows') or []
                if data.get('status') not in (None, 'complete') or not rows: continue
                code = str(data.get('code', ''))
                converted = []
                for row in rows:
                    stamp = str(row['datetime']).replace('T','').replace('-','').replace(':','').replace(' ','')[:14]
                    converted.append([stamp, float(row['open']), float(row['close']), float(row['high']), float(row['low']), float(row['vol']), float(row['amount']), float(row['high']-row['low']), 0.0, 0.0, 0])
                if code: output[code] = {'d': converted}
        if not output: skipped.append((day, 'no complete rows')); continue
        fd, name = tempfile.mkstemp(prefix=f'.{day}-', suffix='.tmp', dir=legacy); os.close(fd); temp = Path(name)
        try:
            temp.write_text(json.dumps(output, ensure_ascii=False, separators=(',', ':')), encoding='utf-8'); os.replace(temp, target)
        finally: temp.unlink(missing_ok=True)
        repaired.append((day, len(output)))
    report = legacy / 'empty_repair_report.json'
    report.write_text(json.dumps({'repaired': repaired, 'skipped': skipped}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'repaired': repaired, 'skipped': skipped}, ensure_ascii=False)); return 1 if skipped else 0

if __name__ == '__main__': raise SystemExit(main())
