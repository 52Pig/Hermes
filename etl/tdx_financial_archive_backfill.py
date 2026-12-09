"""Backfill verified TDX financial archives, newest first (2017 to current year).

Run: python tdx_financial_archive_backfill.py --from-year 2017 --log-file D:/tool/dataset/logs/tdx_financial_facts/archive_backfill.log
Output: D:/tool/dataset/source_data/tdx/financial_http/{report_date}/
Original ZIP and parsed JSONL retain the exact source field positions. No
unverified field names or publication dates are inferred. These are revised
report snapshots, not a point-in-time announcement history for training.
The atomic current_manifest.json pins the exact official versions downloaded
for the following materialization step. Existing archives are checksum-verified
before reuse. Any failure exits nonzero and does not publish a new manifest.
"""
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
import zipfile

MAX_ARCHIVES = 48
MAX_ARCHIVE_BYTES = 20_000_000
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_RUNTIME_SECONDS = 1800


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-year', type=int, default=2017)
    p.add_argument('--to-year', type=int, default=datetime.now().year)
    p.add_argument('--root', type=Path, default=Path('D:/tool/dataset'))
    p.add_argument('--log-file', type=Path)
    args = p.parse_args()
    if not 2000 <= args.from_year <= args.to_year <= datetime.now().year:
        p.error('invalid year range')
    handlers = [logging.StreamHandler()]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding='utf-8'))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format='%(asctime)s %(levelname)s %(message)s')
    started = time.monotonic()
    spec = importlib.util.spec_from_file_location('financial_codec', 'D:/tool/easy_tdx/src/easy_tdx/codec/financial.py')
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    base = 'http://down.tdx.com.cn:8001/tdxfin/'
    listing_request = Request(base + 'gpcw.txt', headers={'User-Agent': 'Hermes-TDX-financial-import/1.0'})
    with urlopen(listing_request, timeout=20) as response:
        listing_payload = response.read(2_000_001)
    if len(listing_payload) > 2_000_000:
        raise RuntimeError('TDX financial file list exceeded configured size limit')
    listing = codec.parse_financial_file_list(listing_payload)
    today = int(datetime.now().strftime('%Y%m%d'))
    selected = [(n, h, size) for n, h, size in listing
                if n.startswith('gpcw') and n.endswith('.zip') and n[4:12].isdigit()
                and args.from_year <= int(n[4:8]) <= args.to_year
                and int(n[4:12]) <= today]
    if not selected:
        raise RuntimeError('No matching financial archives')
    if len(selected) > MAX_ARCHIVES:
        raise RuntimeError('financial archive count exceeded the configured maximum')
    if len({name[4:12] for name, _, _ in selected}) != len(selected):
        raise RuntimeError('Duplicate report period in TDX financial archive list')
    retrieved_at = datetime.now(timezone.utc).isoformat()
    reports = {}
    for name, digest, size in sorted(selected, reverse=True):
        if time.monotonic() - started >= MAX_RUNTIME_SECONDS:
            raise RuntimeError('financial archive backfill exceeded the 30-minute runtime limit')
        period = name[4:12]
        folder = args.root / 'source_data' / 'tdx' / 'financial_http' / period / digest
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / name
        if size <= 0 or size > MAX_ARCHIVE_BYTES:
            raise RuntimeError('Financial archive size outside configured bounds: ' + name)
        if archive.exists():
            if archive.stat().st_size > MAX_ARCHIVE_BYTES:
                raise RuntimeError('Local archive size outside configured bounds: ' + name)
            payload = archive.read_bytes()
        else:
            logging.info('Downloading %s (%s bytes)', name, size)
            chunks = []
            received = 0
            file_request = Request(base + name, headers={'User-Agent': 'Hermes-TDX-financial-import/1.0'})
            with urlopen(file_request, timeout=120) as response:
                while True:
                    chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > size or received > MAX_ARCHIVE_BYTES:
                        raise RuntimeError('Financial archive response exceeded expected size: ' + name)
                    chunks.append(chunk)
            payload = b''.join(chunks)
        if len(payload) != size or hashlib.md5(payload).hexdigest() != digest.lower():
            raise RuntimeError('Archive checksum/size mismatch: ' + name)
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError('Corrupt ZIP member: ' + bad)
            members = [n for n in z.namelist() if n.lower().endswith('.dat')]
            if len(members) != 1:
                raise RuntimeError('Expected exactly one financial DAT: ' + name)
            records = codec.parse_financial_dat(z.read(members[0]))
        if not records or any(int(row[2]) != int(period) for row in records):
            raise RuntimeError('Empty or mismatched report date: ' + name)
        if not archive.exists():
            descriptor, temp_archive = tempfile.mkstemp(prefix='.tdx-financial-', suffix='.zip.tmp',
                                                        dir=str(folder))
            os.close(descriptor)
            try:
                with open(temp_archive, 'wb') as out:
                    out.write(payload)
                os.replace(temp_archive, str(archive))
            finally:
                try:
                    os.unlink(temp_archive)
                except FileNotFoundError:
                    pass
        target = folder / 'records.jsonl.gz'
        if not target.exists():
            descriptor, temp_records = tempfile.mkstemp(prefix='.tdx-financial-', suffix='.jsonl.gz.tmp',
                                                        dir=str(folder))
            os.close(descriptor)
            try:
                with gzip.open(temp_records, 'wt', encoding='utf-8') as out:
                    for code, market, date, fields in records:
                        row = dict(schema_version=1, source='tdx_financial_archive',
                                   report_date=date, code=code, source_market_byte=(market.hex() if isinstance(market, bytes) else market),
                                   observed_at=retrieved_at, archive_md5=digest,
                                   field_layout='tdx_gpcw_float32_zero_based',
                                   fields=[v if math.isfinite(v) else None for v in fields])
                        out.write(json.dumps(row, allow_nan=False) + '\n')
                os.replace(temp_records, str(target))
            finally:
                try:
                    os.unlink(temp_records)
                except FileNotFoundError:
                    pass
        reports[period] = {
            'archive_name': name,
            'archive_md5': digest.lower(),
            'archive_bytes': size,
            'record_count': len(records),
            'archive_path': str(archive.relative_to(args.root)).replace('\\', '/'),
            'records_path': str(target.relative_to(args.root)).replace('\\', '/'),
        }
        logging.info('Verified %s: %d securities, %d source fields', period, len(records), len(records[0][3]))
    if time.monotonic() - started >= MAX_RUNTIME_SECONDS:
        raise RuntimeError('financial archive backfill exceeded the 30-minute runtime limit')
    manifest = {
        'schema_version': 1,
        'source': 'tdx_financial_archive_list',
        'source_list_url': base + 'gpcw.txt',
        'retrieved_at': retrieved_at,
        'verified_upstream': True,
        'from_year': args.from_year,
        'to_year': args.to_year,
        'reports': dict(sorted(reports.items())),
    }
    manifest_path = args.root / 'source_data' / 'tdx' / 'financial_http' / 'current_manifest.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_manifest = tempfile.mkstemp(prefix='.current-manifest-', suffix='.tmp',
                                                 dir=str(manifest_path.parent))
    os.close(descriptor)
    try:
        with open(temp_manifest, 'w', encoding='utf-8', newline='\n') as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2)
            out.write('\n')
        os.replace(temp_manifest, str(manifest_path))
    finally:
        try:
            os.unlink(temp_manifest)
        except FileNotFoundError:
            pass
    logging.info('Published current archive manifest: %s', manifest_path)
    logging.info('Completed %d report archives', len(selected))


if __name__ == '__main__':
    main()
