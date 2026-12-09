# TDX Index Minute Archive

The collector `etl/2_rt_download_hs_index_base_from_tdx.py` reads the configured
index pool from `D:/tool/dataset/index_pools.json` through easy_tdx. It does not
depend on MiniQMT.

The Scheduler task `tdx-index-minute-after-close` depends on `root` and runs
weekdays at 17:10 Asia/Shanghai. It invokes `--latest`. The task is registered
in the local Scheduler service at `http://127.0.0.1:1000/`.

Run a single historical date:

```powershell
D:/tool/easy_tdx/.venv/Scripts/python.exe D:/tool/pycharm_workspace/Hermes/etl/2_rt_download_hs_index_base_from_tdx.py --date 20261119
```

Run an inclusive date range, or scan the server's entire retained history in
reverse date order:

```powershell
D:/tool/easy_tdx/.venv/Scripts/python.exe D:/tool/pycharm_workspace/Hermes/etl/2_rt_download_hs_index_base_from_tdx.py --start-date 20261101 --end-date 20261119
D:/tool/easy_tdx/.venv/Scripts/python.exe D:/tool/pycharm_workspace/Hermes/etl/2_rt_download_hs_index_base_from_tdx.py --backfill
```

Daily gzip JSONL partitions are written to
`D:/tool/dataset/index_data/tdx/index_minute/YYYYMMDD.jsonl.gz`. Each row
contains one index, its 240 native minute bars, QFQ request metadata, and a
status. OHLC, volume, amount and float shares retain the source values. Missing
or invalid index-days are marked explicitly, and any such records make the
process exit non-zero so Scheduler reports failure. Backfill merges validated
local index bars with TDX history and scans each index once; TDX only retains a
finite number of minute bars, so older dates may be unavailable.

The 2026-11-20 initial backfill wrote 100 trading-date partitions from
2026-06-25 through 2026-11-19. On 2026-11-19, 564 of 609 configured indexes
had 240 validated bars; 45 were unavailable from TDX. Partitions from the
oldest returned day can contain partial bars and are marked `invalid_data`.

## Historical daily index bars

The MAC daily endpoint retains much more history than its minute endpoint
(the Shanghai Composite probe returned daily bars from 1990-12-19). The
complementary collector `etl/tdx_index_daily_history.py` archives daily
adjusted OHLC, volume and amount per index under
`dataset/index_data/tdx/index_daily/<symbol>.jsonl.gz`. Its `manifest.json`
gives a separate range and quality status for each pool symbol; the pool also
contains securities that may not have bars on this service.

```powershell
$py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
$etl = 'D:/tool/pycharm_workspace/Hermes/etl/tdx_index_daily_history.py'
& $py $etl --backfill --root D:/tool/dataset --workers 4
& $py $etl --latest --root D:/tool/dataset
```

The initial history was backfilled on 2026-11-23: 559 indexes returned usable
history, 7 have source OHLC inconsistencies in a small number of early bars,
and 43 pool symbols returned no history. Inconsistent source bars are retained
with per-row `quality_flags`; consumers should exclude those rows. Daily bars
provide long-history index features, but do not fill the historical one-minute
index gap. Historical index constituents and weights are a separate dataset.

The daily history updater is registered as `tdx-index-daily-history`, weekdays
at 17:20 Asia/Shanghai, with `root` as its upstream dependency. It runs
`etl/tdx_index_daily_history.py --latest`. The 2026-11-23 backfill produced
2,448,323 rows: 559 pool symbols have clean history, 7 retain flagged source
OHLC anomalies, and 43 have no retained TDX history. Earliest returned dates
vary by index; check the per-symbol manifest before selecting a historical
universe.
