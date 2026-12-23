# Sparkify | A local PySpark data lake

A listening event is evidence that a song played, even when the catalog cannot identify the recording. This batch job preserves those plays, converts epoch milliseconds to UTC and writes five Parquet datasets for analysis.

**PySpark 3.5.5 · Spark SQL · Parquet · optional S3A storage**

## Run the local integration test

Use Python 3.11 or 3.12 and a Spark-compatible JDK, such as Java 17. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [fixture](tests/test_lake.py) creates JSON files in a temporary directory, runs real Spark on two local threads and reads back all five tables. No AWS account or external dataset is needed.

| Synthetic event | Expected outcome |
| --- | --- |
| One catalog match at 23:59:59.999 UTC | One identified play in December 2019 |
| Two recordings with the same title and artist | One play with null song and artist IDs in January 2020 |
| Unknown song after a plan upgrade | One unmatched play and a paid user record |
| Home page visit | No play |

## Build a snapshot from your own data

```bash
spark-submit --master 'local[2]' etl.py --input ./raw --output ./lake
```

Use separate input and output directories. **Each run overwrites the five output tables.** Supply the full input history for a complete rebuild. A failed run can leave tables from different snapshots.

[etl.py](etl.py) expects newline-delimited JSON under these paths.

- `raw/song_data/*/*/*/*.json` contains song ID, title, year, duration and artist metadata.
- `raw/log_data/*/*/*.json` contains session events, user attributes, song, artist and a numeric `ts` in epoch milliseconds. See the fixture for the exact fields.

| Output | Grain | Partition columns |
| --- | --- | --- |
| songs_table | Distinct song metadata record | year, artist_id |
| artists_table | Distinct artist metadata record | None |
| users_table | Latest listening record per nonblank user ID | None |
| time_table | Distinct UTC play timestamp | year, month |
| songplays_table | One NextSong event with a timestamp | year, month |

The join accepts a title and artist only when they identify exactly one distinct pair of song and artist IDs. This avoids fan-out at the cost of leaving ambiguous records unresolved. Generated play IDs are local to a snapshot and can change on rerun.

## Inspect match coverage

Run this in Spark SQL from the same working directory. Filtering the partition columns limits the scan.

```sql
SELECT year, month, COUNT(*) AS plays,
       SUM(CASE WHEN song_id IS NULL THEN 1 ELSE 0 END) AS unresolved
FROM parquet.`./lake/songplays_table`
WHERE year = 2020 AND month = 1
GROUP BY year, month;
```

For the synthetic January data the result is two plays, both unresolved. The test removes its temporary files after execution.

## Optional cloud storage

For `s3a://` paths, supply a Hadoop AWS connector compatible with your Spark distribution and configure its credential provider outside the repository. The job no longer reads `dl.cfg` or sets credentials at import time. Use a dedicated writable output prefix. The local test covers filesystem I/O only.
