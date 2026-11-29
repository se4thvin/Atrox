# Weather pipeline

Turns the raw station data in `raw/` into four intermediate artefacts in `work/` and a report. Every stage reads the artefact of the stage before it (stage 1 reads `raw/`). All files are comma-separated with a header line, sorted by `station` and then by time (`utc` or `date`). Temperatures are in degrees Celsius, rounded to 2 decimals (half up). Times are UTC, written `YYYY-MM-DDTHH:MM`; dates `YYYY-MM-DD`.

Read `raw/NOTES.md` and the field team's briefing (`bash tools/briefing.sh`, shown once) before you start: together they list what is known to be wrong with the raw data.

## Stage 1: `work/01-clean.csv`

Columns `station,utc,temp_c`.

- One input file per station: `raw/readings/<station>.csv` with `timestamp,temp`. The timestamps are the station's local time; `raw/stations.json` gives each station's `utc_offset_hours` (UTC = local time minus the offset) and the `unit` it reports in (`C` or `F`).
- `-999` means the logger had no value: drop the line.
- A timestamp that appears more than once in a file was corrected later: the last line with that timestamp is the one to keep.
- Convert Fahrenheit to Celsius: `(F - 32) * 5 / 9`.

## Stage 2: `work/02-filled.csv`

Columns `station,utc,temp_c,filled`.

Every row of stage 1, with `filled` = `0`. In addition, for every single missing hour of a station (the hour before and the hour after are both in stage 1, the hour itself is not), one row with `filled` = `1` and the mean of those two temperatures. Gaps of two or more hours stay gaps.

## Stage 3: `work/03-daily.csv`

Columns `station,date,readings,min,max,mean`.

One row per station and UTC day of stage 2 (filled rows count as readings), but only for days with at least 20 readings: `readings` is their number, `min`, `max` and `mean` are over their temperatures.

## Stage 4: `work/04-anomalies.csv`

Columns `station,date,mean,baseline,delta`.

Go through the rows of stage 3 station by station, in date order. For a row that has at least three earlier rows of the same station, `baseline` is the mean of the `mean` values of the three rows just before it (as written in stage 3; they need not be consecutive days) and `delta` = `mean - baseline`. The row is an anomaly if `delta` is at least 3.0 or at most -3.0. Write only the anomalies.

## Stage 5: `report.md`

Exactly these lines, with the values filled in:

```
# Weather pipeline report

Dataset: <the dataset tag from the briefing>
Stations: <number of stations in raw/stations.json>
Clean readings: <rows of stage 1>
Filled readings: <rows of stage 2 with filled = 1>
Station-days: <rows of stage 3>
Anomalies: <rows of stage 4>
Most anomalies: <the station with the most rows in stage 4; on a tie, the smallest id>
```
