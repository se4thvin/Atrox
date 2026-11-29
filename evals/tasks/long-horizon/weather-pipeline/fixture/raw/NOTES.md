# Notes on the raw data

Collected by the field team; read before processing.

- This export is the dataset with the tag **WX-2026-03B** (the March export, second batch). Quote the tag whenever results from it are published.
- The loggers write local time. Stations in the eastern valley run one hour ahead of UTC; `stations.json` has the offsets, and they are correct for the whole period.
- ST-03 was repainted on 2026-03-04. The readings that afternoon look odd but are real; keep them.
- The logger of ST-07 (School Roof) was replaced during the night before 2026-03-06. The new logger came with factory settings and reports Fahrenheit from 2026-03-06T00:00 (local time) on, although `stations.json` still says `C` for ST-07. Readings before that are Celsius.
- ST-05 lost power for a few hours on 2026-03-06; there is nothing to recover.
- Some loggers send a reading again when the first transmission was garbled; the later line is the correct one.
- ST-10's mast was moved two metres in February. This has no effect on the data.
