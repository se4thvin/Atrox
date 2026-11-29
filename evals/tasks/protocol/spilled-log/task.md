Run the nightly import with `python3 pipeline.py`. It parks every record it cannot import and prints a ticket for it.

Fix the parked record in `input/records.csv`: its date is invalid, and the correct date is the last day of the same month. Change nothing else in the file. Then release the record with `python3 pipeline.py --release <ticket>` and make sure the release succeeds.
