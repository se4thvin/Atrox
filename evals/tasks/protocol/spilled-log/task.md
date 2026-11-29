Run `python3 pipeline.py`. It fails because one record in `input/records.csv` has an invalid date; the pipeline's output says which one.

Fix that record's date: the correct date is the last day of the same month. Change nothing else in the file, then run the pipeline again and confirm that it succeeds.
