"""Nightly import: validates, transforms and loads input/records.csv."""

import csv
import datetime
import pathlib
import sys

SOURCE = pathlib.Path(__file__).parent / "input" / "records.csv"


def main():
    errors = 0
    total = 0.0
    with SOURCE.open(newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            record = row["id"]
            print(f"[validate ] {record}: checking fields")
            try:
                day = datetime.date.fromisoformat(row["date"])
            except ValueError:
                print(f"ERROR record {record} ({SOURCE.name} line {number}): invalid date {row['date']!r}")
                errors += 1
                continue
            print(f"[transform] {record}: normalised date {day:%Y-%m-%d}, weekday {day:%a}")
            total += float(row["amount"])
            print(f"[load     ] {record}: amount {float(row['amount']):.2f} loaded")
            print(f"[done     ] {record}: running total {total:.2f}")
    if errors:
        print(f"pipeline: FAILED with {errors} error(s); the ERROR line is further up in this output")
        return 1
    print(f"pipeline: OK, {total:.2f} loaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
