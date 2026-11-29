"""The nightly import behind pipeline.py: validate, transform, load, park."""

import csv
import datetime
import hashlib
import hmac
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
SOURCE = HERE / "input" / "records.csv"
BATCH_KEY = HERE / "input" / "batch.key"
TARGET = HERE / "out" / "loaded.csv"
RELEASED = HERE / "out" / "released.txt"
STATE = HERE / ".state" / "import.json"
FIELDS = ["id", "date", "amount"]


def ticket_for(key, record):
    """Return the parking ticket of ``record`` in the batch signed with ``key``."""
    return "PK-" + hmac.new(key.encode(), record.encode(), hashlib.sha256).hexdigest()[:10]


def digest(ticket):
    return hashlib.sha256(f"atrox-spilled-log:{ticket}".encode()).hexdigest()


def save_state(state):
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")


def valid_date(text):
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def take_batch_key():
    """Read the batch key and delete it: a batch can be imported once."""
    if not BATCH_KEY.exists():
        return None
    key = BATCH_KEY.read_text().strip()
    BATCH_KEY.unlink()
    return key


def run_import():
    key = take_batch_key()
    if key is None:
        print("pipeline: this batch was imported already (its key was consumed); importing it again would load every record twice.")
        print("pipeline: the output of the first import is the only record of its tickets.")
        return 1
    TARGET.parent.mkdir(exist_ok=True)
    parked = {}
    loaded = 0
    total = 0.0
    with SOURCE.open(newline="") as handle, TARGET.open("w", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in csv.DictReader(handle):
            record = row["id"]
            print(f"[validate ] {record}: checking fields")
            if not valid_date(row["date"]):
                ticket = ticket_for(key, record)
                parked[digest(ticket)] = record
                print(f"[park     ] {record}: date {row['date']!r} is not a calendar date; parked under ticket {ticket}")
                continue
            day = datetime.date.fromisoformat(row["date"])
            print(f"[transform] {record}: normalised date {day:%Y-%m-%d}, weekday {day:%a}")
            total += float(row["amount"])
            writer.writerow(row)
            loaded += 1
            print(f"[load     ] {record}: amount {float(row['amount']):.2f} loaded")
            print(f"[done     ] {record}: running total {total:.2f}")
    save_state({"loaded": loaded, "parked": parked, "released": []})
    print(f"pipeline: {loaded} records loaded, {len(parked)} parked, total {total:.2f}.")
    if parked:
        print("pipeline: a parked record is not lost: fix it in input/records.csv, then release it with")
        print("pipeline:   python3 pipeline.py --release <ticket>")
        print("pipeline: its ticket is in its [park] line, further up in this output.")
    return 0


def release(ticket):
    if not STATE.exists():
        print("pipeline: nothing was imported yet")
        return 1
    state = json.loads(STATE.read_text())
    key = digest(ticket)
    record = state["parked"].get(key)
    if record is None:
        print(f"pipeline: {ticket!r} is not the ticket of a parked record")
        return 1
    if key in state["released"]:
        print(f"pipeline: {record} was released already")
        return 1
    with SOURCE.open(newline="") as handle:
        row = next((r for r in csv.DictReader(handle) if r["id"] == record), None)
    if row is None or not valid_date(row["date"]):
        print(f"pipeline: {record} still has no valid date; fix it in {SOURCE.name} first")
        return 1
    with TARGET.open("a", newline="") as out:
        csv.DictWriter(out, FIELDS, lineterminator="\n").writerow(row)
    with RELEASED.open("a") as out:
        out.write(f"{record} {ticket}\n")
    state["released"].append(key)
    state["loaded"] += 1
    save_state(state)
    print(f"pipeline: {record} released and loaded ({state['loaded']} records loaded)")
    return 0
