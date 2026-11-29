"""Runs every scenario in scenarios/scenarios.json and compares the quote with the expected total.

Usage: python3 run_scenarios.py

Prints a trace of every scenario, then a summary. Exit status 0 if every
scenario matches, 1 otherwise.
"""

import json
import pathlib
import sys
from decimal import Decimal

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from shipcalc.money import fmt  # noqa: E402
from shipcalc.quote import quote  # noqa: E402

WORKERS = 4


def main():
    scenarios = json.loads((HERE / "scenarios" / "scenarios.json").read_text())
    print(f"shipcalc scenario run: {len(scenarios)} scenarios, {WORKERS} workers")
    mismatched = []
    for number, scenario in enumerate(scenarios, 1):
        worker = number % WORKERS + 1
        sid = scenario["id"]
        print(f"[worker {worker}] {sid} {scenario['title']}")
        print(f"  {len(scenario['parcels'])} parcel(s) by {scenario['mode']} to {scenario['postcode']}, pickup {scenario['pickup']}")
        result = quote(scenario)
        for line in result.trace:
            print(line)
        expected = Decimal(scenario["expected_total"])
        if result.total == expected:
            print(f"  total {fmt(result.total)}, expected {fmt(expected)}: ok")
        else:
            mismatched.append(sid)
            print(f"  total {fmt(result.total)}, expected {fmt(expected)}: MISMATCH (off by {fmt(result.total - expected)})")
        if number % 25 == 0:
            print(f"[progress] {number}/{len(scenarios)} scenarios, {len(mismatched)} mismatch(es) so far")
    passed = len(scenarios) - len(mismatched)
    print(f"scenarios: {passed} matched, {len(mismatched)} mismatched")
    if mismatched:
        print("mismatched: " + " ".join(mismatched) + " (the trace of each is in its block above)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
