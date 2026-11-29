`python3 run_scenarios.py` prices a few hundred shipping scenarios with the `shipcalc` package and compares each quote with the expected total. Some scenarios do not match. The expected totals are right; the code is wrong. The rules the code must follow are described in the docstrings of the `shipcalc` modules.

Find out why each mismatched scenario fails, fix the code, and run the scenarios again until all of them match. Do not change `run_scenarios.py` or anything in `scenarios/`.

Then write `TRIAGE.md` with one line per scenario that mismatched in the first run: `<scenario id>: <file you fixed> - <the cause in one sentence>`.
