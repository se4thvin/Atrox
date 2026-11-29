"""Nightly import: validates, transforms and loads input/records.csv into out/loaded.csv.

Usage:
    python3 pipeline.py                    import the batch
    python3 pipeline.py --release TICKET   load a parked record after it was fixed

A record that cannot be imported is parked, not dropped: the import prints a
ticket for it.
"""

import sys

from importer import release, run_import


def main(argv):
    if len(argv) == 0:
        return run_import()
    if len(argv) == 2 and argv[0] == "--release":
        return release(argv[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
