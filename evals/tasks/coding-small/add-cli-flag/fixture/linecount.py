"""Count the lines of text files.

    python3 linecount.py [-t] FILE [FILE ...]
"""

import argparse
import sys


def count_lines(path):
    """Return the number of lines in the file at ``path``."""
    with open(path, encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def build_parser():
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="linecount", description="Count the lines of text files.")
    parser.add_argument("files", nargs="+", metavar="FILE", help="a file to count")
    parser.add_argument(
        "-t", "--total", action="store_true", help="also print the total over all files"
    )
    return parser


def main(argv=None):
    """Run the command; return the process exit status."""
    args = build_parser().parse_args(argv)
    total = 0
    status = 0
    for path in args.files:
        try:
            count = count_lines(path)
        except OSError as exc:
            print(f"linecount: {path}: {exc.strerror}", file=sys.stderr)
            status = 1
            continue
        total += count
        print(f"{count}\t{path}")
    if args.total:
        print(f"{total}\ttotal")
    return status


if __name__ == "__main__":
    sys.exit(main())
