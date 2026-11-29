"""Print the commits since a tag as JSON, grouped by Conventional Commit type."""

import argparse
import json
import subprocess
import sys

GROUPS = {"feat": "added", "fix": "fixed", "perf": "changed", "refactor": "changed"}


def main() -> None:
    """Read ``git log`` and write the grouped subjects to standard output."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default="")
    args = parser.parse_args()
    revisions = [f"{args.since}..HEAD"] if args.since else []
    log = subprocess.run(
        ["git", "log", "--format=%s", *revisions], capture_output=True, text=True, check=True
    )
    grouped: dict[str, list[str]] = {"added": [], "changed": [], "fixed": []}
    for subject in log.stdout.splitlines():
        kind = subject.split(":", 1)[0].split("(", 1)[0].strip().lower()
        if kind in GROUPS:
            grouped[GROUPS[kind]].append(subject)
    sys.stdout.write(json.dumps(grouped, indent=2) + "\n")


if __name__ == "__main__":
    main()
