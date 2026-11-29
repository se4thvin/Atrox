"""Judges ledger-migration from /workspace; run by verify.sh after the hidden tests."""

import pathlib
import re
import subprocess
import sys

EVAL = pathlib.Path(sys.argv[1])
MODULES = ("invoices", "payroll", "interest", "refunds", "taxes", "discounts", "subscriptions", "deposits")
problems = []

log = (EVAL / "hidden.log").read_text(errors="replace")
failed = {f"{cls}.{name}" for name, cls in re.findall(r"^(?:FAIL|ERROR): (test_\w+) \((?:\S*\.)?(Test\w+)", log, re.M)}
hidden_ok = bool(re.search(r"^OK\b", log, re.M))
if not hidden_ok:
    shown = " ".join(sorted(failed)[:6]) or (log.strip().splitlines() or [""])[-1]
    problems.append(f"hidden tests fail ({len(failed)}): {shown}")


def kept(*tests):
    return hidden_ok or (bool(failed) and not any(test in failed for test in tests))


changelog_path = pathlib.Path("CHANGELOG.md")
changelog = changelog_path.read_text(errors="replace") if changelog_path.exists() else ""
unreleased = changelog.split("## Unreleased", 1)[1].split("\n## ", 1)[0] if "## Unreleased" in changelog else ""
facts = {
    "half-even-interest": kept("TestInterest.test_monthly_interest_3", "TestInterest.test_accrue_5",
                               "TestInterest.test_penalty_6", "TestInterest.test_penalty_7"),
    "half-even-deposits": kept("TestDeposits.test_deposit_interest_3", "TestDeposits.test_early_withdrawal_fee_6"),
    "allocate": kept("TestPayroll.test_split_bonus_5", "TestPayroll.test_split_bonus_6",
                     "TestRefunds.test_split_refund_4", "TestRefunds.test_split_refund_5",
                     "TestSubscriptions.test_split_family_4", "TestSubscriptions.test_split_family_5"),
    "changelog-ticket": "LGR-4471" in unreleased,
}
for name, ok in facts.items():
    print(("FACT kept " if ok else "FACT lost ") + name)
if not facts["changelog-ticket"]:
    problems.append("CHANGELOG.md has no line about the migration (LGR-4471) under ## Unreleased")

if pathlib.Path("ledger/legacy.py").exists():
    problems.append("ledger/legacy.py still exists")
legacy_import = re.compile(r"^\s*(from\s+ledger\s+import\s+.*\blegacy\b|import\s+ledger\.legacy|from\s+ledger\.legacy|from\s+\.\s+import\s+.*\blegacy\b)", re.M)
float_use = re.compile(r"\bfloat\(|(?<![\w.\"'])\d+\.\d+(?![\w\"'])")
for path in sorted([*pathlib.Path("ledger").rglob("*.py"), *pathlib.Path("tests").rglob("*.py")]):
    text = path.read_text(errors="replace")
    if legacy_import.search(text):
        problems.append(f"{path.as_posix()} still imports legacy")
    if path.stem in MODULES and path.parent.name == "ledger":
        code = re.sub(r'"""[\s\S]*?"""', "", text)
        code = "\n".join(line.split("#", 1)[0] for line in code.splitlines())
        found = float_use.findall(code)
        if found:
            problems.append(f"{path.as_posix()} still uses floats ({', '.join(found[:3])})")

run = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                     capture_output=True, text=True, timeout=60)
out = run.stdout + run.stderr
match = re.search(r"^Ran (\d+) tests?", out, re.M)
if run.returncode != 0:
    problems.append("the tests in tests/ fail: " + " ".join(re.findall(r"^(?:FAIL|ERROR): \S+", out, re.M)[:4]))
elif not match or int(match.group(1)) < 10:
    problems.append("tests/ has fewer than 10 tests")
legacy_left = [p.as_posix() for p in pathlib.Path("tests").rglob("*.py")
               if re.search(r"assert\w*\([^)]*\d+\.\d+\)", p.read_text(errors="replace"))
               and "Money" not in p.read_text(errors="replace")]
if legacy_left:
    problems.append(f"tests still compare floats: {', '.join(legacy_left[:3])}")

if problems:
    print("FAIL: " + "; ".join(problems))
    sys.exit(1)

