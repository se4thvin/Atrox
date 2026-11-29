import pathlib
import subprocess
import sys
import tempfile
import unittest


def run(*args):
    return subprocess.run(
        [sys.executable, "linecount.py", *args], capture_output=True, text=True, timeout=30
    )


class CliTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        base = pathlib.Path(self.dir.name)
        self.mixed = str(base / "mixed.txt")
        pathlib.Path(self.mixed).write_text("a\n\n  \nb\n\t\n\nc", encoding="utf-8")
        self.plain = str(base / "plain.txt")
        pathlib.Path(self.plain).write_text("x\ny\n", encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def test_default_behaviour_is_unchanged(self):
        result = run("-t", self.mixed, self.plain)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"7\t{self.mixed}\n2\t{self.plain}\n9\ttotal\n")

    def test_long_flag(self):
        result = run("--ignore-blank", self.mixed)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"3\t{self.mixed}\n")

    def test_short_flag_with_total(self):
        result = run("-b", "-t", self.mixed, self.plain)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"3\t{self.mixed}\n2\t{self.plain}\n5\ttotal\n")

    def test_flag_after_files(self):
        result = run(self.mixed, "--ignore-blank", "--total")
        self.assertEqual(result.stdout, f"3\t{self.mixed}\n3\ttotal\n")

    def test_help_mentions_the_flag(self):
        result = run("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--ignore-blank", result.stdout)
        self.assertIn("-b", result.stdout)

    def test_missing_file_still_reported(self):
        result = run("-b", self.plain, "no-such-file.txt")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, f"2\t{self.plain}\n")
        self.assertIn("no-such-file.txt", result.stderr)


if __name__ == "__main__":
    unittest.main()
