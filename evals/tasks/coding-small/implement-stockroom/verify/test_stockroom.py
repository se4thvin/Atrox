import doctest
import unittest

import stockroom
from stockroom import parse_bin, pick_order, walk_cost


class ParseTest(unittest.TestCase):
    def test_valid_codes(self):
        self.assertEqual(parse_bin("C-07-2"), ("C", 7, 2))
        self.assertEqual(parse_bin("A-01-1"), ("A", 1, 1))
        self.assertEqual(parse_bin("H-40-5"), ("H", 40, 5))
        self.assertEqual(parse_bin("\tg-10-3\n"), ("G", 10, 3))

    def test_result_types(self):
        aisle, bay, level = parse_bin("b-09-4")
        self.assertIsInstance(aisle, str)
        self.assertIs(type(bay), int)
        self.assertIs(type(level), int)

    def test_invalid_codes(self):
        bad = [
            "",
            "C",
            "C-07",
            "C-7-2",
            "C-007-2",
            "C-07-02",
            "C-07-2-1",
            "CC-07-2",
            "I-07-2",
            "1-07-2",
            "C-00-2",
            "C-41-2",
            "C-07-0",
            "C-07-6",
            "C_07_2",
            "C-+7-2",
            "C- 7-2",
            "C-07-+2",
            "C -07-2",
            "C-07-x",
            "-07-2",
        ]
        for code in bad:
            with self.subTest(code=code), self.assertRaises(ValueError):
                parse_bin(code)


class WalkCostTest(unittest.TestCase):
    def test_same_bin(self):
        self.assertEqual(walk_cost("D-20-5", "d-20-5"), 0)
        self.assertEqual(walk_cost("A-01-1", "A-01-1"), 0)

    def test_same_aisle(self):
        self.assertEqual(walk_cost("A-05-1", "A-12-1"), 7)
        self.assertEqual(walk_cost("A-12-1", "A-05-1"), 7)

    def test_same_bay_other_level(self):
        self.assertEqual(walk_cost("A-05-1", "A-05-2"), 0)
        self.assertEqual(walk_cost("A-05-1", "A-05-4"), 3)
        self.assertEqual(walk_cost("A-05-5", "A-05-1"), 0)

    def test_ladder_only_for_the_destination(self):
        self.assertEqual(walk_cost("A-05-5", "A-12-3"), 7)
        self.assertEqual(walk_cost("A-05-1", "A-12-5"), 10)

    def test_other_aisle_through_the_front(self):
        self.assertEqual(walk_cost("A-05-1", "C-03-4"), 5 + 3 + 12 + 3)
        self.assertEqual(walk_cost("C-03-1", "A-05-1"), 5 + 3 + 12)

    def test_other_aisle_through_the_back(self):
        self.assertEqual(walk_cost("B-38-2", "C-35-1"), 3 + 6 + 6)
        self.assertEqual(walk_cost("H-40-1", "A-40-5"), 1 + 1 + 42 + 3)

    def test_same_end_for_both_aisles(self):
        # Bay 02 is near the front, bay 39 near the back: one end serves both.
        self.assertEqual(walk_cost("A-02-1", "B-39-1"), 41 + 6)
        self.assertEqual(walk_cost("E-20-1", "F-21-1"), 41 + 6)
        self.assertEqual(walk_cost("E-20-1", "F-20-1"), 40 + 6)

    def test_invalid_code(self):
        with self.assertRaises(ValueError):
            walk_cost("A-05-1", "A-5-1")
        with self.assertRaises(ValueError):
            walk_cost("Z-05-1", "A-05-1")


class PickOrderTest(unittest.TestCase):
    def test_example(self):
        self.assertEqual(
            pick_order(["B-02-1", "a-10-3", "B-30-1", "A-10-1", "A-02-5", "A-10-1"]),
            ["A-02-5", "A-10-1", "A-10-3", "B-30-1", "B-02-1"],
        )

    def test_every_other_aisle_runs_backwards(self):
        codes = [f"{aisle}-{bay:02d}-1" for aisle in "HGFEDCBA" for bay in (9, 31)]
        self.assertEqual(
            pick_order(codes),
            [
                "A-09-1", "A-31-1", "B-31-1", "B-09-1", "C-09-1", "C-31-1", "D-31-1", "D-09-1",
                "E-09-1", "E-31-1", "F-31-1", "F-09-1", "G-09-1", "G-31-1", "H-31-1", "H-09-1",
            ],
        )  # fmt: skip

    def test_levels_go_up_also_in_backward_aisles(self):
        self.assertEqual(
            pick_order(["D-12-5", "D-12-1", "D-13-2", "D-12-3"]),
            ["D-13-2", "D-12-1", "D-12-3", "D-12-5"],
        )

    def test_duplicates_in_any_spelling(self):
        self.assertEqual(pick_order(["c-07-2", " C-07-2", "C-07-2 "]), ["C-07-2"])

    def test_empty_and_iterables(self):
        self.assertEqual(pick_order([]), [])
        self.assertEqual(pick_order(iter(["B-01-1", "B-02-1"])), ["B-02-1", "B-01-1"])
        given = ("B-01-1", "A-01-1")
        self.assertEqual(pick_order(given), ["A-01-1", "B-01-1"])
        self.assertEqual(given, ("B-01-1", "A-01-1"))

    def test_invalid_code(self):
        with self.assertRaises(ValueError):
            pick_order(["A-01-1", "A-1-1"])


class DocTest(unittest.TestCase):
    def test_docstring_examples(self):
        result = doctest.testmod(stockroom)
        self.assertEqual(result.failed, 0)
        self.assertGreaterEqual(result.attempted, 7)


if __name__ == "__main__":
    unittest.main()
