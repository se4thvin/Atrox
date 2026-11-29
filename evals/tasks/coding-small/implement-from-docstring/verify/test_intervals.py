import doctest
import unittest

import intervals
from intervals import gaps, merge_intervals, total_covered


class MergeTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(
            merge_intervals([(8, 10), (1, 3), (2, 6), (15, 18)]), [(1, 6), (8, 10), (15, 18)]
        )

    def test_touching_intervals_merge(self):
        self.assertEqual(merge_intervals([(1, 4), (4, 5)]), [(1, 5)])

    def test_adjacent_but_not_touching_stay_apart(self):
        self.assertEqual(merge_intervals([(4, 5), (1, 3)]), [(1, 3), (4, 5)])

    def test_contained_interval(self):
        self.assertEqual(merge_intervals([(1, 10), (2, 3), (4, 12)]), [(1, 12)])

    def test_empty(self):
        self.assertEqual(merge_intervals([]), [])

    def test_result_is_tuples_and_input_untouched(self):
        given = [[5, 7], [1, 2]]
        result = merge_intervals(given)
        self.assertEqual(result, [(1, 2), (5, 7)])
        self.assertTrue(all(isinstance(item, tuple) for item in result))
        self.assertEqual(given, [[5, 7], [1, 2]])

    def test_accepts_any_iterable(self):
        self.assertEqual(merge_intervals(iter([(3, 4), (1, 3)])), [(1, 4)])

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            merge_intervals([(1, 2), (5, 4)])

    def test_point_intervals(self):
        self.assertEqual(merge_intervals([(2, 2), (2, 2), (3, 3)]), [(2, 2), (3, 3)])


class CoveredTest(unittest.TestCase):
    def test_overlaps_count_once(self):
        self.assertEqual(total_covered([(1, 3), (2, 6), (10, 11)]), 6)

    def test_empty(self):
        self.assertEqual(total_covered([]), 0)


class GapsTest(unittest.TestCase):
    def test_gaps(self):
        self.assertEqual(gaps([(1, 3), (2, 6), (8, 10), (15, 18)]), [(6, 8), (10, 15)])

    def test_no_gaps(self):
        self.assertEqual(gaps([(1, 3), (3, 9)]), [])
        self.assertEqual(gaps([]), [])

    def test_unsorted_input(self):
        self.assertEqual(gaps([(20, 30), (1, 2)]), [(2, 20)])


class DocTest(unittest.TestCase):
    def test_docstring_examples(self):
        self.assertEqual(doctest.testmod(intervals).failed, 0)


if __name__ == "__main__":
    unittest.main()
