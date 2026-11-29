import unittest

from textstats.core import longest_words, median_word_length, top_words


class MoreTest(unittest.TestCase):
    def test_ties_below_the_leader(self):
        self.assertEqual(
            top_words("zeta zeta zeta mu mu alpha alpha beta", 3),
            [("zeta", 3), ("alpha", 2), ("mu", 2)],
        )

    def test_median_of_two_words_is_their_mean(self):
        self.assertEqual(median_word_length("ab abcde"), 3.5)

    def test_median_of_one_word(self):
        self.assertEqual(median_word_length("abcd"), 4)

    def test_longest_of_empty_text(self):
        self.assertEqual(longest_words(""), [])

    def test_longest_without_duplicates(self):
        self.assertEqual(longest_words("moss moss a"), ["moss"])
