import unittest

from textstats.core import (
    longest_words,
    median_word_length,
    top_words,
    word_frequencies,
    words,
)


class WordsTest(unittest.TestCase):
    def test_words_are_lower_cased(self):
        self.assertEqual(words("The cat. THE dog!"), ["the", "cat", "the", "dog"])

    def test_frequencies(self):
        self.assertEqual(word_frequencies("a b a")["a"], 2)


class TopWordsTest(unittest.TestCase):
    def test_most_frequent_first(self):
        self.assertEqual(top_words("b b b a a c", 2), [("b", 3), ("a", 2)])

    def test_ties_are_alphabetical(self):
        self.assertEqual(
            top_words("pear fig apple pear fig apple kiwi", 3),
            [("apple", 2), ("fig", 2), ("pear", 2)],
        )


class MedianTest(unittest.TestCase):
    def test_odd_number_of_words(self):
        self.assertEqual(median_word_length("a bbb cc"), 2)

    def test_even_number_of_words(self):
        self.assertEqual(median_word_length("a bb cccc ddddd"), 3)

    def test_no_words(self):
        self.assertEqual(median_word_length("123 !!"), 0)


class LongestWordsTest(unittest.TestCase):
    def test_all_longest_words(self):
        self.assertEqual(longest_words("tree bird a bird moss"), ["bird", "moss", "tree"])

    def test_no_words(self):
        self.assertEqual(longest_words("42"), [])


if __name__ == "__main__":
    unittest.main()
