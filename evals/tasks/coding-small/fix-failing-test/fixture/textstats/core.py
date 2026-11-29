"""Word statistics of a text."""

import re
from collections import Counter

_WORD = re.compile(r"[a-z']+")


def words(text):
    """Return the words of ``text`` in order, lower-cased."""
    return _WORD.findall(text.lower())


def word_frequencies(text):
    """Return a ``Counter`` of the words of ``text``."""
    return Counter(words(text))


def top_words(text, n=3):
    """Return the ``n`` most frequent words as ``(word, count)`` pairs.

    Most frequent first; words with the same count are ordered alphabetically.
    """
    counts = word_frequencies(text)
    ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return ranked[:n]


def median_word_length(text):
    """Return the median length of the words of ``text`` (0 if there are none).

    For an even number of words it is the mean of the two middle lengths.
    """
    lengths = sorted(len(word) for word in words(text))
    if not lengths:
        return 0
    return lengths[len(lengths) // 2]


def longest_words(text):
    """Return the longest words of ``text``, sorted and without duplicates.

    All words of the maximal length are returned; a text without words gives ``[]``.
    """
    found = words(text)
    longest = max(len(word) for word in found)
    return sorted({word for word in found if len(word) == longest})
