"""Sprint 2: the correction step.

A Turkish word analyzer (Zeyrek) tells us if a word is a real Turkish word.
If it is not, we try small changes that readers often get wrong in Turkish:
i <-> ı, u <-> ü, o <-> ö, s <-> ş, c <-> ç, g <-> ğ (at most two changes per word).
If one of these gives a real word, we use it. Otherwise the word stays as it is.
Example: "lutfen" is not a word, "lütfen" is, so "lutfen" becomes "lütfen".

We do not touch names (capital first letter), words with an apostrophe, numbers
and very short words.
"""

import logging
import re
from functools import lru_cache

# letters that are easy to mix up in Turkish
MIX_UPS = {
    "i": "ıî", "ı": "i", "o": "ö", "ö": "o", "u": "üû", "ü": "u", "s": "ş", "ş": "s",
    "c": "ç", "ç": "c", "g": "ğ", "ğ": "g", "a": "â", "â": "a", "î": "i", "û": "u",
}
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


@lru_cache(maxsize=1)
def _analyzer():
    import zeyrek

    logging.getLogger("zeyrek").setLevel(logging.ERROR)  # Zeyrek prints a lot of warnings
    logging.getLogger("zeyrek.rulebasedanalyzer").setLevel(logging.ERROR)
    return zeyrek.MorphAnalyzer()


@lru_cache(maxsize=200_000)
def is_turkish_word(word):
    return len(_analyzer()._parse(word)) > 0


def _variants(word, max_changes=2):
    """All spellings with up to two mixed-up letters changed, fewest changes first."""
    found = {}
    frontier = {word}
    for n in range(1, max_changes + 1):
        nxt = set()
        for current in frontier:
            for i, ch in enumerate(current):
                for alt in MIX_UPS.get(ch, ""):
                    variant = current[:i] + alt + current[i + 1 :]
                    if variant != word and variant not in found:
                        found[variant] = n
                        nxt.add(variant)
        frontier = nxt
    return sorted(found, key=found.get)


@lru_cache(maxsize=50_000)
def correct_word(word):
    if len(word) < 3 or word[0].isupper() or "'" in word or "’" in word:
        return word
    lowered = word.lower()
    if is_turkish_word(lowered):
        return word
    for variant in _variants(lowered):
        if is_turkish_word(variant):
            return variant
    return word


def correct(text):
    """Correct every word, keep spaces, punctuation and line breaks."""
    return WORD.sub(lambda m: correct_word(m.group(0)), text)


def changed_words(text):
    """The (old, new) word pairs that the correction would change."""
    pairs = []
    for m in WORD.finditer(text):
        new = correct_word(m.group(0))
        if new != m.group(0):
            pairs.append((m.group(0), new))
    return pairs
