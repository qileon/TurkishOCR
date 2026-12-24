"""Is a word real Turkish? And a simple correction for words that are not.

A Turkish word analyzer (Zeyrek) tells us if a word is a real Turkish word. The app uses only this check
(is_turkish_word): lm_decode.py gives real words a bonus while it reads.

correct() was our first correction step. The app does not use it any more. If a word is not Turkish, it tries
small changes that readers often get wrong:
i <-> ı, u <-> ü, o <-> ö, s <-> ş, c <-> ç, g <-> ğ (at most two changes per word).
If one of these gives a real word, we use it. Otherwise the word stays as it is.
Example: "lutfen" is not a word, "lütfen" is, so "lutfen" becomes "lütfen".

It does not touch names (capital first letter), words with an apostrophe, numbers
and very short words.
"""

# tools this script needs: quiet logging, text patterns and a memory for repeated answers
import logging
import re
from functools import lru_cache

# letters that are easy to mix up in Turkish
MIX_UPS = {
    "i": "ıî", "ı": "i", "o": "ö", "ö": "o", "u": "üû", "ü": "u", "s": "ş", "ş": "s",
    "c": "ç", "ç": "c", "g": "ğ", "ğ": "g", "a": "â", "â": "a", "î": "i", "û": "u",
}
# a pattern that finds one word in a text (letters only, with an optional part after an apostrophe)
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


# loads the Turkish word analyzer once and reuses it
@lru_cache(maxsize=1)
def _analyzer():
    import zeyrek

    logging.getLogger("zeyrek").setLevel(logging.ERROR)  # Zeyrek prints a lot of warnings
    logging.getLogger("zeyrek.rulebasedanalyzer").setLevel(logging.ERROR)
    return zeyrek.MorphAnalyzer()


# says whether a word is a real Turkish word
@lru_cache(maxsize=200_000)
def is_turkish_word(word):
    return len(_analyzer()._parse(word)) > 0


# makes every spelling of a word where up to two mixed-up letters are swapped
def _variants(word, max_changes=2):
    """All spellings with up to two mixed-up letters changed, fewest changes first."""
    # remembers the new spellings found so far, starting from the original word
    found = {}
    frontier = {word}
    # each round swaps one more letter in the spellings from the last round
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
    # gives the spellings with the fewest changes first
    return sorted(found, key=found.get)


# fixes one word: if it is not Turkish, tries swapped letters until it finds a real word
@lru_cache(maxsize=50_000)
def correct_word(word):
    # leaves very short words, names and words with an apostrophe alone
    if len(word) < 3 or word[0].isupper() or "'" in word or "’" in word:
        return word
    # if the word is already a real Turkish word, keep it
    lowered = word.lower()
    if is_turkish_word(lowered):
        return word
    # tries the swapped spellings and uses the first real word, otherwise keeps the word
    for variant in _variants(lowered):
        if is_turkish_word(variant):
            return variant
    return word


# fixes every word in a text
def correct(text):
    """Correct every word, keep spaces, punctuation and line breaks."""
    return WORD.sub(lambda m: correct_word(m.group(0)), text)


# lists the words that the correction would change, as old and new pairs
def changed_words(text):
    """The (old, new) word pairs that the correction would change."""
    # checks each word and remembers the ones that change
    pairs = []
    for m in WORD.finditer(text):
        new = correct_word(m.group(0))
        if new != m.group(0):
            pairs.append((m.group(0), new))
    return pairs
