"""Accuracy metrics for text recognition: CER and WER.

Both are edit distance (Levenshtein) divided by the reference length.
Normalisation is Turkish-aware: plain ``str.lower()`` maps "I" to "i̇"
(i + combining dot), which would count as a spurious error, so we map
"I" -> "ı" and "İ" -> "i" ourselves.
"""

# imports: tools for text patterns and for standard letter forms
from __future__ import annotations

import re
import unicodedata

# pattern that matches any run of spaces or line breaks
_WS = re.compile(r"\s+")


# makes text lowercase using Turkish rules (I becomes ı and İ becomes i)
def turkish_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


# cleans a text so two texts can be compared fairly
def normalize(text: str, *, lowercase: bool = True) -> str:
    """NFC-normalise, collapse whitespace and optionally lowercase (Turkish rules)."""
    # give accented letters one standard form
    text = unicodedata.normalize("NFC", text)
    # make it lowercase if asked
    if lowercase:
        text = turkish_lower(text)
    # squeeze extra spaces into one and trim the ends
    return _WS.sub(" ", text).strip()


# patterns for math code (LaTeX) that we remove from typed text
_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|textbf|mathbf|operatorname)\s*\{([^{}]*)\}")
_LATEX_WORDS = {r"\times": " x ", r"\cdot": " ", r"\pm": " ", r"\left": " ", r"\right": " ", r"\frac": " "}
_LATEX_OTHER = re.compile(r"\\[A-Za-z]+")
_NOT_LETTER_OR_DIGIT = re.compile(r"[^\w]|_")


# keeps only letters, digits and single spaces so only reading mistakes count
def letters_only(text: str) -> str:
    """Keep only letters, digits and single spaces, so that only reading mistakes count.

    The handwriting pages come from TurkishOCR-Bench, whose rule is: differences in notation
    (Markdown, LaTeX, bullets, arrows, punctuation style) are not mistakes, reading errors are.
    Nobody writes "\\frac" or "\\text" on paper, so we remove that notation from the typed text
    and do the same to every reader's output. Only an early test used this function. The results in the README
    come from corpus_scores.
    """
    # turn special symbols into plain ones
    text = unicodedata.normalize("NFKC", text)  # V₁ -> V1, ² -> 2
    # keep the words inside math text commands
    text = _LATEX_TEXT.sub(r" \1 ", text)
    # replace math words like times with simple symbols
    for command, replacement in _LATEX_WORDS.items():
        text = text.replace(command, replacement)
    # remove any other math commands
    text = _LATEX_OTHER.sub(" ", text)
    # turn punctuation into spaces, then clean up the text
    text = _NOT_LETTER_OR_DIGIT.sub(" ", text)
    return normalize(text)


# counts the fewest changes (add, remove, swap) needed to turn one text into the other
def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (strings or token lists)."""
    # make sure a is the longer one
    if len(a) < len(b):
        a, b = b, a
    # fill a counting table one row at a time
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


# character error rate: the share of letters that are wrong (lower is better)
def cer(reference: str, hypothesis: str, *, lowercase: bool = True) -> float:
    """Character error rate. Empty reference -> 0.0 if hypothesis is empty else 1.0."""
    # clean both texts the same way
    ref = normalize(reference, lowercase=lowercase)
    hyp = normalize(hypothesis, lowercase=lowercase)
    # with no correct text, an empty answer scores 0 and anything else scores 1
    if not ref:
        return 0.0 if not hyp else 1.0
    # mistakes divided by the length of the correct text
    return edit_distance(ref, hyp) / len(ref)


# word error rate: the share of words that are wrong (lower is better)
def wer(reference: str, hypothesis: str, *, lowercase: bool = True) -> float:
    """Word error rate."""
    # clean both texts and cut them into words
    ref = normalize(reference, lowercase=lowercase).split()
    hyp = normalize(hypothesis, lowercase=lowercase).split()
    # with no correct text, an empty answer scores 0 and anything else scores 1
    if not ref:
        return 0.0 if not hyp else 1.0
    # mistakes divided by the number of correct words
    return edit_distance(ref, hyp) / len(ref)


# gives the overall letter and word error rates for many pages together
def corpus_scores(pairs, *, lowercase: bool = True) -> dict:
    """Micro-averaged CER/WER over (reference, hypothesis) pairs.

    Total edits / total reference length, so long pages weigh more than short ones.
    """
    # running totals of mistakes and lengths
    char_edits = char_total = word_edits = word_total = 0
    # add up the mistakes of every page
    for reference, hypothesis in pairs:
        ref = normalize(reference, lowercase=lowercase)
        hyp = normalize(hypothesis, lowercase=lowercase)
        char_edits += edit_distance(ref, hyp)
        char_total += len(ref)
        word_edits += edit_distance(ref.split(), hyp.split())
        word_total += len(ref.split())
    # final scores: total mistakes divided by total length
    return {
        "cer": char_edits / char_total if char_total else 0.0,
        "wer": word_edits / word_total if word_total else 0.0,
        "n_pages": len(list(pairs)) if not hasattr(pairs, "__next__") else None,
    }
