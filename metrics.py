"""Accuracy metrics for text recognition: CER and WER.

Both are edit distance (Levenshtein) divided by the reference length.
Normalisation is Turkish-aware: plain ``str.lower()`` maps "I" to "i̇"
(i + combining dot), which would count as a spurious error, so we map
"I" -> "ı" and "İ" -> "i" ourselves.
"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def turkish_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def normalize(text: str, *, lowercase: bool = True) -> str:
    """NFC-normalise, collapse whitespace and optionally lowercase (Turkish rules)."""
    text = unicodedata.normalize("NFC", text)
    if lowercase:
        text = turkish_lower(text)
    return _WS.sub(" ", text).strip()


_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|textbf|mathbf|operatorname)\s*\{([^{}]*)\}")
_LATEX_WORDS = {r"\times": " x ", r"\cdot": " ", r"\pm": " ", r"\left": " ", r"\right": " ", r"\frac": " "}
_LATEX_OTHER = re.compile(r"\\[A-Za-z]+")
_NOT_LETTER_OR_DIGIT = re.compile(r"[^\w]|_")


def letters_only(text: str) -> str:
    """Keep only letters, digits and single spaces, so that only reading mistakes count.

    The handwriting pages come from TurkishOCR-Bench, whose rule is: differences in notation
    (Markdown, LaTeX, bullets, arrows, punctuation style) are not mistakes, reading errors are.
    Nobody writes "\\frac" or "\\text" on paper, so we remove that notation from the typed text
    and do the same to every reader's output.
    """
    text = unicodedata.normalize("NFKC", text)  # V₁ -> V1, ² -> 2
    text = _LATEX_TEXT.sub(r" \1 ", text)
    for command, replacement in _LATEX_WORDS.items():
        text = text.replace(command, replacement)
    text = _LATEX_OTHER.sub(" ", text)
    text = _NOT_LETTER_OR_DIGIT.sub(" ", text)
    return normalize(text)


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (strings or token lists)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str, *, lowercase: bool = True) -> float:
    """Character error rate. Empty reference -> 0.0 if hypothesis is empty else 1.0."""
    ref = normalize(reference, lowercase=lowercase)
    hyp = normalize(hypothesis, lowercase=lowercase)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str, *, lowercase: bool = True) -> float:
    """Word error rate."""
    ref = normalize(reference, lowercase=lowercase).split()
    hyp = normalize(hypothesis, lowercase=lowercase).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def corpus_scores(pairs, *, lowercase: bool = True) -> dict:
    """Micro-averaged CER/WER over (reference, hypothesis) pairs.

    Total edits / total reference length, so long pages weigh more than short ones.
    """
    char_edits = char_total = word_edits = word_total = 0
    for reference, hypothesis in pairs:
        ref = normalize(reference, lowercase=lowercase)
        hyp = normalize(hypothesis, lowercase=lowercase)
        char_edits += edit_distance(ref, hyp)
        char_total += len(ref)
        word_edits += edit_distance(ref.split(), hyp.split())
        word_total += len(ref.split())
    return {
        "cer": char_edits / char_total if char_total else 0.0,
        "wer": word_edits / word_total if word_total else 0.0,
        "n_pages": len(list(pairs)) if not hasattr(pairs, "__next__") else None,
    }
