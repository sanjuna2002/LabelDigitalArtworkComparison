"""Similarity scores between work order text and label text.

These are measurements shown next to each result (the decision itself is
still the exact-match rule in matcher.py). They are also the features for
the planned ML step (classifying flagged rows as real artwork errors vs OCR
noise), so they are stored with every result row.

Recommended primary score: normalised Levenshtein similarity
    similarity = 1 - edit_distance(a, b) / max(len(a), len(b))
* character level, so one wrong digit or letter lowers it;
* works the same for Latin, accented and Chinese text;
* its inverse on OCR text is the character error rate (CER), the standard
  OCR accuracy measure.

Supporting scores:
* token Jaccard  - overlap of words (split on spaces and "/"), catches words
  dropped or reordered rather than misspelled;
* CER            - edit_distance / len(work order text), only meaningful for
  text read by OCR.

Not used on purpose: embedding / semantic similarity. "57% cotton" and
"75% cotton" mean almost the same thing to a language model, which is
exactly the difference compliance checking must catch.
"""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein

# Score bands (percent of normalised Levenshtein similarity).
BANDS = [
    (100.0, "exact", "Exact"),
    (90.0, "close", "Very close - check visually"),
    (75.0, "different", "Different"),
    (0.0, "absent", "Not found"),
]

_TOKEN_SPLIT = re.compile(r"[\s/|,;]+")


def char_similarity(expected: str, found: str) -> float | None:
    """Normalised Levenshtein similarity in percent (100 = identical)."""
    if not expected and not found:
        return None
    return round(Levenshtein.normalized_similarity(expected or "", found or "") * 100, 1)


def token_jaccard(expected: str, found: str) -> float | None:
    a = {t for t in _TOKEN_SPLIT.split(expected or "") if t}
    b = {t for t in _TOKEN_SPLIT.split(found or "") if t}
    if not a and not b:
        return None
    return round(100 * len(a & b) / len(a | b), 1)


def cer(expected: str, found: str) -> float | None:
    """Character error rate in percent: edits needed / length of the work order text."""
    if not expected:
        return None
    return round(100 * Levenshtein.distance(expected, found or "") / len(expected), 1)


def band(similarity: float | None) -> tuple[str, str]:
    """(key, label) of the score band for a similarity percentage."""
    if similarity is None:
        return "na", "Not applicable"
    for floor, key, label in BANDS:
        if similarity >= floor:
            return key, label
    return "absent", "Not found"


def scores(expected: str, found: str, source: str) -> dict:
    """All scores for one result row. Additional text (no expected) has none."""
    if not expected:
        return {"char_similarity": None, "token_jaccard": None, "cer": None}
    return {
        "char_similarity": char_similarity(expected, found),
        "token_jaccard": token_jaccard(expected, found),
        "cer": cer(expected, found) if source == "ocr" else None,
    }
