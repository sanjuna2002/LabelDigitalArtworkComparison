"""NLP text cleaning shared by the work order and the artwork.

Exact matching means the characters must be identical, so cleaning only
removes things that are *not content*:

* invisible characters (zero-width spaces, soft hyphens, BOM, ...)
* Unicode composition differences (NFC: "é" stored as e + accent == "é")
* layout whitespace: runs of spaces/tabs collapse to one space, leading and
  trailing spaces are trimmed

Nothing is auto-corrected: no spelling fixes, no case folding, no OCR
"guessing". Line breaks are kept as "\n" so the matcher can treat them as
layout (see matcher.build_pattern).
"""

import re
import unicodedata

# Characters that never carry meaning on a label.
INVISIBLE = {
    "​",  # zero width space
    "‌",  # zero width non-joiner
    "‍",  # zero width joiner
    "⁠",  # word joiner
    "﻿",  # BOM / zero width no-break space
    "­",  # soft hyphen
}
_INVISIBLE_RE = re.compile("[" + "".join(INVISIBLE) + "]")

# Kangxi radicals / CJK radical supplement: look-alike code points some PDFs use
# for ordinary Chinese characters (e.g. U+2FA5 "⾥" for U+91CC "里"). They print
# identically, so they are mapped to the ordinary character on both sides.
_RADICAL_RE = re.compile("[⺀-⻿⼀-⿟]")

# Unicode spaces that are visually a normal space.
_SPACE_RE = re.compile(r"[ \t  -   　]+")

# OCR look-alike groups (used only to explain WRONG rows, never to correct).
OCR_CONFUSIONS = [
    set("0OoD"), set("1lI|i"), set("5S"), set("8B"), set("2Z"), set("6G"), set("rn") | {"m"},
]


def normalize_line(text: str) -> str:
    """Clean a single line (no line breaks inside)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _RADICAL_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    text = _INVISIBLE_RE.sub("", text)
    text = _SPACE_RE.sub(" ", text)
    return text.strip()


def normalize(text: str) -> str:
    """Clean multi-line text, keeping line breaks as single "\n"."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [normalize_line(l) for l in text.split("\n")]
    return "\n".join(l for l in lines if l)


def join_layout_lines(lines: list[str]) -> str:
    """Join wrapped lines of ONE value into a single line.

    A wrap is layout, so it becomes a space, except after "/" or next to
    CJK characters, where the original text has no space.
    """
    out = ""
    for line in (normalize_line(l) for l in lines):
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("/") or line.startswith("/") or (is_cjk(out[-1]) or is_cjk(line[0])):
            out += line
        else:
            out += " " + line
    return out


# OCR.space engine 3 describes pictures it sees: "![Washing 30C]", or a row of
# care symbols as "30C 30 triangle circle iron". Those are not label text.
_OCR_IMAGE_TAG = re.compile(r"!\[[^\]]*\]\([^)]*\)|!\[[^\]]*\]")
# "[Washing symbols]", "[care symbols]", "[Iron 110C]": a description, not printed text
_OCR_SYMBOL_NOTE = re.compile(
    r"\[[^\]]*\b(symbols?|washing|wash|iron|ironing|bleach|dry|drying|tumble|care|icon|logo|image)\b[^\]]*\]",
    re.IGNORECASE)
_SYMBOL_WORDS = {
    "triangle", "triangles", "circle", "circles", "square", "squares", "iron", "irons", "ironing", "tub",
    "washtub", "wash", "washing", "bleach", "bleaching", "dry", "drying", "tumble", "cross", "crossed", "x",
    "dot", "dots", "line", "lines", "hand", "symbol", "symbols", "icon", "icons", "care", "and", "with",
    "30", "30c", "40", "40c", "60", "60c", "°c", "c",
}
_SYMBOL_STRONG = {"triangle", "triangles", "circle", "circles", "square", "squares", "tub", "washtub", "iron", "irons", "cross", "crossed"}


def clean_ocr_text(text: str) -> str:
    """Clean one OCR line: drop picture descriptions and rows of care-symbol words, then normalise."""
    text = _OCR_IMAGE_TAG.sub(" ", text or "")
    text = _OCR_SYMBOL_NOTE.sub(" ", text)
    text = re.sub(r"(?i)\*?\[\s*no text (detected|found)\s*\]\*?", " ", text)
    text = text.replace("**", "").replace("__", "")  # engine 3 marks bold text in markdown
    text = re.sub(r"^\s*#{1,6}\s+", "", text)         # ...and headings
    line = normalize_line(text)
    words = [w.strip(".,;:()").lower() for w in line.split()]
    if words and all(w in _SYMBOL_WORDS for w in words) and any(w in _SYMBOL_STRONG for w in words):
        return ""
    return line


def is_cjk(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF or 0xF900 <= code <= 0xFAFF
    )


def is_meaningful(text: str) -> bool:
    """True if the text contains a letter, digit or CJK ideograph (punctuation alone, e.g. "、", is not text)."""
    return any((ch.isalnum() and not (0x3000 <= ord(ch) <= 0x303F)) for ch in text)


def ocr_confusion_hint(expected: str, found: str) -> str:
    """Describe differences that look like typical OCR misreads, if any."""
    if not expected or not found or len(expected) != len(found):
        return ""
    pairs = [(a, b) for a, b in zip(expected, found) if a != b]
    if not pairs:
        return ""
    if all(any(a in g and b in g for g in OCR_CONFUSIONS) for a, b in pairs):
        shown = ", ".join(f"'{b}' read where '{a}' expected" for a, b in pairs[:3])
        return f"Possible OCR misread ({shown}). Check the artwork visually."
    return ""
