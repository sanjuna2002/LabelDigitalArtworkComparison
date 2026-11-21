"""Compare work order requirements with the text found on each label.

Statuses
  MATCHED     an accepted rendering of the requirement appears exactly
  WRONG       not exact, but a close match exists (shows what the label says)
  MISSING     nothing close enough on the label
  ADDITIONAL  label text that no requirement accounts for

Exact means character-for-character. The only layout tolerance: a line
break on the label may stand for a space or for nothing, because labels
wrap text into narrow columns (see cleaning.py). Spaces inside a line are
strict: "77%recycled" does not match "77% recycled".

Matching runs in passes:
  1. exact search over the whole label text (longest requirement first)
  2. exact search again with lines that were already fully matched set
     aside, so text that flows around a short item (e.g. a factory code
     printed between two halves of a care phrase) is still found
  3. close-match search for what is left -> WRONG, otherwise MISSING
  4. unused label text -> ADDITIONAL
"""

from __future__ import annotations

import re
from itertools import permutations
from dataclasses import dataclass

from rapidfuzz import fuzz

from . import rules
from .cleaning import is_meaningful, join_layout_lines, ocr_confusion_hint
from .types import LabelInstance, MatchRow, Requirement, TextLine, WorkOrderData

FUZZY_THRESHOLD = 75.0
SIZE_FUZZY_THRESHOLD = 88.0
STATUS_ORDER = {"WRONG": 0, "MISSING": 1, "ADDITIONAL": 2, "MATCHED": 3}


@dataclass
class _Char:
    panel: str
    line: TextLine | None


class LabelStream:
    """All text of one label instance as a single string with per-char metadata."""

    def __init__(self, instance: LabelInstance):
        parts: list[str] = []
        self.meta: list[_Char] = []
        for panel in instance.panels():
            for line in panel.lines:
                if parts:
                    parts.append("\n")
                    self.meta.append(_Char(panel.name, None))
                parts.append(line.text)
                self.meta.extend(_Char(panel.name, line) for _ in line.text)
        self.text = "".join(parts)
        self.used = [False] * len(self.text)

    def view(self, skip_finished_lines: bool = False) -> tuple[str, list[int]]:
        """(text, original index of each char). Optionally drop fully used lines."""
        if not skip_finished_lines:
            return self.text, list(range(len(self.text)))
        finished = set()
        by_line: dict[int, list[int]] = {}
        for i, m in enumerate(self.meta):
            if m.line is not None:
                by_line.setdefault(id(m.line), []).append(i)
        for key, idxs in by_line.items():
            if all(self.used[i] for i in idxs):
                finished.add(key)
        chars, index = [], []
        skip_next_break = False
        for i, (ch, m) in enumerate(zip(self.text, self.meta)):
            if m.line is not None and id(m.line) in finished:
                skip_next_break = True
                continue
            if ch == "\n" and (skip_next_break or not chars or chars[-1] == "\n"):
                skip_next_break = False
                if chars and chars[-1] != "\n":
                    chars.append(ch)
                    index.append(i)
                continue
            skip_next_break = False
            chars.append(ch)
            index.append(i)
        return "".join(chars), index

    def is_free(self, idxs) -> bool:
        return not any(self.used[i] for i in idxs)

    def consume(self, idxs) -> None:
        for i in idxs:
            self.used[i] = True

    def text_of(self, idxs) -> str:
        """Found text for display: label line breaks joined with the layout rule."""
        return join_layout_lines("".join(self.text[i] for i in idxs).split("\n"))

    def locate(self, idxs):
        lines = []
        for i in idxs:
            m = self.meta[i]
            if m.line is not None and all(m.line is not l for l in lines):
                lines.append(m.line)
        if not lines:
            return "", None, ""
        bbox = (min(l.bbox[0] for l in lines), min(l.bbox[1] for l in lines),
                max(l.bbox[2] for l in lines), max(l.bbox[3] for l in lines))
        panel = next(self.meta[i].panel for i in idxs if self.meta[i].line is not None)
        source = "ocr" if any(l.source == "ocr" for l in lines) else "text_layer"
        return panel, bbox, source


def build_pattern(expected: str) -> re.Pattern:
    """Regex for `expected` where a label line break may replace a space or sit between any two chars."""
    out = []
    for i, ch in enumerate(expected):
        if ch == " ":
            out.append(r"[ \n]")
            continue
        if i > 0 and expected[i - 1] != " ":
            out.append(r"\n?")
        out.append(re.escape(ch))
    return re.compile("".join(out))


def _word_char(ch: str) -> bool:
    """Latin letters/digits glue into words; CJK characters do not."""
    return bool(ch) and ((ch.isascii() and ch.isalnum()) or (ch.isalpha() and ord(ch) < 0x2E80))


def _boundary_ok(text: str, start: int, end: int, variant: str) -> bool:
    """Reject a match glued inside a longer word/number (e.g. 'M/170/72A' inside 'XM/170/72A')."""
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    if _word_char(variant[0]) and _word_char(before):
        return False
    if _word_char(variant[-1]) and _word_char(after):
        return False
    return True


def _find_exact(stream: LabelStream, variants: list[str], skip_finished: bool):
    text, index = stream.view(skip_finished)
    for variant in variants:
        if not variant:
            continue
        for m in build_pattern(variant).finditer(text):
            idxs = index[m.start():m.end()]
            if stream.is_free(idxs) and _boundary_ok(text, m.start(), m.end(), variant):
                return idxs, variant
    return None


def _find_fuzzy(stream: LabelStream, expected: str):
    text, index = stream.view(skip_finished_lines=True)
    masked = "".join("\x00" if stream.used[i] else (" " if c == "\n" else c) for c, i in zip(text, index))
    if not masked.strip("\x00 "):
        return None
    res = fuzz.partial_ratio_alignment(expected, masked, score_cutoff=FUZZY_THRESHOLD)
    if res is None:
        return None
    start, end = res.dest_start, res.dest_end
    while start > 0 and masked[start - 1] not in " \x00":  # widen to whole words
        start -= 1
    while end < len(masked) and masked[end] not in " \x00":
        end += 1
    found = masked[start:end]
    if "\x00" in found or not found.strip():
        return None
    ratio = len(found) / max(len(expected), 1)
    if ratio < 0.5 or ratio > 1.6:
        return None
    score = fuzz.ratio(expected, found)
    if score < FUZZY_THRESHOLD - 10:
        return None
    return index[start:end], float(score)


# Apostrophe/quote shapes OCR cannot tell apart (’ vs '). Only used in the
# "OCR-tolerant" pass; text-layer text that differs this way is still WRONG.
_SQ = "['’‘ʼ`]"
_DQ = "[\"“”]"
_QUOTE_CLASS = {"'": _SQ, "’": _SQ, "‘": _SQ, "ʼ": _SQ, "`": _SQ, '"': _DQ, "“": _DQ, "”": _DQ}


def _layout_difference(expected: str, found: str) -> str:
    """What differs between two strings that match when spaces and quote shapes are ignored."""
    quotes = str.maketrans({c: "'" for c in "'’‘ʼ`"} | {c: '"' for c in '"“”'})
    spaces_differ = expected.translate(quotes) != found.translate(quotes)
    quotes_differ = expected.replace(" ", "") != found.replace(" ", "")
    if spaces_differ and quotes_differ:
        return "spacing and apostrophe shape"
    return "apostrophe/quote shape" if quotes_differ else "spacing"


def _find_ignoring_spaces(stream: LabelStream, variants: list[str]):
    text, index = stream.view(skip_finished_lines=True)
    for variant in variants:
        compact = variant.replace(" ", "")
        if not compact:
            continue
        pattern = re.compile(r"[ \n]*".join(_QUOTE_CLASS.get(c, re.escape(c)) for c in compact))
        for m in pattern.finditer(text):
            idxs = index[m.start():m.end()]
            if stream.is_free(idxs) and _boundary_ok(text, m.start(), m.end(), compact):
                return idxs, variant
    return None


def _find_value_with_other_prefix(stream: LabelStream, req: Requirement):
    """For prefixed fields (RN/CA/ID): the value is printed but with an unaccepted prefix."""
    if len(req.variants) < 2 or not req.raw or req.raw == req.expected:
        return None
    text, index = stream.view(skip_finished_lines=True)
    max_prefix = max(len(v) for v in req.variants) - len(req.raw) + 2
    for m in re.finditer(re.escape(req.raw), text):
        idxs = index[m.start():m.end()]
        if not stream.is_free(idxs) or not _boundary_ok(text, m.start(), m.end(), req.raw):
            continue
        start = m.start()
        while start > 0 and m.start() - start < max_prefix and text[start - 1] not in "\n" \
                and (text[start - 1].isalpha() or text[start - 1] in "# :") \
                and not stream.used[index[start - 1]]:
            start -= 1
        while start < m.start() and text[start] == " ":
            start += 1
        if start == m.start():
            continue  # no prefix at all: leave it to the close-match step
        return index[start:m.end()]
    return None


def match_instance(instance: LabelInstance, requirements: list[Requirement],
                   allowed: list[Requirement], unchecked: dict[str, str] | None = None) -> list[MatchRow]:
    stream = LabelStream(instance)
    rows: dict[int, MatchRow] = {}
    pending = sorted(requirements, key=lambda r: -len(r.expected))

    def matched_row(req, idxs, variant, order):
        panel, bbox, source = stream.locate(idxs)
        return MatchRow("MATCHED", req.field, req.label, variant, stream.text_of(idxs), instance.key,
                        panel, bbox, 100.0, source, order=order)

    # 1 + 2) exact passes
    for skip_finished in (False, True):
        still = []
        for req in pending:
            hit = _find_exact(stream, req.variants or [req.expected], skip_finished)
            if hit:
                idxs, variant = hit
                stream.consume(idxs)
                rows[id(req)] = matched_row(req, idxs, variant, req.order)
            else:
                still.append(req)
        pending = still

    # allowed text (brand): matched if present, never missing, not scored
    allowed_rows = []
    for req in allowed:
        hit = _find_exact(stream, req.variants or [req.expected], True)
        if hit:
            idxs, _ = hit
            stream.consume(idxs)
            row = matched_row(req, idxs, req.expected, -1)
            row.note = "Allowed: appears in the work order header (not scored)."
            allowed_rows.append(row)

    # 2b) differs only in spacing: OCR text -> MATCHED (spacing unverifiable), text layer -> WRONG
    still = []
    for req in pending:
        hit = _find_ignoring_spaces(stream, req.variants or [req.expected])
        if not hit:
            still.append(req)
            continue
        idxs, variant = hit
        panel, bbox, source = stream.locate(idxs)
        found = stream.text_of(idxs)
        stream.consume(idxs)
        what = _layout_difference(variant, found)
        if source == "ocr" and rules.OCR_IGNORE_SPACING:
            rows[id(req)] = MatchRow("MATCHED", req.field, req.label, variant, found, instance.key, panel, bbox,
                                     100.0, source, order=req.order,
                                     note=f"Read by OCR; {what} could not be verified - check visually.")
        else:
            rows[id(req)] = MatchRow("WRONG", req.field, req.label, req.expected, found, instance.key, panel, bbox,
                                     None, source, order=req.order, note=f"{what.capitalize()} differs.")
    pending = still

    # 3) close matches -> WRONG, otherwise MISSING
    for req in pending:
        prefixed = _find_value_with_other_prefix(stream, req)
        if prefixed:
            idxs = prefixed
            stream.consume(idxs)
            panel, bbox, source = stream.locate(idxs)
            accepted = ", ".join(req.variants[:3])
            rows[id(req)] = MatchRow("WRONG", req.field, req.label, req.expected, stream.text_of(idxs),
                                     instance.key, panel, bbox, None, source, order=req.order,
                                     note=f"Value is correct but printed in a format not accepted ({accepted}...).")
            continue
        hit = _find_fuzzy(stream, req.expected)
        if hit:
            idxs, score = hit
            stream.consume(idxs)
            found = stream.text_of(idxs)
            panel, bbox, source = stream.locate(idxs)
            note = _explain(req.expected, found)
            if source == "ocr":
                note = ((ocr_confusion_hint(req.expected, found) or note) + " Read by OCR - verify visually.").strip()
            rows[id(req)] = MatchRow("WRONG", req.field, req.label, req.expected, found, instance.key,
                                     panel, bbox, round(score, 1), source, note=note, order=req.order)
        else:
            rows[id(req)] = MatchRow("MISSING", req.field, req.label, req.expected, "", instance.key,
                                     order=req.order, note="Not found on the label.")

    # 4) leftovers -> ADDITIONAL
    ordered = sorted(rows.values(), key=lambda r: r.order)
    return allowed_rows + ordered + _leftovers(stream, instance.key, unchecked or {})


def _leftovers(stream: LabelStream, key: str, unchecked: dict[str, str] | None = None) -> list[MatchRow]:
    """Group unused characters into runs (a run may continue onto the next line of the same panel)."""
    out = []
    i, n = 0, len(stream.text)
    order = 10_000
    while i < n:
        if stream.used[i] or stream.text[i] == "\n":
            i += 1
            continue
        j = i
        while j < n and not stream.used[j] and (stream.text[j] != "\n" or (
                j + 1 < n and not stream.used[j + 1] and stream.meta[j + 1].panel == stream.meta[i].panel)):
            j += 1
        idxs = list(range(i, j))
        text = " ".join(stream.text[i:j].split())
        if is_meaningful(text):
            panel, bbox, source = stream.locate(idxs)
            order += 1
            source_field = _unchecked_field(text, unchecked or {})
            note = (f"This text is in the work order field “{source_field}”, which is not set to be checked "
                    "against the label (an admin can change this on the Label fields page)."
                    if source_field else "Text on the label that the work order does not ask for.")
            out.append(MatchRow("ADDITIONAL", "additional_text", "Not in work order", "", text, key,
                                panel, bbox, None, source, note=note, order=order))
        i = j
    return out


def _unchecked_field(text: str, unchecked: dict[str, str]) -> str:
    """Name of a not-checked work order field whose value is (part of) this label text, if any."""
    t = _compact(text).casefold()
    if len(t) < 3:
        return ""
    values = [(name, _compact(value).casefold()) for name, value in unchecked.items()]
    values = [(name, v) for name, v in values if len(v) >= 3]
    tests = (lambda v: t == v, lambda v: v in t, lambda v: len(t) >= 5 and t in v)  # best evidence first
    for test in tests:
        for name, v in values:
            if test(v):
                return name
    return ""


def _explain(expected: str, found: str) -> str:
    if expected.replace(" ", "") == found.replace(" ", ""):
        return "Spacing differs."
    if expected.lower() == found.lower():
        return "Upper/lower case differs."
    return ""


# --------------------------------------------------------------------------
# label instances
# --------------------------------------------------------------------------

def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def assign_sizes(regions, wo: WorkOrderData) -> None:
    """Set region.size_key to the WO size printed in it (longest match wins)."""
    sizes = sorted((s.size for s in wo.sizes), key=len, reverse=True)
    size_like = [re.compile(p) for p in rules.SIZE_LIKE_PATTERNS]
    for region in regions:
        text = "\n".join(l.text for p in region.panels for l in p.lines)
        region.size_key = None
        for size in sizes:
            # whitespace/line breaks may appear anywhere inside the printed size
            pattern = re.compile(r"\s*".join(re.escape(c) for c in _compact(size)))
            for m in pattern.finditer(text):
                if _boundary_ok(text, m.start(), m.end(), _compact(size)):
                    region.size_key = size
                    break
            if region.size_key:
                break
        if region.size_key is None and wo.sizes and text:
            # Close but not exact (e.g. OCR read 170 as 17O, or the artwork has a typo):
            # still attach the label to that size so the size row reports WRONG, not MISSING.
            scored = sorted(((fuzz.partial_ratio(_compact(s), _compact(text)), s) for s in sizes), reverse=True)
            if scored and scored[0][0] >= SIZE_FUZZY_THRESHOLD and (
                    len(scored) == 1 or scored[0][0] - scored[1][0] >= 3):
                region.size_key = scored[0][1]
                continue
        if region.size_key is None and wo.sizes and any(p.search(text) for p in size_like):
            snippet = next(m.group(0) for p in size_like if (m := p.search(text)))
            region.size_key = f"UNLISTED:{snippet}"


def build_instances(regions, wo: WorkOrderData) -> list[LabelInstance]:
    if not wo.sizes:
        return [LabelInstance(key="ALL", regions=list(regions))] if regions else []
    assign_sizes(regions, wo)
    shared = [r for r in regions if r.size_key is None]
    instances = []
    for s in wo.sizes:
        own = [r for r in regions if r.size_key == s.size]
        instances.append(LabelInstance(key=s.size, regions=own + shared if own else []))
    seen = set()
    for r in regions:
        if r.size_key and r.size_key.startswith("UNLISTED:") and r.size_key not in seen:
            seen.add(r.size_key)
            own = [x for x in regions if x.size_key == r.size_key]
            instances.append(LabelInstance(key=r.size_key, regions=own + shared))
    return instances


def match_all(instances: list[LabelInstance], wo: WorkOrderData, progress=None) -> list[MatchRow]:
    rows: list[MatchRow] = []
    common = [r for r in wo.requirements if r.size_key is None]
    for i, inst in enumerate(instances):
        if progress:
            progress(i, len(instances), "Label" if inst.key == "ALL" else inst.key)
        if not inst.regions:
            rows.append(MatchRow("MISSING", "size", "Size", inst.key, "", inst.key,
                                 note="No label for this size was found on the artwork."))
            continue
        if inst.key.startswith("UNLISTED:"):
            reqs = common
        else:
            reqs = common + [r for r in wo.requirements if r.size_key == inst.key]
        allowed = [a for a in wo.allowed if a.size_key in (None, inst.key)]
        rows.extend(_match_best_side_order(inst, reqs, allowed, wo.unchecked))
    return rows


def _match_best_side_order(inst: LabelInstance, reqs, allowed, unchecked=None) -> list[MatchRow]:
    """Match, trying other reading orders when the sides have no "Side N" caption.

    Text can run from one side onto the next (a care phrase continuing on the
    back). With named sides the order is known; without captions (outlined
    artwork) it is not, so each order of the unnamed sides is tried and the one
    that matches most requirements exactly wins. Folds are always read last.
    """
    rows = match_instance(inst, reqs, allowed, unchecked)
    unnamed = [p for p in inst.panels() if p.lines and (p.number == 0 or 1000 <= p.number < 2000)]
    if len(unnamed) < 2 or len(unnamed) > 4 or not any(r.status != "MATCHED" for r in rows):
        return rows
    original = [p.number for p in unnamed]

    def quality(rs):
        s = summarize(rs)
        return (s["matched"], -s["wrong"], -s["missing"], -s["additional"])

    best, best_q, best_order = rows, quality(rows), original
    for perm in permutations(range(len(unnamed))):
        order = [1000 + perm[i] for i in range(len(unnamed))]
        if order == original:
            continue
        for p, n in zip(unnamed, order):
            p.number = n
        candidate = match_instance(inst, reqs, allowed, unchecked)
        q = quality(candidate)
        if q > best_q:
            best, best_q, best_order = candidate, q, order
    for p, n in zip(unnamed, best_order):
        p.number = n
    return best


def summarize(rows: list[MatchRow]) -> dict:
    counts = {k: 0 for k in STATUS_ORDER}
    for r in rows:
        if r.order == -1:  # allowed (brand) rows are informational
            continue
        counts[r.status] += 1
    total = sum(counts.values())
    score = round(100 * counts["MATCHED"] / total, 1) if total else 0.0
    return {**{k.lower(): v for k, v in counts.items()}, "total": total, "score": score}
