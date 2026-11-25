"""Compare work order icons with label icons, position by position.

Every care block found on the label (one per size panel or side, often
repeated) is checked against the work order care set:

  1. rows are paired by symbol system (care-font rows know their system),
     otherwise in order (1st label row <-> 1st work order row)
  2. inside a row, icons are lined up by position; an alignment allows for
     a missing or an extra icon so the rest of the row still lines up
  3. each pair of icons is compared directly (verify.py): the cosine
     similarity of their fingerprints decides MATCHED (same icon) or WRONG;
     an icon with no partner is MISSING / ADDITIONAL; a similarity close to
     the threshold gets the note "check visually"

Names (the model's reading of each icon) are kept only as labels for the
result page; they do not decide anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import names as N
from . import picture, verify
from .classifier import is_icon
from .extract import Icon, IconBlock

MATCHED, WRONG, MISSING, ADDITIONAL = "MATCHED", "WRONG", "MISSING", "ADDITIONAL"


@dataclass
class IconRow:
    block: str            # label block, e.g. "Block 2"
    system: str           # ASTM | ISO | CHINA
    position: int         # 1-based position in the row
    expected: str         # icon name from the work order ("" if none)
    found: str            # icon name on the label ("" if none)
    status: str
    confidence: float = 0.0
    note: str = ""
    expected_icon: Icon | None = None
    found_icon: Icon | None = None
    expected_crop: str = ""   # saved picture paths (check.py)
    found_crop: str = ""
    similarity: float | None = None   # icon-to-icon similarity (None when one side is missing)
    pixel_correlation: float | None = None   # reference only (picture.py), not used to decide
    ssim: float | None = None                # reference only (picture.py), not used to decide

    @property
    def expected_text(self): return N.text(self.expected) if self.expected else ""
    @property
    def found_text(self): return N.text(self.found) if self.found else ""


@dataclass
class CareResult:
    rows: list[IconRow] = field(default_factory=list)
    wo_blocks: list[IconBlock] = field(default_factory=list)
    label_blocks: list[IconBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        s = {k: 0 for k in (MATCHED, WRONG, MISSING, ADDITIONAL)}
        for r in self.rows:
            s[r.status] += 1
        s["total"] = len(self.rows)
        s["check_visually"] = sum(1 for r in self.rows if r.note)
        s["passed"] = s[WRONG] == s[MISSING] == s[ADDITIONAL] == 0 and s["total"] > 0
        return s


def label_blocks(blocks: list[IconBlock]) -> list[IconBlock]:
    """Keep real care blocks: drop non-icons (letters, logos) and blocks with < 3 icons."""
    out = []
    for b in blocks:
        rows = []
        for r in b.rows:
            kept = [i for i in r if is_icon(i)]
            if kept:
                rows.append(kept)
        if sum(len(r) for r in rows) >= 3:
            nb = IconBlock(label=b.label, rows=rows, source=b.source)
            for ri, r in enumerate(rows):
                for c, ic in enumerate(r):
                    ic.row, ic.col = ri, c
            out.append(nb)
    for n, b in enumerate(out, 1):
        b.label = f"Block {n}"
    return out


def _align(exp: list[Icon], got: list[Icon]):
    """Line up two rows. Same length: one to one. Otherwise edit-distance
    alignment where a pair of same icons (similarity >= threshold) costs 0,
    a different icon 1, a gap 1."""
    if len(exp) == len(got):
        return list(zip(exp, got))
    n, m = len(exp), len(got)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if verify.same(exp[i - 1], got[j - 1]) else 1
            D[i][j] = min(D[i - 1][j - 1] + sub, D[i - 1][j] + 1, D[i][j - 1] + 1)
    pairs, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (0 if verify.same(exp[i - 1], got[j - 1]) else 1):
            pairs.append((exp[i - 1], got[j - 1])); i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            pairs.append((exp[i - 1], None)); i -= 1
        else:
            pairs.append((None, got[j - 1])); j -= 1
    return pairs[::-1]


def _system(row) -> str:
    """System of a label row: from a care-font icon in it, else UNK."""
    return next((i.system for i in row if i.font_char), row[0].system)


def _pair_rows(wo: IconBlock, lab: IconBlock):
    """(work order row, label row) pairs; None where a side has no row.

    Label rows whose system is known (care font) pair with the work order row
    of that system. The other label rows take the remaining work order rows in
    order (1st left-over label row <-> 1st left-over work order row).
    """
    known = {}
    unknown = []
    for r in lab.rows:
        sys_ = _system(r)
        if sys_ in ("ASTM", "ISO", "CHINA") and sys_ not in known:
            known[sys_] = r
        else:
            unknown.append(r)
    pairs = []
    for w in wo.rows:
        if w[0].system in known:
            pairs.append((w, known.pop(w[0].system)))
        elif unknown:
            pairs.append((w, unknown.pop(0)))
        else:
            pairs.append((w, None))
    pairs += [(None, r) for r in list(known.values()) + unknown]
    return pairs


def _score(wo: IconBlock, lab: IconBlock) -> int:
    return sum(1 for w, l in _pair_rows(wo, lab) if w and l for e, g in _align(w, l) if e and g and verify.same(e, g))


def compare(wo_blocks: list[IconBlock], found_blocks: list[IconBlock]) -> CareResult:
    res = CareResult(wo_blocks=wo_blocks)
    labs = label_blocks(found_blocks)
    res.label_blocks = labs
    if not wo_blocks and not labs:
        return res
    if not wo_blocks:
        res.warnings.append("The label has care symbols but the work order has no care set.")
        for lab in labs:
            for r in lab.rows:
                for g in r:
                    res.rows.append(IconRow(lab.label, g.system, g.col + 1, "", g.name, ADDITIONAL, g.confidence,
                                            found_icon=g))
        return res
    if not labs:
        res.warnings.append("No care symbols were found on the label.")
        for w in wo_blocks:
            for r in w.rows:
                for e in r:
                    res.rows.append(IconRow("(none)", e.system, e.col + 1, e.name, "", MISSING, expected_icon=e))
        return res
    for lab in labs:
        wo = max(wo_blocks, key=lambda w: _score(w, lab))
        for wrow, lrow in _pair_rows(wo, lab):
            system = wrow[0].system if wrow else _system(lrow)
            for k, (e, g) in enumerate(_align(wrow or [], lrow or []), 1):
                sim = None
                if e and g:
                    sim = verify.similarity(e, g)
                    status = MATCHED if sim >= verify.settings()["threshold"] else WRONG
                elif e:
                    status = MISSING
                else:
                    status = ADDITIONAL
                note = "check visually" if sim is not None and verify.unsure(sim) else ""
                if any(getattr(i, "unknown", False) for i in (e, g) if i is not None):
                    note = "unlike any known care symbol; check visually"
                pc = ss = None
                if e is not None and g is not None:
                    pc, ss = picture.pixel_correlation(e.image, g.image), picture.ssim(e.image, g.image)
                res.rows.append(IconRow(lab.label, system, k, e.name if e else "", g.name if g else "", status,
                                        g.confidence if g else 0.0, note, e, g, similarity=sim,
                                        pixel_correlation=pc, ssim=ss))
    return res
