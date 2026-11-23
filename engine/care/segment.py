"""Find care icons on a rendered image (outlined artwork, or a work order
care set whose icons are not separate images).

1. ink mask (coloured guide lines removed)
2. connected components, merged when their boxes overlap - an icon is
   usually several pieces (tub + "30" + dots, circle + cross-out ...)
3. keep blobs of icon size and shape
4. chain blobs of similar height that sit side by side on one line
5. split long chains at wide gaps -> groups (one group = one row of icons
   of one symbol system, normally 5)

Text letters and logos can still slip through as blobs; the classifier's
"_other" class and its confidence remove them afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Blob:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def h(self): return self.y1 - self.y0
    @property
    def w(self): return self.x1 - self.x0
    @property
    def cy(self): return (self.y0 + self.y1) / 2


def ink(gray_or_bgr: np.ndarray, thresh: int = 170) -> np.ndarray:
    img = gray_or_bgr
    if img.ndim == 3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        coloured = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = (g < thresh) & ~coloured
    else:
        m = img < thresh
    return m.astype(np.uint8)


def _merge(boxes: list[list[int]], tol: int) -> list[list[int]]:
    boxes = [b[:] for b in boxes]
    changed = True
    while changed:
        changed = False
        boxes.sort()
        out: list[list[int]] = []
        for b in boxes:
            for o in out:
                if b[0] <= o[2] + tol and o[0] <= b[2] + tol and b[1] <= o[3] + tol and o[1] <= b[3] + tol:
                    o[0], o[1] = min(o[0], b[0]), min(o[1], b[1])
                    o[2], o[3] = max(o[2], b[2]), max(o[3], b[3])
                    changed = True
                    break
            else:
                out.append(b)
        boxes = out
    return boxes


def blobs(mask: np.ndarray, merge_tol: int = 0, max_side: int | None = None) -> list[Blob]:
    """Ink pieces merged into blobs. Pieces wider or taller than `max_side`
    (label borders, frames, long rules) are dropped first: they would
    otherwise swallow every icon inside them."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = [[s[0], s[1], s[0] + s[2], s[1] + s[3]] for s in stats[1:]
             if s[4] >= 2 and (max_side is None or max(s[2], s[3]) <= max_side)]
    return [Blob(*b) for b in _merge(boxes, merge_tol)]


def icon_groups(img: np.ndarray, px_per_pt: float, min_h_pt: float = 5.5, max_h_pt: float = 14.0,
                min_run: int = 3, keep=None) -> list[list[Blob]]:
    """Groups of icon-sized blobs in reading order (top to bottom, left to right).

    `keep(crops) -> [bool]` (optional) is asked about every icon-sized blob
    before grouping - the app passes the classifier, so letters and logos are
    dropped first and cannot break up or join rows of icons.
    """
    m = ink(img)
    raw = blobs(m, merge_tol=max(1, int(0.15 * px_per_pt)), max_side=int(2.5 * max_h_pt * px_per_pt))
    raw = [part for b in raw for part in _split_touching(m, b)]
    cands = [b for b in raw
             if min_h_pt * px_per_pt <= b.h <= max_h_pt * px_per_pt and 0.6 <= b.w / max(b.h, 1) <= 2.2]
    if keep is not None and cands:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        flags = keep([gray[b.y0:b.y1, b.x0:b.x1] for b in cands])
        cands = [b for b, f in zip(cands, flags) if f]
    cands.sort(key=lambda b: (b.cy, b.x0))
    lines: list[list[Blob]] = []
    for b in cands:
        for line in lines:
            ref = line[0]
            if abs(b.cy - ref.cy) < 0.35 * ref.h and 0.7 < b.h / ref.h < 1.45:
                line.append(b)
                break
        else:
            lines.append([b])
    groups: list[list[Blob]] = []
    for line in lines:
        line.sort(key=lambda b: b.x0)
        h = float(np.median([b.h for b in line]))
        run = [line[0]]
        for b in line[1:]:
            gap = b.x0 - run[-1].x1
            if gap <= 0.9 * h:
                run.append(b)
            else:
                groups.extend(_split(run, h, min_run))
                run = [b]
        groups.extend(_split(run, h, min_run))
    groups.sort(key=lambda g: (round(g[0].cy / (2 * g[0].h)), g[0].x0))
    return groups


def _split_touching(mask: np.ndarray, b: Blob, depth: int = 0) -> list[Blob]:
    """Two icons printed touching each other come out as one wide blob.
    Cut a blob wider than 1.8x its height at its thinnest ink column."""
    if b.w <= 1.8 * b.h or depth > 3:
        return [b]
    cols = mask[b.y0:b.y1, b.x0:b.x1].sum(axis=0).astype(float)
    lo, hi = int(0.25 * b.h), b.w - int(0.25 * b.h)
    if hi <= lo:
        return [b]
    cut = lo + int(np.argmin(cols[lo:hi]))
    if cols[cut] > 0.15 * b.h:
        return [b]
    parts = []
    for x0, x1 in ((b.x0, b.x0 + cut), (b.x0 + cut + 1, b.x1)):
        sub = mask[b.y0:b.y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            continue
        nb = Blob(x0 + xs.min(), b.y0 + ys.min(), x0 + xs.max() + 1, b.y0 + ys.max() + 1)
        parts.extend(_split_touching(mask, nb, depth + 1))
    return parts


def _split(run: list[Blob], h: float, min_run: int) -> list[list[Blob]]:
    """Split a chain of blobs at gaps clearly wider than the usual gap."""
    if len(run) < min_run:
        return []
    gaps = [run[i + 1].x0 - run[i].x1 for i in range(len(run) - 1)]
    usual = float(np.median(gaps)) if gaps else 0
    out, cur = [], [run[0]]
    for g, b in zip(gaps, run[1:]):
        if g > max(2.2 * usual, usual + 0.35 * h):
            out.append(cur)
            cur = [b]
        else:
            cur.append(b)
    out.append(cur)
    return [g for g in out if len(g) >= min_run]
