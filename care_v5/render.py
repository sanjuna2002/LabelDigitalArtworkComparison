"""The old v4 training renderer: draws every care icon with random style.

Kept only for care_v5/inject.py, which uses it for replacement icons when no
real crop exists. Not used for v5 training (see synth.py).

draw(name, rng) returns a grey PIL image (white background, black ink) of one
icon. Every call picks a new style - line weight, tub taper and waves, iron
shape, thick or thin base, a cross that overshoots or not, the font of the
numbers - so the model sees the US, EU and Chinese drawing styles.

`clean(name)` draws the plain middle-of-the-road version (used as the
reference picture of each icon and for the template-matching baseline).
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from engine.care.names import NAMES, OTHER, spec

C = 256          # canvas
FONT_DIR = Path("C:/Windows/Fonts")
NUM_FONTS = ["arial.ttf", "arialbd.ttf", "ARIALN.TTF", "ARIALNB.TTF", "bahnschrift.ttf", "calibri.ttf",
             "calibrib.ttf", "verdana.ttf", "verdanab.ttf", "tahoma.ttf", "tahomabd.ttf", "segoeui.ttf",
             "segoeuib.ttf", "framd.ttf", "consola.ttf"]
SERIF_FONTS = ["times.ttf", "timesbd.ttf", "georgia.ttf", "georgiab.ttf", "GARA.TTF", "GARABD.TTF", "BASKVILL.TTF",
               "BOD_R.TTF", "BOD_B.TTF", "pala.ttf", "palab.ttf", "BOOKOS.TTF", "constan.ttf", "cambriab.ttf"]
OTHER_FONTS = NUM_FONTS + SERIF_FONTS + ["msyh.ttc", "msyhbd.ttc", "simsun.ttc", "impact.ttf", "trebuc.ttf",
                                         "trebucbd.ttf"]
# Round letters look most like icons (an empty circle is the dry-clean symbol);
# v2 draws them often. Found on real labels in brand names (VICTORIA'S SECRET, PINK).
ROUND_LETTERS = "OoQCcGDd0eUuSs8B"


@lru_cache(maxsize=256)
def _font(name: str, size: int):
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


class Style:
    def __init__(self, rng: random.Random | None):
        r = rng
        u = (lambda a, b: r.uniform(a, b)) if r else (lambda a, b: (a + b) / 2)
        ch = (lambda seq: r.choice(seq)) if r else (lambda seq: seq[0])
        self.w = int(u(7, 17))                 # stroke width on the 256 canvas
        self.taper = u(0.06, 0.16)             # tub wall slant
        self.waves = ch([3, 3, 4, 2, 5])
        self.wave_amp = u(5, 12)
        self.wave_above = ch([False, True])    # US style: waves stick up above the walls
        self.tub_h = u(0.62, 0.86)             # tub height / width
        self.font = ch(NUM_FONTS)
        self.text_scale = u(0.85, 1.15)
        self.cross_over = ch([0.0, 0.06, 0.14, 0.22])   # cross overshoot beyond the shape
        self.circle_aspect = ch([1.0, 1.0, 1.15, 1.25, 1.4, 1.55])  # US do-not-dry-clean is an oval
        self.iron_thick_base = ch([False, False, True])  # Chinese style: heavy sole
        # do not bleach: outline triangle (ISO / GINETEX) or blacked-in triangle (ASTM D5489-96c, FTC 1997)
        self.tri_filled_cross = ch([False, True])
        self.dot_r = u(7, 12)
        self.square_r = ch([0, 0, 6, 12])                # rounded square corners
        self.circle_in = u(0.62, 0.78)                   # tumble circle size / square
        self.tri_h = u(0.82, 0.92)
        self.iron_handle = u(0.42, 0.62)
        self.iron_over = ch([0, 0, 10, 20])
        self.iron_drop = ch([0, 0, 12, 24])
        self.iron_ginetex = ch([True, False])            # v3: GINETEX body + handle bar (else the curved v2 iron)
        self.bar_gap = u(14, 22)
        self.dot_gap = u(2.4, 3.2)                       # dot spacing in dot radii
        # v4: bold print as on heat-seal labels - thick strokes, big dots that almost touch
        self.heavy = ch([False, False, False, True])
        if self.heavy:
            self.w = int(self.w * 1.5)
            self.dot_r = self.dot_r * 1.3
            self.dot_gap = u(2.05, 2.5)


# ------------------------------------------------------------------ parts

def _line(d, pts, w):
    d.line(pts, fill=0, width=w, joint="curve")
    for p in (pts[0], pts[-1]):
        d.ellipse([p[0] - w / 2 + 1, p[1] - w / 2 + 1, p[0] + w / 2 - 1, p[1] + w / 2 - 1], fill=0)


def _cross(d, box, s: Style, over=None):
    x0, y0, x1, y1 = box
    o = s.cross_over if over is None else over
    dx, dy = (x1 - x0) * o, (y1 - y0) * o
    _line(d, [(x0 - dx, y0 - dy), (x1 + dx, y1 + dy)], s.w)
    _line(d, [(x0 - dx, y1 + dy), (x1 + dx, y0 - dy)], s.w)


def _dots(d, cx, cy, n, s: Style, fill=0):
    r = s.dot_r
    step = r * s.dot_gap
    start = cx - step * (n - 1) / 2
    for i in range(n):
        x = start + i * step
        d.ellipse([x - r, cy - r, x + r, cy + r], fill=fill)


def _bars(d, x0, x1, y, n, s: Style):
    for i in range(n):
        yy = y + s.bar_gap * (i + 1)
        _line(d, [(x0, yy), (x1, yy)], max(4, int(s.w * 0.8)))


def _text(d, cx, cy, txt, size, s: Style, fill=0):
    f = _font(s.font, max(8, int(size * s.text_scale)))
    b = d.textbbox((0, 0), txt, font=f)
    d.text((cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2), txt, font=f, fill=fill)


def _tub(d, s: Style):
    W = 190
    H = W * s.tub_h
    x0, x1 = (C - W) / 2, (C + W) / 2
    y0 = (C - H) / 2 + 6
    y1 = y0 + H
    inset = W * s.taper
    top = y0 - (s.wave_amp if s.wave_above else 0)
    _line(d, [(x0, top), (x0 + inset, y1), (x1 - inset, y1), (x1, top)], s.w)
    pts = []
    n = 60
    for i in range(n + 1):
        t = i / n
        x = x0 + (x1 - x0) * t
        y = y0 + s.wave_amp * 0.5 * (1 - math.cos(2 * math.pi * s.waves * t)) * (-1 if s.wave_above else 1)
        pts.append((x, y))
    _line(d, pts, max(4, int(s.w * 0.8)))
    return (x0, y0, x1, y1, inset)


def _triangle(d, s: Style, filled=False):
    W = 200
    H = W * s.tri_h
    x0, x1 = (C - W) / 2, (C + W) / 2
    y1 = (C + H) / 2
    y0 = y1 - H
    pts = [((x0 + x1) / 2, y0), (x1, y1), (x0, y1)]
    if filled:
        d.polygon(pts, fill=0)
    else:
        d.polygon(pts, outline=0, width=s.w)
        d.line(pts + [pts[0]], fill=0, width=s.w, joint="curve")
    return x0, y0, x1, y1


def _square(d, s: Style):
    W = 186
    x0, y0 = (C - W) / 2, (C - W) / 2
    x1, y1 = x0 + W, y0 + W
    d.rounded_rectangle([x0, y0, x1, y1], radius=s.square_r, outline=0, width=s.w)
    return x0, y0, x1, y1


def _circle(d, s: Style):
    H = 176
    W = H * s.circle_aspect
    x0, y0 = (C - W) / 2, (C - H) / 2
    d.ellipse([x0, y0, x0 + W, y0 + H], outline=0, width=s.w)
    return x0, y0, x0 + W, y0 + H


def _iron(d, s: Style):
    """Iron, two styles.

    GINETEX (v3): a body with a flat sole, a straight sloped front with a
    rounded top corner and a flat top, plus a separate handle bar above it
    joined to the body at the back.
    Curved (v2): handle line on top, curved front from the handle down to the tip.
    """
    x0, x1 = 28, 228
    y0, y1 = 78, 192
    if s.iron_ginetex:
        body_top = y0 + (y1 - y0) * 0.42
        front_top = x0 + (x1 - x0) * 0.3
        r = 22
        # straight sloped front up to just below the top, then a rounded corner
        # (quadratic curve through the corner point) into the flat body top
        a = (front_top - r * 0.45, body_top + r)
        b = (front_top + r, body_top)
        pts = [(x0, y1), a]
        for i in range(1, 11):
            t = i / 10
            pts.append(((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * front_top + t * t * b[0],
                        (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * body_top + t * t * b[1]))
        pts += [(x1, body_top)]
        _line(d, pts, s.w)
        hx = x1 - (x1 - x0) * s.iron_handle
        _line(d, [(hx, y0), (x1, y0), (x1, y1)], s.w)
        if s.iron_thick_base:
            d.rectangle([x0, y1 - s.w * 2.4, x1, y1 + s.w / 2], fill=0)
        else:
            _line(d, [(x0, y1), (x1, y1)], s.w)
        return x0, y0, x1, y1
    hx = x1 - (x1 - x0) * s.iron_handle      # left end of the handle line
    over = s.iron_over                       # handle sticks out past the front curve
    _line(d, [(x1, y1), (x1, y0), (hx - over, y0)], s.w)
    pts = []
    for i in range(31):
        t = i / 30
        x = hx + (x0 - hx) * t
        y = y0 + s.iron_drop + (y1 - y0 - s.iron_drop) * (t ** 1.5)
        pts.append((x, y))
    _line(d, pts, s.w)
    if s.iron_thick_base:
        d.rectangle([x0, y1 - s.w * 2.4, x1, y1 + s.w / 2], fill=0)
    else:
        _line(d, [(x0, y1), (x1, y1)], s.w)
    return x0, y0, x1, y1


# ------------------------------------------------------------------ icons

def _draw_wash(d, name, s):
    x0, y0, x1, y1, inset = _tub(d, s)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 8
    parts = name.split("_")[1:]
    bars = 1 if "mild" in parts else 2 if "verymild" in parts else 0
    if parts == ["not"]:
        _cross(d, (x0, y0 - 10, x1, y1 + 4), s, over=min(s.cross_over, 0.1))
    elif parts == ["hand"]:
        # GINETEX: a hand reaching down into the tub from above - palm down,
        # four finger tubes pointing into the water, thumb curled to the side
        lw = max(4, s.w - 3)
        px = cx + 2
        top = y0 - 22                      # the wrist starts just above the rim
        palm_bottom = y0 + 14
        d.rectangle([px - 34, top, px + 32, palm_bottom], fill=255)       # hide the water line under the hand
        _line(d, [(px - 34, top), (px - 34, palm_bottom)], lw)
        _line(d, [(px + 32, top), (px + 32, palm_bottom + 12)], lw)
        fw = 16
        for i in range(4):
            fx = px - 33 + i * fw
            d.rounded_rectangle([fx, palm_bottom - 6, fx + fw - 2, y1 - 40 - abs(i - 1.5) * 6], radius=7, fill=255,
                                outline=0, width=max(3, lw - 1))
        d.arc([px - 62, top + 4, px - 26, top + 40], start=200, end=40, fill=0, width=lw)   # thumb
    elif parts == ["any"]:
        pass
    elif parts[0].startswith("dot"):
        _dots(d, cx, cy, int(parts[0][3:]), s)
    elif parts[0].endswith("C"):
        _text(d, cx, cy - 18, parts[0], 64, s)
        _dots(d, cx, cy + 34, int(parts[1][3:]), s)
    else:
        _text(d, cx, cy, parts[0], 78, s)
    if bars:
        _bars(d, x0 + inset, x1 - inset, y1, bars, s)


def _draw_bleach(d, name, s):
    kind = name.split("_")[1]
    if kind == "not":
        filled = s.tri_filled_cross
        x0, y0, x1, y1 = _triangle(d, s, filled=filled)
        _cross(d, (x0 + 10, y0 + 20, x1 - 10, y1), s, over=min(s.cross_over, 0.12))
        return
    x0, y0, x1, y1 = _triangle(d, s)
    if kind == "nonchlorine":
        # two stripes parallel to the left side, in the right half
        apex = ((x0 + x1) / 2, y0)
        for f in (0.30, 0.56):
            bx = x0 + (x1 - x0) * f
            # parallel to left edge: direction (apex - (x0, y1))
            dx, dy = apex[0] - x0, apex[1] - y1
            # intersect with right edge: param t where point = (bx,y1)+t*(dx,dy)
            # right edge from (x1,y1) to apex
            rx, ry = apex[0] - x1, apex[1] - y1
            den = dx * ry - dy * rx
            t = ((x1 - bx) * ry - (y1 - y1) * rx) / den if den else 0.5
            ex, ey = bx + t * dx, y1 + t * dy
            _line(d, [(bx, y1), (ex, ey)], max(4, s.w - 2))


def _draw_tumble(d, name, s):
    x0, y0, x1, y1 = _square(d, s)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rr = (x1 - x0) * s.circle_in / 2
    parts = name.split("_")[1:]
    if parts[0] == "noheat":
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=0)
    else:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=0, width=s.w)
    if parts[0].startswith("dot"):
        _dots(d, cx, cy, int(parts[0][3:]), s)
    if parts[0] == "not":
        _cross(d, (x0, y0, x1, y1), s, over=min(s.cross_over, 0.12))
    bars = 1 if "mild" in parts else 2 if "verymild" in parts else 0
    if bars:
        _bars(d, x0, x1, y1, bars, s)


def _draw_dry(d, name, s):
    x0, y0, x1, y1 = _square(d, s)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W = x1 - x0
    lw = max(6, int(s.w * 1.1))
    parts = name.split("_")[1:]
    if parts == ["line", "curve"]:
        pts = [(x0 + W * t, y0 + W * 0.28 * math.sin(math.pi * t)) for t in [i / 30 for i in range(31)]]
        _line(d, pts, s.w)
        return
    if parts == ["drip", "3lines"]:
        for f in (0.3, 0.5, 0.7):
            _line(d, [(x0 + W * f, y0 + W * 0.18), (x0 + W * f, y1 - W * 0.18)], lw)
        return
    shade = "shade" in parts
    if parts == ["shade"]:
        # US "dry in shade": corner lines only (not checked against ASTM)
        for f in (0.22, 0.38):
            _line(d, [(x0, y0 + W * f), (x0 + W * f, y0)], max(4, s.w - 2))
        return
    if shade:
        # GINETEX: ONE diagonal line across the top-left corner (v2 wrongly drew two)
        _line(d, [(x0, y0 + W * 0.45), (x0 + W * 0.45, y0)], lw)
        cx, cy = cx + W * 0.08, cy + W * 0.06
    drip = "drip" in parts
    if parts[0] == "line":
        xs = (cx - W * 0.12, cx + W * 0.12) if drip else (cx,)
        for x in xs:
            _line(d, [(x, y0 + W * 0.25), (x, y1 - W * 0.25)], lw)
    elif parts[0] == "flat":
        ys = (cy - W * 0.1, cy + W * 0.1) if drip else (cy,)
        for y in ys:
            _line(d, [(x0 + W * 0.22, y), (x1 - W * 0.22, y)], lw)


def _draw_iron(d, name, s):
    x0, y0, x1, y1 = _iron(d, s)
    kind = name.split("_")[1]
    cx = x0 + (x1 - x0) * 0.6
    cy = (y0 + y1) / 2 + 14
    if kind.startswith("dot"):
        _dots(d, cx, cy, int(kind[3:]), s)
    elif kind == "not":
        _cross(d, (x0 + 20, y0, x1, y1), s, over=min(s.cross_over, 0.1))
    elif kind == "nosteam":
        for xx in (x0 + 60, x0 + 120):
            _line(d, [(xx - 14, y1 + 10), (xx + 14, y1 + 46)], max(4, s.w - 3))
            _line(d, [(xx + 14, y1 + 10), (xx - 14, y1 + 46)], max(4, s.w - 3))


def _draw_prof(d, name, s):
    x0, y0, x1, y1 = _circle(d, s)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    parts = name.split("_")[1:]
    if parts == ["dry", "not"]:
        _cross(d, (x0, y0, x1, y1), s)
        return
    if parts == ["wet", "not"]:
        _text(d, cx, cy, "W", 96, s)
        _cross(d, (x0, y0, x1, y1), s)
        return
    if parts[0] in ("P", "F", "A", "W"):
        _text(d, cx, cy, parts[0], 104, s)
    bars = 1 if "mild" in parts else 2 if "verymild" in parts else 0
    if bars:
        _bars(d, x0 + 20, x1 - 20, y1, bars, s)


_OTHER_TEXT = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/#%&()-.,"
               "装饰除外斯里兰卡制造面料棉莫代尔氨纶聚酯纤维反洗请勿熨烫部分")


def _draw_other(d, rng: random.Random, s: Style):
    kind = rng.random()
    if kind < 0.35:
        ch = rng.choice(ROUND_LETTERS)
        f = _font(rng.choice(SERIF_FONTS + NUM_FONTS), rng.randint(150, 230))
        b = d.textbbox((0, 0), ch, font=f)
        d.text(((C - (b[0] + b[2])) / 2, (C - (b[1] + b[3])) / 2), ch, font=f, fill=0)
    elif kind < 0.75:
        n = rng.choice([1, 1, 2, 2, 3])
        txt = "".join(rng.choice(_OTHER_TEXT) for _ in range(n))
        cjk = any(ord(c) > 0x2E80 for c in txt)
        f = _font(rng.choice(["msyh.ttc", "msyhbd.ttc", "simsun.ttc"]) if cjk else rng.choice(OTHER_FONTS),
                  rng.randint(110, 190))
        b = d.textbbox((0, 0), txt, font=f)
        d.text(((C - (b[0] + b[2])) / 2, (C - (b[1] + b[3])) / 2), txt, font=f, fill=0)
    elif kind < 0.88:
        for _ in range(rng.randint(1, 4)):
            pts = [(rng.randint(20, 236), rng.randint(20, 236)) for _ in range(2)]
            _line(d, pts, rng.randint(6, 18))
    else:
        x0, y0 = rng.randint(20, 90), rng.randint(20, 90)
        d.rectangle([x0, y0, rng.randint(150, 236), rng.randint(150, 236)], fill=0 if rng.random() < 0.5 else None,
                    outline=0, width=rng.randint(6, 16))


DRAWERS = {"wash": _draw_wash, "bleach": _draw_bleach, "tumble": _draw_tumble, "dry": _draw_dry,
           "iron": _draw_iron, "prof": _draw_prof}


def draw(name: str, rng: random.Random | None = None) -> Image.Image:
    img = Image.new("L", (C, C), 255)
    d = ImageDraw.Draw(img)
    s = Style(rng)
    if name == OTHER:
        _draw_other(d, rng or random.Random(0), s)
    else:
        key = spec(name)  # drawing key, e.g. "washing_mild_40" -> "wash_40_mild"
        DRAWERS[key.split("_")[0]](d, key, s)
    return img


def clean(name: str) -> Image.Image:
    return draw(name, None)


if __name__ == "__main__":
    # contact sheet of all icons: one clean + three random styles each
    import sys
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "care_v5/data/sheet_v4_renderer.png")
    rng = random.Random(1)
    tile = 72
    names = list(NAMES)
    cols = 4
    sheet = Image.new("L", (cols * 2 * (tile + 4) * 2 + 20, (len(names) // 2 + 1) * (tile + 4)), 255)
    for i, n in enumerate(names):
        r, half = i // 2, i % 2
        x = half * (cols * (tile + 4) + 150)
        y = r * (tile + 4)
        ims = [clean(n)] + [draw(n, rng) for _ in range(cols - 1)]
        for j, im in enumerate(ims):
            sheet.paste(im.resize((tile, tile)), (x + j * (tile + 4), y))
        ImageDraw.Draw(sheet).text((x + cols * (tile + 4) + 2, y + 30), n, fill=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("saved", out)
