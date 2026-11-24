"""The care icon vocabulary: one name per distinct symbol.

Codes
-----
The 38 symbols of the GINETEX care symbol table (the reference behind
ISO 3758) use the GINETEX meaning as their code, written the way Kralicek
et al. (ICDAR 2019, "Care Label Recognition", Table IV) transcribe it:
`washing_mild_40`, `drying_tumble_lower_60`, `professional_dry_normal_P`.
Their `text` is the GINETEX wording.

Symbols not in the GINETEX table (US / ASTM D5489 styles, ISO 50 and 70 °C,
"any" variants) follow the same pattern and are marked `ginetex=False`;
their wording is descriptive, not official.

A new name is made only when the printed content differs (numbers, dots,
bars, letters, lines, cross-out). Drawing style (line weight, tub or iron
shape, a cross that overshoots the circle) is not a different symbol: the
US, EU and Chinese drawings of one symbol share a name.

`spec` is the short drawing key used by the training renderer
(care_icons/render.py); `LEGACY` maps the codes used before 2026-11-24
(model v1-v3, saved results) to the current codes.

References: GINETEX, Textile Care Symbols, https://www.ginetex.net/userfiles/files/Textile_care_symbols_en.pdf
            Kralicek, Matas, Busta, Care Label Recognition, ICDAR 2019, Table IV.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Symbol:
    name: str          # code, e.g. "washing_mild_40"
    spec: str          # drawing key for the renderer, e.g. "wash_40_mild"
    category: str      # wash | bleach | dry | iron | professional | other
    text: str          # meaning shown in the app (GINETEX wording where ginetex=True)
    ginetex: bool = False


OTHER = "_other"       # not a care icon (letters, logos, marks): used to reject blobs

# GINETEX wording for the 38 symbols of its table
_GINETEX_TEXT = {
    "washing_normal_95": "Washing, maximum 95 °C, normal process",
    "washing_normal_60": "Washing, maximum 60 °C, normal process",
    "washing_mild_60": "Washing, maximum 60 °C, mild process",
    "washing_normal_40": "Washing, maximum 40 °C, normal process",
    "washing_mild_40": "Washing, maximum 40 °C, mild process",
    "washing_veryMild_40": "Washing, maximum 40 °C, very mild process",
    "washing_normal_30": "Washing, maximum 30 °C, normal process",
    "washing_mild_30": "Washing, maximum 30 °C, mild process",
    "washing_veryMild_30": "Washing, maximum 30 °C, very mild process",
    "washing_hand_40": "Wash by hand, maximum temperature 40 °C",
    "washing_not": "Do not wash",
    "bleaching_any": "Any bleaching agent allowed",
    "bleaching_onlySome": "Only oxygen / non-chlorine bleach allowed",
    "bleaching_not": "Do not bleach",
    "drying_tumble_normal_80": "Tumble drying possible, normal temperature 80 °C",
    "drying_tumble_lower_60": "Tumble drying possible, lower temperature 60 °C",
    "drying_tumble_not": "Do not tumble dry",
    "drying_line": "Line drying",
    "drying_line_drip": "Drip line drying",
    "drying_flat": "Flat drying",
    "drying_flat_drip": "Drip flat drying",
    "drying_line_shade": "Line drying in the shade",
    "drying_line_drip_shade": "Drip line drying in the shade",
    "drying_flat_shade": "Flat drying in the shade",
    "drying_flat_drip_shade": "Drip flat drying in the shade",
    "ironing_plate_200": "Iron at maximum sole plate temperature 200 °C",
    "ironing_plate_150": "Iron at maximum sole plate temperature 150 °C",
    "ironing_plate_110": "Iron at maximum sole plate temperature 110 °C, without steam",
    "ironing_not": "Do not iron",
    "professional_dry_normal_P": "Professional dry cleaning with perchloroethylene and hydrocarbons, normal process",
    "professional_dry_mild_P": "Professional dry cleaning with perchloroethylene and hydrocarbons, mild process",
    "professional_dry_normal_F": "Professional dry cleaning with hydrocarbons, normal process",
    "professional_dry_mild_F": "Professional dry cleaning with hydrocarbons, mild process",
    "professional_dry_not": "Do not dry clean",
    "professional_wet_normal_W": "Professional wet cleaning, normal process",
    "professional_wet_mild_W": "Professional wet cleaning, mild process",
    "professional_wet_veryMild_W": "Professional wet cleaning, very mild process",
    "professional_wet_not": "Do not wet clean",
}

# (spec, code, category, text when not GINETEX) - ORDER IS FIXED: it is the
# order of the model's outputs (engine/care/model/classes.json).
_PROC = {"": "normal", "mild": "mild", "verymild": "veryMild"}
_ROWS: list[tuple[str, str, str, str]] = [
    ("wash_not", "washing_not", "wash", ""),
    ("wash_hand", "washing_hand_40", "wash", ""),
    ("wash_any", "washing_normal_any", "wash", "Machine wash, normal, any temperature (US)"),
]
for _t, _procs in {"30": ("", "mild", "verymild"), "40": ("", "mild", "verymild"), "50": ("", "mild"),
                   "60": ("", "mild"), "70": ("",), "95": ("",)}.items():
    for _p in _procs:
        _ROWS.append((f"wash_{_t}" + (f"_{_p}" if _p else ""), f"washing_{_PROC[_p]}_{_t}", "wash",
                      f"Washing, maximum {_t} °C, {_PROC[_p].replace('veryMild', 'very mild')} process (ISO, not in the GINETEX table)"))
for _t, _d in (("30", 1), ("40", 2), ("50", 3), ("60", 4)):
    for _p in ("", "mild", "verymild"):
        _lab = {"": "normal", "mild": "permanent press (1 bar)", "verymild": "delicate (2 bars)"}[_p]
        _ROWS.append((f"wash_{_t}C_dot{_d}" + (f"_{_p}" if _p else ""), f"washing_{_PROC[_p]}_{_t}C_{_d}dot", "wash",
                      f"Machine wash {_t} °C ({_d} dot{'s' if _d > 1 else ''}), {_lab} (US)"))
for _d in (1, 2, 3, 4):
    _ROWS.append((f"wash_dot{_d}", f"washing_normal_{_d}dot", "wash",
                  f"Machine wash, {_d} dot{'s' if _d > 1 else ''} ({20 + 10 * _d} °C) (US)"))
_ROWS += [
    ("bleach_any", "bleaching_any", "bleach", ""),
    ("bleach_nonchlorine", "bleaching_onlySome", "bleach", ""),
    ("bleach_not", "bleaching_not", "bleach", ""),
    ("tumble_any", "drying_tumble_any", "dry", "Tumble drying, normal, any heat (US)"),
    ("tumble_dot1", "drying_tumble_lower_60", "dry", ""),
    ("tumble_dot2", "drying_tumble_normal_80", "dry", ""),
    ("tumble_dot3", "drying_tumble_high", "dry", "Tumble drying, high heat (3 dots) (US)"),
    ("tumble_noheat", "drying_tumble_noHeat", "dry", "Tumble drying, no heat (filled circle) (US)"),
    ("tumble_not", "drying_tumble_not", "dry", ""),
    ("tumble_any_mild", "drying_tumble_any_mild", "dry", "Tumble drying, permanent press (1 bar) (US)"),
    ("tumble_any_verymild", "drying_tumble_any_veryMild", "dry", "Tumble drying, delicate (2 bars) (US)"),
    ("tumble_dot1_mild", "drying_tumble_lower_60_mild", "dry", "Tumble drying, lower temperature, permanent press (1 dot, 1 bar) (US)"),
    ("tumble_dot2_mild", "drying_tumble_normal_80_mild", "dry", "Tumble drying, normal temperature, permanent press (2 dots, 1 bar) (US)"),
    ("dry_line_curve", "drying_line_US", "dry", "Line drying, curve at the top of the square (US)"),
    ("dry_drip_3lines", "drying_drip_US", "dry", "Drip drying, three vertical lines (US)"),
    ("dry_shade", "drying_shade_US", "dry", "Drying in the shade, corner lines only (US)"),
    ("dry_line", "drying_line", "dry", ""),
    ("dry_line_drip", "drying_line_drip", "dry", ""),
    ("dry_flat", "drying_flat", "dry", ""),
    ("dry_flat_drip", "drying_flat_drip", "dry", ""),
    ("dry_line_shade", "drying_line_shade", "dry", ""),
    ("dry_line_drip_shade", "drying_line_drip_shade", "dry", ""),
    ("dry_flat_shade", "drying_flat_shade", "dry", ""),
    ("dry_flat_drip_shade", "drying_flat_drip_shade", "dry", ""),
    ("iron_any", "ironing_any", "iron", "Iron, any temperature (US)"),
    ("iron_dot1", "ironing_plate_110", "iron", ""),
    ("iron_dot2", "ironing_plate_150", "iron", ""),
    ("iron_dot3", "ironing_plate_200", "iron", ""),
    ("iron_not", "ironing_not", "iron", ""),
    ("iron_nosteam", "ironing_noSteam", "iron", "Iron without steam, crossed steam lines (US)"),
    ("prof_any", "professional_dry_any", "professional", "Dry clean, any solvent, empty circle (US)"),
    ("prof_A", "professional_dry_normal_A", "professional", "Dry clean, any solvent (A)"),
    ("prof_P", "professional_dry_normal_P", "professional", ""),
    ("prof_P_mild", "professional_dry_mild_P", "professional", ""),
    ("prof_F", "professional_dry_normal_F", "professional", ""),
    ("prof_F_mild", "professional_dry_mild_F", "professional", ""),
    ("prof_W", "professional_wet_normal_W", "professional", ""),
    ("prof_W_mild", "professional_wet_mild_W", "professional", ""),
    ("prof_W_verymild", "professional_wet_veryMild_W", "professional", ""),
    ("prof_dry_not", "professional_dry_not", "professional", ""),
    ("prof_wet_not", "professional_wet_not", "professional", ""),
    (OTHER, OTHER, "other", "Not a care icon"),
]

SYMBOLS: tuple[Symbol, ...] = tuple(
    Symbol(code, spec, cat, _GINETEX_TEXT.get(code, txt), code in _GINETEX_TEXT) for spec, code, cat, txt in _ROWS)
NAMES: tuple[str, ...] = tuple(s.name for s in SYMBOLS)
BY_NAME = {s.name: s for s in SYMBOLS}
LEGACY: dict[str, str] = {s.spec: s.name for s in SYMBOLS}   # old code -> current code
CATEGORY_ORDER = ("wash", "bleach", "dry", "iron", "professional")

assert len(set(NAMES)) == len(NAMES)
assert sum(s.ginetex for s in SYMBOLS) == len(_GINETEX_TEXT) == 38


def canon(code: str) -> str:
    """Current code for a current or legacy (pre-2026-11-24) code."""
    return code if code in BY_NAME else LEGACY.get(code, code)


def spec(name: str) -> str:
    """Drawing key for the renderer."""
    return BY_NAME[canon(name)].spec


def text(name: str) -> str:
    s = BY_NAME.get(canon(name))
    return s.text if s else name


CATEGORY_TEXT = {"wash": "Wash", "bleach": "Bleach", "dry": "Dry", "iron": "Iron", "professional": "Dry clean",
                 "other": "Other"}

_BARS = {"mild": "mild", "verymild": "very mild"}
_DRY = {"line_curve": "Line dry", "drip_3lines": "Drip dry", "shade": "Dry in shade", "line": "Line dry",
        "line_drip": "Drip line dry", "flat": "Dry flat", "flat_drip": "Drip flat dry",
        "line_shade": "Line dry, shade", "line_drip_shade": "Drip line dry, shade", "flat_shade": "Dry flat, shade",
        "flat_drip_shade": "Drip flat dry, shade"}
_TUMBLE = {"any": "Tumble dry", "dot1": "Tumble low", "dot2": "Tumble normal", "dot3": "Tumble high",
           "noheat": "Tumble no heat", "not": "Do not tumble"}
_IRON = {"any": "Iron", "dot1": "Iron 110 °C", "dot2": "Iron 150 °C", "dot3": "Iron 200 °C", "not": "Do not iron",
         "nosteam": "No steam"}
_PROF = {"any": "Dry clean", "A": "Dry clean A", "P": "Dry clean P", "F": "Dry clean F", "W": "Wet clean"}


def short(name: str) -> str:
    """A few words for a small tile under an icon, e.g. "Wash 40°C, mild", "Tumble low"."""
    if not name:
        return ""
    if canon(name) == OTHER:
        return "Not an icon"
    sp = spec(name) if canon(name) in BY_NAME else name
    cat, _, rest = sp.partition("_")
    parts = rest.split("_")
    bars = next((_BARS[p] for p in parts if p in _BARS), "")
    tail = f", {bars}" if bars else ""
    if cat == "wash":
        if rest == "not":
            return "Do not wash"
        if rest == "hand":
            return "Hand wash 40°C"
        if rest == "any":
            return "Machine wash"
        if parts[0].startswith("dot"):
            n = parts[0][3:]
            return f"Wash {n} dot{'s' if n != '1' else ''}"
        if parts[0].endswith("C"):
            n = parts[1][3:]
            return f"Wash {parts[0][:-1]}°C · {n} dot{'s' if n != '1' else ''}{tail}"
        return f"Wash {parts[0]}°C{tail}"
    if cat == "bleach":
        return {"any": "Any bleach", "nonchlorine": "Non-chlorine bleach", "not": "Do not bleach"}[rest]
    if cat == "tumble":
        return _TUMBLE.get(parts[0], "Tumble dry") + tail
    if cat == "dry":
        return _DRY.get(rest, "Dry")
    if cat == "iron":
        return _IRON.get(rest, "Iron")
    if cat == "prof":
        if rest == "dry_not":
            return "Do not dry clean"
        if rest == "wet_not":
            return "Do not wet clean"
        return _PROF.get(parts[0], "Dry clean") + tail
    return text(name)


def category_text(name: str) -> str:
    s = BY_NAME.get(canon(name))
    return CATEGORY_TEXT.get(s.category, "") if s else ""
