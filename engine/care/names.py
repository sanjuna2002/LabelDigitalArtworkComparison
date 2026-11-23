"""The care icon vocabulary: one name per distinct symbol.

Naming rule: <category>_<what the symbol shows>. A new name is made only
when the printed content differs (numbers, dots, bars, letters, lines,
cross-out). Drawing style (line weight, the shape of the tub or iron, a
cross that overshoots the circle) is not a different symbol: the US (ASTM),
EU (ISO 3758 / GINETEX) and Chinese (GB/T 8685) styles of one symbol share
a name. The US "30C + dot" wash symbol is a different drawing from the EU
"30", so it has its own name.

`paper` gives the matching transcription in Kralicek et al., ICDAR 2019,
"Care Label Recognition", Table IV (ISO 3758 symbols), where one exists.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Symbol:
    name: str
    category: str      # wash | bleach | dry | iron | professional | other
    text: str          # plain-English meaning shown in the app
    paper: str = ""    # Kralicek 2019 transcription


OTHER = "_other"       # not a care icon (letters, logos, marks): used to reject blobs

_S: list[Symbol] = []


def _add(name, category, text, paper=""):
    _S.append(Symbol(name, category, text, paper))


# --- washing (tub) -------------------------------------------------------
_add("wash_not", "wash", "Do not wash", "washing not")
_add("wash_hand", "wash", "Hand wash", "washing hand 40")
_add("wash_any", "wash", "Machine wash, normal (no temperature)")
_PAPER_WASH = {("30", ""): "washing normal 30", ("40", ""): "washing normal 40", ("60", ""): "washing normal 60",
               ("95", ""): "washing normal 95", ("30", "mild"): "washing mild 30", ("40", "mild"): "washing mild 40",
               ("60", "mild"): "washing mild 60", ("30", "verymild"): "washing veryMild 30",
               ("40", "verymild"): "washing veryMild 40"}
for t, procs in {"30": ("", "mild", "verymild"), "40": ("", "mild", "verymild"), "50": ("", "mild"),
                 "60": ("", "mild"), "70": ("",), "95": ("",)}.items():
    for p in procs:
        suffix = f"_{p}" if p else ""
        label = {"": "normal", "mild": "mild (1 bar)", "verymild": "very mild (2 bars)"}[p]
        _add(f"wash_{t}{suffix}", "wash", f"Machine wash {t}°C, {label}", _PAPER_WASH.get((t, p), ""))
# US style: temperature with C plus dots (1 dot = 30, 2 = 40, 3 = 50, 4 = 60)
for t, d in (("30", 1), ("40", 2), ("50", 3), ("60", 4)):
    for p in ("", "mild", "verymild"):
        suffix = f"_{p}" if p else ""
        label = {"": "normal", "mild": "permanent press (1 bar)", "verymild": "delicate (2 bars)"}[p]
        _add(f"wash_{t}C_dot{d}{suffix}", "wash", f"Machine wash {t}°C ({d} dot{'s' if d > 1 else ''}), {label}")
# US style: dots only
for d in (1, 2, 3, 4):
    _add(f"wash_dot{d}", "wash", f"Machine wash, {d} dot{'s' if d > 1 else ''} ({20 + 10 * d}°C)")

# --- bleaching (triangle) ------------------------------------------------
_add("bleach_any", "bleach", "Any bleach allowed", "bleaching any")
_add("bleach_nonchlorine", "bleach", "Non-chlorine bleach only", "bleaching onlySome")
_add("bleach_not", "bleach", "Do not bleach", "bleaching not")

# --- tumble drying (square + circle) -------------------------------------
_add("tumble_any", "dry", "Tumble dry, normal (any heat)")
_add("tumble_dot1", "dry", "Tumble dry, low heat (1 dot)", "drying tumble lower 60")
_add("tumble_dot2", "dry", "Tumble dry, normal heat (2 dots)", "drying tumble normal 80")
_add("tumble_dot3", "dry", "Tumble dry, high heat (3 dots)")
_add("tumble_noheat", "dry", "Tumble dry, no heat (filled circle)")
_add("tumble_not", "dry", "Do not tumble dry", "drying tumble not")
_add("tumble_any_mild", "dry", "Tumble dry, permanent press (1 bar)")
_add("tumble_any_verymild", "dry", "Tumble dry, delicate (2 bars)")
_add("tumble_dot1_mild", "dry", "Tumble dry, low heat, permanent press (1 dot, 1 bar)")
_add("tumble_dot2_mild", "dry", "Tumble dry, normal heat, permanent press (2 dots, 1 bar)")

# --- natural drying (square) ---------------------------------------------
_add("dry_line_curve", "dry", "Line dry (US: curve at top)")
_add("dry_drip_3lines", "dry", "Drip dry (US: 3 vertical lines)")
_add("dry_shade", "dry", "Dry in shade (US: corner lines only)")
_add("dry_line", "dry", "Line dry (1 vertical line)", "drying line")
_add("dry_line_drip", "dry", "Drip line dry (2 vertical lines)", "drying line drip")
_add("dry_flat", "dry", "Dry flat (1 horizontal line)", "drying flat")
_add("dry_flat_drip", "dry", "Drip flat dry (2 horizontal lines)", "drying flat drip")
_add("dry_line_shade", "dry", "Line dry in shade", "drying line shade")
_add("dry_line_drip_shade", "dry", "Drip line dry in shade", "drying line drip shade")
_add("dry_flat_shade", "dry", "Dry flat in shade", "drying flat shade")
_add("dry_flat_drip_shade", "dry", "Drip flat dry in shade", "drying flat drip shade")

# --- ironing (iron) ------------------------------------------------------
_add("iron_any", "iron", "Iron, any temperature")
_add("iron_dot1", "iron", "Iron, low (1 dot, 110°C)", "ironing plate 110")
_add("iron_dot2", "iron", "Iron, medium (2 dots, 150°C)", "ironing plate 150")
_add("iron_dot3", "iron", "Iron, high (3 dots, 200°C)", "ironing plate 200")
_add("iron_not", "iron", "Do not iron", "ironing not")
_add("iron_nosteam", "iron", "Iron without steam")

# --- professional care (circle) ------------------------------------------
_add("prof_any", "professional", "Dry clean (any solvent)")
_add("prof_A", "professional", "Dry clean, any solvent (A)")
_add("prof_P", "professional", "Dry clean, P solvent", "professional dry normal P")
_add("prof_P_mild", "professional", "Dry clean, P solvent, mild (1 bar)", "professional dry mild P")
_add("prof_F", "professional", "Dry clean, F solvent", "professional dry normal F")
_add("prof_F_mild", "professional", "Dry clean, F solvent, mild (1 bar)", "professional dry mild F")
_add("prof_W", "professional", "Professional wet clean", "professional wet normal W")
_add("prof_W_mild", "professional", "Professional wet clean, mild (1 bar)", "professional wet mild W")
_add("prof_W_verymild", "professional", "Professional wet clean, very mild (2 bars)", "professional wet veryMild W")
_add("prof_dry_not", "professional", "Do not dry clean", "professional dry not")
_add("prof_wet_not", "professional", "Do not wet clean", "professional wet not")

_add(OTHER, "other", "Not a care icon")

SYMBOLS: tuple[Symbol, ...] = tuple(_S)
NAMES: tuple[str, ...] = tuple(s.name for s in SYMBOLS)
BY_NAME = {s.name: s for s in SYMBOLS}
CATEGORY_ORDER = ("wash", "bleach", "dry", "iron", "professional")


def text(name: str) -> str:
    s = BY_NAME.get(name)
    return s.text if s else name
