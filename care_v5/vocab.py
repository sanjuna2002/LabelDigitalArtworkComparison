"""The v5 vocabulary: every symbol that has a named reference icon.

v5 is trained only on synthetic drawings made from reference icons, so a
symbol is in the vocabulary only when a reference exists:

* the 38 symbols of the GINETEX care symbol table (ISO 3758; China's
  GB/T 8685 uses the same symbols, so they also cover the Chinese row), and
* the US (ASTM D5489) symbols found in the ITL work orders and artworks that
  GINETEX does not have: wash 30 °C with 1 dot, wash 40 °C with 2 dots and
  the US line-dry square.

Names and wording come from engine/care/names.py (GINETEX wording; Kralicek
et al. 2019 naming), so the app shows them the same way as before.
"""
from engine.care.names import BY_NAME, NAMES, OTHER

ITL_EXTRA = ("washing_normal_30C_1dot", "washing_normal_40C_2dot", "drying_line_US")

# GINETEX table order (rows of page 15 of the GINETEX booklet, left to right)
GINETEX_ORDER = {
    "wash": ["washing_normal_95", "washing_normal_60", "washing_mild_60", "washing_normal_40", "washing_mild_40",
             "washing_veryMild_40", "washing_normal_30", "washing_mild_30", "washing_veryMild_30", "washing_hand_40",
             "washing_not"],
    "bleach": ["bleaching_any", "bleaching_onlySome", "bleaching_not"],
    "dry": ["drying_tumble_normal_80", "drying_tumble_lower_60", "drying_tumble_not", "drying_line",
            "drying_line_drip", "drying_flat", "drying_flat_drip", "drying_line_shade", "drying_line_drip_shade",
            "drying_flat_shade", "drying_flat_drip_shade"],
    "iron": ["ironing_plate_200", "ironing_plate_150", "ironing_plate_110", "ironing_not"],
    "professional": ["professional_dry_normal_P", "professional_dry_mild_P", "professional_dry_normal_F",
                     "professional_dry_mild_F", "professional_dry_not", "professional_wet_normal_W",
                     "professional_wet_mild_W", "professional_wet_veryMild_W", "professional_wet_not"],
}

_KEEP = {n for row in GINETEX_ORDER.values() for n in row} | set(ITL_EXTRA)
# model output order: the order of engine/care/names.py, then "_other" last
CLASSES: tuple[str, ...] = tuple(n for n in NAMES if n in _KEEP) + (OTHER,)
ICONS = CLASSES[:-1]

assert len(ICONS) == 41 and all(BY_NAME[n].ginetex for row in GINETEX_ORDER.values() for n in row)


def category(name: str) -> str:
    return BY_NAME[name].category
