"""Ground truth for the real ITL icons cut from the sample work orders and artworks.

Work order and care-font icons: the true name follows from the care set code
(MWC001 / MWC003 / MWC007 / MWW001), the row's symbol system and the
column - checked by eye on the contact sheets. Drawn label icons are
labelled by hand in care_v5/data/real/drawn_labels.csv.
"""
import csv
import re
from pathlib import Path

from engine.care.names import canon

ISO_30 = ["washing_normal_30", "bleaching_onlySome", "drying_tumble_lower_60", "ironing_plate_110", "professional_dry_not"]
ASTM_30 = ["washing_normal_30C_1dot", "bleaching_onlySome", "drying_tumble_lower_60", "ironing_plate_110",
           "professional_dry_not"]
CODE_GT = {
    "MWC003": {"ASTM": ASTM_30, "ISO": ISO_30, "CHINA": ISO_30},
    "MWC007": {"ASTM": ASTM_30, "ISO": ISO_30, "CHINA": ISO_30},
    "MWW001": {"ASTM": ["washing_normal_40C_2dot"] + ASTM_30[1:], "ISO": ["washing_normal_40"] + ISO_30[1:],
               "CHINA": ["washing_normal_40"] + ISO_30[1:]},
    "MWC001": {"ASTM": ["washing_normal_30C_1dot", "bleaching_onlySome", "drying_line_US", "ironing_plate_110",
                        "professional_dry_not"],
               "ISO": ["washing_normal_30", "bleaching_onlySome", "drying_line", "ironing_plate_110", "professional_dry_not"],
               "CHINA": ["washing_normal_30", "bleaching_onlySome", "drying_line", "ironing_plate_110",
                         "professional_dry_not"]},
}
# care set code of each sample work order (from the work order PDFs)
WO_CODE = {"SW02182859W": "MWC003", "SW02184898W": "MWC007", "SW02185459W": "MWC003", "SW02186811W": "MWC007",
           "SW02187580W": "MWC007", "SW02188265W": "MWC007", "SW02188294W": "MWC007", "SW02191004W": "MWC007",
           "SW02191172W": "MWC001", "SW02132230W": "MWW001", "SW02185435W": "MWC007"}

ROOT = Path(__file__).parent / "data" / "real"
PAT = re.compile(r"(SW\d+W)_[sb]\d+_r(\d+)_c(\d+)_([A-Z]+)")


def items(kind: str):
    """(path, true name) for real icons of one kind: wo | art_font | art_drawn."""
    if kind == "art_drawn":
        f = ROOT / "drawn_labels.csv"
        if not f.exists():
            return []
        with open(f, newline="") as fh:
            # labels written before the GINETEX renaming use the old codes
            return [(ROOT / "art_drawn" / r["file"], canon(r["name"])) for r in csv.DictReader(fh) if r["name"]]
    out = []
    for p in sorted((ROOT / kind).glob("*.png")):
        m = PAT.match(p.stem)
        wo, col, system = m.group(1), int(m.group(3)), m.group(4)
        out.append((p, CODE_GT[WO_CODE[wo]][system][col]))
    return out
