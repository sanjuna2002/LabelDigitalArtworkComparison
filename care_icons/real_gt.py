"""Ground truth for the real icons cut from the samples (step B).

Work order and care-font icons: the true name follows from the care set code
(MWC001 / MWC003 / MWC007 / MWW001), the row's symbol system and the
column - checked by eye on the contact sheets. Drawn label icons are
labelled in data/real/drawn_labels.csv (see label_drawn.py).
"""
import csv
import re
from pathlib import Path

ISO_30 = ["wash_30", "bleach_nonchlorine", "tumble_dot1", "iron_dot1", "prof_dry_not"]
ASTM_30 = ["wash_30C_dot1", "bleach_nonchlorine", "tumble_dot1", "iron_dot1", "prof_dry_not"]
CODE_GT = {
    "MWC003": {"ASTM": ASTM_30, "ISO": ISO_30, "CHINA": ISO_30},
    "MWC007": {"ASTM": ASTM_30, "ISO": ISO_30, "CHINA": ISO_30},
    "MWW001": {"ASTM": ["wash_40C_dot2"] + ASTM_30[1:], "ISO": ["wash_40"] + ISO_30[1:], "CHINA": ["wash_40"] + ISO_30[1:]},
    "MWC001": {"ASTM": ["wash_30C_dot1", "bleach_nonchlorine", "dry_line_curve", "iron_dot1", "prof_dry_not"],
               "ISO": ["wash_30", "bleach_nonchlorine", "dry_line", "iron_dot1", "prof_dry_not"],
               "CHINA": ["wash_30", "bleach_nonchlorine", "dry_line", "iron_dot1", "prof_dry_not"]},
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
            return [(ROOT / "art_drawn" / r["file"], r["name"]) for r in csv.DictReader(fh) if r["name"]]
    out = []
    for p in sorted((ROOT / kind).glob("*.png")):
        m = PAT.match(p.stem)
        wo, col, system = m.group(1), int(m.group(3)), m.group(4)
        out.append((p, CODE_GT[WO_CODE[wo]][system][col]))
    return out
