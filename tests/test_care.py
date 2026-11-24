"""Care symbol check (engine.care).

Unit tests need nothing; sample tests need the sample folders and the
trained model file (engine/care/model/care_icons.onnx).
"""

import unittest

import numpy as np

from engine.care import classifier, names
from engine.care.compare import ADDITIONAL, MATCHED, MISSING, WRONG, compare
from engine.care.extract import Icon, IconBlock, work_order_icons
from engine.care.preprocess import SIZE, normalise

from .samples import available, pair


def _fingerprint(name):
    """Fake fingerprint for unit tests: the same symbol always gives the same
    unit vector, different symbols give orthogonal ones (similarity 1 vs 0)."""
    e = np.zeros(len(names.NAMES), np.float32)
    e[names.NAMES.index(name)] = 1.0
    return e


def _icon(name, system="ISO", col=0, conf=1.0):
    return Icon(np.zeros((4, 4), np.uint8), system, 0, col, 0, (col * 10, 0, col * 10 + 8, 8),
                name=name, confidence=conf, embedding=_fingerprint(name))


def _block(*rows, systems=("ASTM", "ISO", "CHINA")):
    b = IconBlock(label="Set 1", source="image")
    for s, row in zip(systems, rows):
        b.rows.append([_icon(n, s, c) for c, n in enumerate(row)])
    return b


ISO = ["washing_normal_30", "bleaching_onlySome", "drying_tumble_lower_60", "ironing_plate_110", "professional_dry_not"]


class VocabularyTests(unittest.TestCase):
    def test_names_unique_and_described(self):
        self.assertEqual(len(names.NAMES), len(set(names.NAMES)))
        self.assertIn(names.OTHER, names.NAMES)
        self.assertEqual(sum(1 for s in names.SYMBOLS if s.ginetex), 38)  # GINETEX table = Kralicek 2019, Table IV

    def test_ginetex_codes_and_wording(self):
        self.assertEqual(names.text("drying_tumble_lower_60"), "Tumble drying possible, lower temperature 60 °C")
        self.assertTrue(names.BY_NAME["professional_dry_normal_P"].ginetex)
        self.assertFalse(names.BY_NAME["washing_normal_30C_1dot"].ginetex)   # US symbol, not in GINETEX

    def test_old_codes_still_resolve(self):
        self.assertEqual(names.canon("tumble_dot1"), "drying_tumble_lower_60")
        self.assertEqual(names.text("prof_dry_not"), "Do not dry clean")

    def test_font_map_names_exist(self):
        for name in classifier.FONT_MAP.values():
            self.assertIn(name, names.NAMES)


class PreprocessTests(unittest.TestCase):
    def test_paper_tone_and_ink_grey_do_not_matter(self):
        img = np.full((60, 80), 230, np.uint8)
        img[10:50, 20:24] = 90
        a = normalise(img)
        img2 = np.full((60, 80), 255, np.uint8)
        img2[10:50, 20:24] = 0
        b = normalise(img2)
        self.assertEqual(a.shape, (SIZE, SIZE))
        self.assertLess(np.abs(a - b).max(), 0.05)


class CompareTests(unittest.TestCase):
    def test_all_match(self):
        res = compare([_block(ISO, systems=("ISO",))], [_block(ISO, systems=("ISO",))])
        self.assertTrue(res.summary()["passed"])
        self.assertEqual(res.summary()[MATCHED], 5)

    def test_wrong_icon_is_found_at_its_position(self):
        lab = list(ISO)
        lab[2] = "drying_tumble_normal_80"
        res = compare([_block(ISO, systems=("ISO",))], [_block(lab, systems=("ISO",))])
        bad = [r for r in res.rows if r.status != MATCHED]
        self.assertEqual([(r.position, r.status, r.expected, r.found) for r in bad],
                         [(3, WRONG, "drying_tumble_lower_60", "drying_tumble_normal_80")])

    def test_missing_icon_keeps_rest_aligned(self):
        lab = ISO[:1] + ISO[2:]
        res = compare([_block(ISO, systems=("ISO",))], [_block(lab, systems=("ISO",))])
        self.assertEqual([(r.position, r.status) for r in res.rows if r.status != MATCHED], [(2, MISSING)])

    def test_extra_icon_is_additional(self):
        lab = ISO + ["ironing_not"]
        res = compare([_block(ISO, systems=("ISO",))], [_block(lab, systems=("ISO",))])
        self.assertEqual([(r.position, r.status) for r in res.rows if r.status != MATCHED], [(6, ADDITIONAL)])

    def test_rows_paired_by_system(self):
        wo = _block(["washing_normal_30C_1dot"] + ISO[1:], ISO, ISO)
        lab = _block(ISO, systems=("ISO",))  # label carries only the EU row
        res = compare([wo], [lab])
        s = res.summary()
        self.assertEqual(s[MATCHED], 5)
        self.assertEqual(s[MISSING], 10)

    def test_similarity_near_threshold_gets_note(self):
        from engine.care import verify
        t = verify.settings()["threshold"]
        wo, lab = _block(ISO, systems=("ISO",)), _block(ISO, systems=("ISO",))
        # artwork icon 2 tilted so its similarity to the work order icon is just above the threshold
        e = wo.rows[0][1].embedding
        other = np.roll(e, 1)
        lab.rows[0][1].embedding = (t + 0.01) * e + np.sqrt(1 - (t + 0.01) ** 2) * other
        res = compare([wo], [lab])
        self.assertEqual([(r.position, r.status, r.note) for r in res.rows if r.note], [(2, MATCHED, "check visually")])

    def test_decision_uses_icons_not_names(self):
        # same name but different fingerprints (the icons differ) -> WRONG
        wo, lab = _block(ISO, systems=("ISO",)), _block(ISO, systems=("ISO",))
        lab.rows[0][0].embedding = _fingerprint("washing_normal_40")
        res = compare([wo], [lab])
        self.assertEqual([(r.position, r.status) for r in res.rows if r.status != MATCHED], [(1, WRONG)])
        self.assertEqual(res.rows[0].similarity, 0.0)

    def test_no_label_icons_means_missing(self):
        res = compare([_block(ISO, systems=("ISO",))], [])
        self.assertEqual(res.summary()[MISSING], 5)
        self.assertFalse(res.summary()["passed"])


@unittest.skipUnless(available(), "sample folders not present")
class WorkOrderIconTests(unittest.TestCase):
    def test_three_system_grid(self):
        blocks = work_order_icons(pair("SW02184898W")[0])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].code, "MWC007")
        self.assertEqual([[i.system for i in r][0] for r in blocks[0].rows], ["ASTM", "ISO", "CHINA"])
        self.assertEqual([len(r) for r in blocks[0].rows], [5, 5, 5])

    def test_set_split_over_a_page_break(self):
        blocks = work_order_icons(pair("SW02191004W")[0])
        self.assertEqual([len(r) for r in blocks[0].rows], [5, 5, 5])

    def test_single_iso_row(self):
        blocks = work_order_icons(pair("SW02188265W")[0])
        self.assertEqual([(r[0].system, len(r)) for r in blocks[0].rows], [("ISO", 5)])


@unittest.skipUnless(available() and classifier.available(), "samples or care icon model not present")
class CareCheckSampleTests(unittest.TestCase):
    """Correct sample artworks must pass the care check."""

    def check(self, wo_number):
        from engine.care.check import run_care_check
        wo, art = pair(wo_number)
        return run_care_check(wo, art)

    def test_font_artwork_passes(self):
        s = self.check("SW02184898W").summary()
        self.assertTrue(s["passed"], s)
        self.assertEqual(s[MATCHED], 15)

    def test_drawn_artwork_passes_every_block(self):
        res = self.check("SW02182859W")
        s = res.summary()
        self.assertTrue(s["passed"], [(r.block, r.system, r.position, r.status, r.found) for r in res.rows
                                      if r.status != MATCHED])
        self.assertEqual(len(res.label_blocks), 7)  # one per size label


class PlacementTests(unittest.TestCase):
    """Care blocks are put on the label (size) whose area holds them."""

    def test_block_goes_to_the_label_it_sits_on(self):
        from types import SimpleNamespace as NS
        from verification.services import _place_care_blocks
        regions = [NS(bbox=(0, 0, 100, 100), size_key="S"), NS(bbox=(0, 120, 100, 220), size_key="M"),
                   NS(bbox=(200, 0, 260, 220), size_key=None)]
        blocks = [NS(label="Block 1", bbox=(10, 140, 60, 160)), NS(label="Block 2", bbox=(210, 50, 250, 70)),
                  NS(label="Block 3", bbox=(500, 500, 520, 510))]
        placed = _place_care_blocks(blocks, regions)
        self.assertEqual(placed["Block 1"][0], "M")
        self.assertEqual(placed["Block 2"][0], "")   # shared side
        self.assertEqual(placed["Block 3"][0], "")   # outside every label
        self.assertEqual(placed["Block 1"][1], [10.0, 140.0, 60.0, 160.0])
