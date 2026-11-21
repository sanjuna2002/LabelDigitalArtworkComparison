"""Unit tests for text cleaning and matching rules (no PDFs needed)."""

from unittest import TestCase

from engine.cleaning import join_layout_lines, normalize, normalize_line, ocr_confusion_hint
from engine.matcher import build_pattern, match_instance, summarize
from engine.types import LabelInstance, LabelRegion, Panel, Requirement, TextLine


def instance(*lines, panel="Side 1"):
    tl = [TextLine(text=normalize_line(t), raw=t, bbox=(0, i * 10, 100, i * 10 + 8), source="text_layer")
          for i, t in enumerate(lines)]
    region = LabelRegion(bbox=(0, 0, 100, 100), page=0, panels=[Panel(name=panel, number=1, bbox=(0, 0, 100, 100), lines=tl)])
    return LabelInstance(key="ALL", regions=[region])


def req(value, field="f", variants=None, raw=None):
    return Requirement(field=field, label=field, raw=raw or value, expected=value, variants=variants or [value])


class CleaningTests(TestCase):
    def test_removes_invisible_characters_and_collapses_spaces(self):
        self.assertEqual(normalize_line("M/​170/72A​  "), "M/170/72A")
        self.assertEqual(normalize_line("77%    recycled"), "77% recycled")

    def test_nfc_normalisation(self):
        self.assertEqual(normalize_line("fabriqué"), "fabriqué")

    def test_layout_join_rules(self):
        self.assertEqual(join_layout_lines(["made in", "Sri Lanka/", "fabriqué au"]), "made in Sri Lanka/fabriqué au")
        self.assertEqual(join_layout_lines(["斯里兰", "卡制造"]), "斯里兰卡制造")

    def test_keeps_line_breaks_in_multiline_text(self):
        self.assertEqual(normalize("a  b\r\n\r\nc"), "a b\nc")

    def test_no_case_folding_or_correction(self):
        self.assertEqual(normalize_line("Made In Sri LANKA"), "Made In Sri LANKA")

    def test_kangxi_radicals_become_ordinary_characters(self):
        # the job-card work order stores 里/面 as Kangxi radical code points
        self.assertEqual(normalize_line("斯⾥兰卡制造 ⾯料"), "斯里兰卡制造 面料")

    def test_ocr_markdown_and_symbol_descriptions_removed(self):
        from engine.cleaning import clean_ocr_text
        self.assertEqual(clean_ocr_text("### bikini/bikini"), "bikini/bikini")
        self.assertEqual(clean_ocr_text("**RN# 54867**"), "RN# 54867")
        self.assertEqual(clean_ocr_text("[Washing symbols]"), "")
        self.assertEqual(clean_ocr_text("30C 30 triangle circle iron"), "")
        self.assertEqual(clean_ocr_text("12% polyester/ ![Washing 30C]"), "12% polyester/")
        self.assertEqual(clean_ocr_text("turn inside out/do not iron"), "turn inside out/do not iron")

    def test_ocr_confusion_hint(self):
        self.assertIn("OCR", ocr_confusion_hint("RN54867", "RN54B67"))
        self.assertEqual(ocr_confusion_hint("RN54867", "RN99999"), "")


class PatternTests(TestCase):
    def test_line_break_may_replace_space_or_nothing(self):
        p = build_pattern("made in Sri Lanka/fabriqué")
        self.assertTrue(p.search("made in\nSri Lanka/\nfabriqué"))
        self.assertTrue(p.search("made in Sri Lanka/fabriqué"))

    def test_spaces_inside_a_line_are_strict(self):
        p = build_pattern("77% recycled")
        self.assertIsNone(p.search("77%recycled"))
        self.assertIsNone(p.search("77%  recycled"))


class MatchTests(TestCase):
    def test_exact_match(self):
        rows = match_instance(instance("made in", "Sri Lanka/", "斯里兰卡制造"), [req("made in Sri Lanka/斯里兰卡制造")], [])
        self.assertEqual([r.status for r in rows], ["MATCHED"])

    def test_wrong_when_close(self):
        rows = match_instance(instance("SIZE:L"), [req("SIZE:M")], [])
        self.assertEqual(rows[0].status, "WRONG")
        self.assertEqual(rows[0].found, "SIZE:L")

    def test_missing_when_absent(self):
        rows = match_instance(instance("RN54867"), [req("YEAR:2025")], [])
        statuses = sorted(r.status for r in rows)
        self.assertEqual(statuses, ["ADDITIONAL", "MISSING"])

    def test_additional_text(self):
        rows = match_instance(instance("100% ORGANIC COTTON", "BATCH #A7B89"), [req("100% ORGANIC COTTON")], [])
        self.assertEqual([r.status for r in rows], ["MATCHED", "ADDITIONAL"])
        self.assertEqual(rows[1].found, "BATCH #A7B89")

    def test_case_difference_is_wrong(self):
        rows = match_instance(instance("Made in Portugal"), [req("made in Portugal")], [])
        self.assertEqual(rows[0].status, "WRONG")

    def test_prefix_variants_accepted(self):
        r = req("RN54867", field="rn", raw="54867", variants=["RN54867", "RN# 54867"])
        self.assertEqual(match_instance(instance("RN# 54867"), [r], [])[0].status, "MATCHED")

    def test_unaccepted_prefix_is_wrong_not_missing(self):
        r = req("CA67359", field="ca", raw="67359", variants=["CA67359", "CA# 67359"])
        rows = match_instance(instance("CA # 67359"), [r], [])
        self.assertEqual(rows[0].status, "WRONG")
        self.assertEqual(rows[0].found, "CA # 67359")
        self.assertEqual(len(rows), 1)  # the prefix is not reported again as ADDITIONAL

    def test_value_glued_to_longer_token_is_not_a_match(self):
        rows = match_instance(instance("XM/170/72A"), [req("M/170/72A")], [])
        self.assertNotEqual(rows[0].status, "MATCHED")

    def test_text_flowing_around_a_short_item(self):
        # factory code printed between two halves of a care phrase
        reqs = [req("H1-261", field="code"), req("turn inside out/do not iron on decoration", field="care")]
        rows = match_instance(instance("turn inside out/do not iron", "H1-261", "on decoration"), reqs, [])
        self.assertTrue(all(r.status == "MATCHED" for r in rows), [(r.status, r.found) for r in rows])

    def test_spacing_only_difference(self):
        def ocr_instance(text):
            inst = instance(text)
            for l in inst.regions[0].panels[0].lines:
                l.source = "ocr"
            return inst
        # OCR text: spacing cannot be measured -> matched with a note
        row = match_instance(ocr_instance("57%cotton/coton"), [req("57% cotton/coton")], [])[0]
        self.assertEqual(row.status, "MATCHED")
        self.assertIn("spacing", row.note)
        # PDF text layer: spacing is exact -> wrong
        row = match_instance(instance("57%cotton/coton"), [req("57% cotton/coton")], [])[0]
        self.assertEqual(row.status, "WRONG")
        self.assertEqual(row.note, "Spacing differs.")

    def test_score_excludes_allowed_rows(self):
        brand = Requirement(field="brand", label="Brand", raw="PINK", expected="PINK", variants=["PINK"])
        rows = match_instance(instance("PINK", "M/170/72A"), [req("M/170/72A")], [brand])
        s = summarize(rows)
        self.assertEqual((s["total"], s["matched"], s["score"]), (1, 1, 100.0))


class SimilarityTests(TestCase):
    def test_scores(self):
        from engine.similarity import band, scores
        s = scores("57% cotton/coton", "57% cotton/coton", "text_layer")
        self.assertEqual(s["char_similarity"], 100.0)
        self.assertIsNone(s["cer"])  # CER only for OCR text
        s = scores("RN54867", "RN54B67", "ocr")
        self.assertAlmostEqual(s["char_similarity"], 85.7, places=1)
        self.assertAlmostEqual(s["cer"], 14.3, places=1)
        self.assertEqual(band(100.0)[0], "exact")
        self.assertEqual(band(95.0)[0], "close")
        self.assertEqual(band(80.0)[0], "different")
        self.assertEqual(band(10.0)[0], "absent")

    def test_meaning_does_not_count(self):
        from engine.similarity import char_similarity
        # one swapped digit pair is a real difference, not "nearly the same"
        self.assertLess(char_similarity("57% cotton", "75% cotton"), 90)

    def test_word_overlap_and_additional_rows(self):
        from engine.similarity import scores, token_jaccard
        self.assertEqual(token_jaccard("body/corps/cuerpo", "cuerpo/body/corps"), 100.0)
        self.assertEqual(scores("", "PINK", "ocr"), {"char_similarity": None, "token_jaccard": None, "cer": None})
