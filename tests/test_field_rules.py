"""Label fields: admins choose which work order fields are compared with the label."""

import shutil
import tempfile
import unittest
from pathlib import Path

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from audit.models import AuditLog
from engine import fields as fieldrules
from engine.fields import FieldConfig, FieldSpec, default_config, format_errors, render_variants
from engine.matcher import match_instance
from engine.pipeline import OutputDirs, run_verification
from engine.types import LabelInstance, LabelRegion, Panel, Requirement, TextLine
from engine.wo_parser import parse_work_order
from verification.models import VerificationJob
from workorders.models import FieldRule
from workorders.services import current_config, record_seen

from .samples import available, pair, perfect_ocr
from .test_web import TMP_MEDIA, make_user


def config_with(**modes) -> FieldConfig:
    """Starting rules with some field ids (or block ids) set to another mode."""
    cfg = default_config()
    for spec in cfg.fields:
        if spec.field_id in modes:
            spec.mode = modes[spec.field_id]
    for block in list(cfg.blocks):
        if block in modes:
            cfg.blocks[block] = modes[block]
    return FieldConfig(fields=cfg.fields, blocks=cfg.blocks)


def instance(*lines):
    panel = Panel("Label", 0, (0, 0, 100, 100),
                  [TextLine(t, t, (0, i * 10, 100, i * 10 + 8), "text_layer") for i, t in enumerate(lines)])
    return LabelInstance("ALL", [LabelRegion((0, 0, 100, 100), 0, [panel])])


class FormatTests(SimpleTestCase):
    def test_render_variants_is_brace_safe(self):
        self.assertEqual(render_variants(["RN{v}", "RN# {v}"], "54867"), ["RN54867", "RN# 54867"])
        self.assertEqual(render_variants(["{v}"], "a {b} c"), ["a {b} c"])

    def test_format_errors(self):
        self.assertEqual(format_errors(["RN{v}"]), [])
        self.assertTrue(format_errors([]))
        self.assertTrue(format_errors(["RN"]))
        self.assertTrue(format_errors(["{v}{v}"]))

    def test_field_names_compare_loosely(self):
        self.assertEqual(fieldrules.norm_key("Country of  Origin:"), fieldrules.norm_key("country Of origin"))


@unittest.skipUnless(available(), "sample folders not present")
class ParserRuleTests(SimpleTestCase):
    def test_default_rules_check_the_same_fields_as_before(self):
        wo = parse_work_order(pair("SW02186811W")[0])
        self.assertEqual({r.field for r in wo.requirements},
                         {"rn", "ca", "factory_id", "vsd", "date_code", "factory_code", "additional",
                          "fibre_component", "fibre", "care_phrase"})
        self.assertEqual(wo.new_fields, [])

    def test_ignored_field_is_not_required(self):
        wo = parse_work_order(pair("SW02186811W")[0], config=config_with(rn=fieldrules.IGNORED))
        self.assertNotIn("rn", {r.field for r in wo.requirements})
        self.assertEqual(wo.unchecked.get("RN#"), "54867")

    def test_allowed_field_is_not_scored(self):
        wo = parse_work_order(pair("SW02186811W")[0], config=config_with(ca=fieldrules.ALLOWED))
        self.assertNotIn("ca", {r.field for r in wo.requirements})
        self.assertIn("CA67359", [a.expected for a in wo.allowed])

    def test_field_without_rule_is_new(self):
        cfg = default_config()
        cfg = FieldConfig(fields=[f for f in cfg.fields if f.wo_key != "Customer"], blocks=cfg.blocks)
        wo = parse_work_order(pair("SW02186811W")[0], config=cfg)
        self.assertIn("Customer", wo.new_fields)
        self.assertIn("Customer", wo.unchecked)

    def test_new_field_checked_once_an_admin_adds_it(self):
        cfg = default_config()
        cfg.fields.append(FieldSpec("customer", "customer", "Customer", fieldrules.REQUIRED, ["{v}"]))
        cfg = FieldConfig(fields=[f for f in cfg.fields if f.wo_key != "Customer"], blocks=cfg.blocks)
        wo = parse_work_order(pair("SW02186811W")[0], config=cfg)
        self.assertIn("customer", {r.field for r in wo.requirements})  # name matched without case
        self.assertNotIn("Customer", wo.new_fields)

    def test_size_section_can_be_ignored(self):
        wo = parse_work_order(pair("SW02185207W")[0], config=config_with(size=fieldrules.IGNORED))
        self.assertFalse([r for r in wo.requirements if r.size_key])
        self.assertEqual(len(wo.sizes), 5)  # sizes still tell the labels apart

    def test_brand_can_be_required(self):
        wo = parse_work_order(pair("SW02191273W")[0], config=config_with(brand=fieldrules.REQUIRED))
        self.assertIn("brand", {r.field for r in wo.requirements})
        self.assertFalse(wo.allowed)


class HintTests(SimpleTestCase):
    def test_additional_text_names_the_unchecked_field(self):
        req = Requirement("coo", "Country of Origin", "made in Italy", "made in Italy", ["made in Italy"])
        rows = match_instance(instance("made in Italy", "H1-261"), [req], [], {"ITL Factory Code": "H1-261"})
        extra = [r for r in rows if r.status == "ADDITIONAL"]
        self.assertEqual(len(extra), 1)
        self.assertIn("ITL Factory Code", extra[0].note)

    def test_plain_additional_text_has_no_hint(self):
        rows = match_instance(instance("BATCH #A7B89"), [], [], {"ITL Factory Code": "H1-261"})
        self.assertNotIn("work order field", rows[0].note)


@unittest.skipUnless(available(), "sample folders not present")
class PipelineRuleTests(SimpleTestCase):
    def test_ignoring_a_field_turns_its_label_text_into_explained_additional_text(self):
        out = Path(tempfile.mkdtemp(prefix="lv_rules_"))
        try:
            wo, art = pair("SW02186811W")
            with perfect_ocr() as ocr:
                o = run_verification(wo, art, OutputDirs(out / "p", out / "c", out / "o"), ocr=ocr, dpi=100,
                                     config=config_with(factory_code=fieldrules.IGNORED))
        finally:
            shutil.rmtree(out, ignore_errors=True)
        self.assertFalse([r for r in o.rows if r.field == "factory_code"])
        extra = [r for r in o.rows if r.status == "ADDITIONAL"]
        self.assertTrue(extra)
        self.assertTrue(all("ITL Factory Code" in r.note for r in extra))


class RuleStoreTests(TestCase):
    def test_seeded_rules_match_the_starting_rules(self):
        db = current_config()
        default = default_config()
        self.assertEqual({(f.wo_key, f.mode, tuple(f.formats)) for f in db.fields if f.mode == "REQUIRED"},
                         {(f.wo_key, f.mode, tuple(f.formats)) for f in default.fields if f.mode == "REQUIRED"})
        self.assertEqual(db.blocks, default.blocks)

    def test_record_seen_adds_unknown_fields_as_new(self):
        created = record_seen({"Style Name": "Lace bikini", "RN#": "54867", "Empty": ""}, "SW00000001A")
        self.assertEqual([r.wo_key for r in created], ["Style Name"])
        rule = FieldRule.objects.get(wo_key="Style Name")
        self.assertEqual((rule.mode, rule.first_seen_wo, rule.example_value), ("NEW", "SW00000001A", "Lace bikini"))
        self.assertEqual(FieldRule.objects.get(wo_key="RN#").example_value, "54867")
        self.assertFalse(FieldRule.objects.filter(wo_key="Empty").exists())
        self.assertTrue(AuditLog.objects.filter(action="field.discovered").exists())
        self.assertEqual(record_seen({"style name": "Other"}, "SW00000002A"), [])  # same field, other case


@override_settings(MEDIA_ROOT=TMP_MEDIA, OCR_SPACE_API_KEY="", RENDER_DPI=150, VERIFICATION_RUN_MODE="inline",
                   Q_CLUSTER={"name": "test", "sync": True, "orm": "default"})
class FieldRulePageTests(TestCase):
    def setUp(self):
        self.admin = make_user("f_admin", "ADMIN")
        self.verifier = make_user("f_verifier", "VERIFIER")

    def test_only_admins(self):
        rule = FieldRule.objects.get(wo_key="RN#")
        self.client.force_login(self.verifier)
        self.assertEqual(self.client.get(reverse("workorders:field_list")).status_code, 403)
        self.assertEqual(self.client.post(reverse("workorders:field_mode", args=[rule.pk]), {"mode": "IGNORED"}).status_code, 403)
        self.assertEqual(self.client.get(reverse("workorders:field_update", args=[rule.pk])).status_code, 403)
        self.assertEqual(FieldRule.objects.get(pk=rule.pk).mode, "REQUIRED")

    def test_list_shows_groups(self):
        self.client.force_login(self.admin)
        r = self.client.get(reverse("workorders:field_list"))
        self.assertContains(r, "Checked on the label")
        self.assertContains(r, "Shown as RN Number")
        self.assertNotContains(r, "New fields")  # nothing waiting

    def test_change_rule_from_the_list(self):
        rule = FieldRule.objects.get(wo_key="Season")
        self.client.force_login(self.admin)
        r = self.client.post(reverse("workorders:field_mode", args=[rule.pk]), {"mode": "REQUIRED"}, HTTP_HX_REQUEST="true")
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "is now in")
        rule.refresh_from_db()
        self.assertEqual((rule.mode, rule.updated_by), ("REQUIRED", self.admin))
        entry = AuditLog.objects.get(action="field.rule_changed")
        self.assertEqual((entry.before["mode"], entry.after["mode"]), ("IGNORED", "REQUIRED"))

    def test_new_is_not_a_choice(self):
        rule = FieldRule.objects.get(wo_key="Season")
        self.client.force_login(self.admin)
        self.client.post(reverse("workorders:field_mode", args=[rule.pk]), {"mode": "NEW"})
        self.assertEqual(FieldRule.objects.get(pk=rule.pk).mode, "IGNORED")

    def test_add_field_validates(self):
        self.client.force_login(self.admin)
        url = reverse("workorders:field_create")
        r = self.client.post(url, {"wo_key": "Style Name", "label": "Style", "mode": "REQUIRED", "formats_text": "STYLE"})
        self.assertContains(r, "exactly once")
        r = self.client.post(url, {"wo_key": "rn#", "label": "RN", "mode": "REQUIRED", "formats_text": "{v}"})
        self.assertContains(r, "already has a rule")
        r = self.client.post(url, {"wo_key": "Size/Age Breakdown", "label": "x", "mode": "REQUIRED", "formats_text": "{v}"})
        self.assertContains(r, "section of the work order")
        r = self.client.post(url, {"wo_key": "Style Name:", "label": "Style", "mode": "REQUIRED",
                                   "formats_text": "{v}\nSTYLE {v}\n{v}"})
        self.assertEqual(r.status_code, 302)
        rule = FieldRule.objects.get(wo_key="Style Name")
        self.assertEqual((rule.formats, rule.mode, rule.field_id), (["{v}", "STYLE {v}"], "REQUIRED", "style"))
        self.assertTrue(AuditLog.objects.filter(action="field.created").exists())

    def test_edit_section_keeps_its_name(self):
        rule = FieldRule.objects.get(block="brand")
        self.client.force_login(self.admin)
        r = self.client.post(reverse("workorders:field_update", args=[rule.pk]),
                             {"wo_key": "Hacked", "label": "Brand", "mode": "REQUIRED"})
        self.assertEqual(r.status_code, 302)
        rule.refresh_from_db()
        self.assertEqual((rule.wo_key, rule.mode), ("Brand", "REQUIRED"))
        self.assertEqual(current_config().blocks["brand"], "REQUIRED")

    @unittest.skipUnless(available(), "sample folders not present")
    def test_check_saves_its_rules_and_reports_new_fields(self):
        FieldRule.objects.filter(wo_key="Customer").delete()
        FieldRule.objects.filter(wo_key="ITL Factory Code").update(mode="IGNORED")
        wo, art = pair("SW02186811W")
        self.client.force_login(self.verifier)
        with self.captureOnCommitCallbacks(execute=True):
            self.client.post(reverse("verification:new"), {
                "work_order": SimpleUploadedFile(wo.name, wo.read_bytes(), "application/pdf"),
                "artwork": SimpleUploadedFile(art.name, art.read_bytes(), "application/pdf")})
        job = VerificationJob.objects.latest("id")
        self.assertEqual(job.status, "COMPLETED")
        self.assertIn("Customer", job.new_fields)
        snapshot = {f["wo_key"]: f["mode"] for f in job.field_rules["fields"]}
        self.assertEqual(snapshot["ITL Factory Code"], "IGNORED")
        self.assertFalse(job.results.filter(field="factory_code").exists())
        self.assertEqual(FieldRule.objects.get(wo_key="Customer").mode, "NEW")
        self.assertTrue(any("Customer" in w for w in job.warnings))
        # the admin sees a way to decide, the nav count and the rules used
        self.client.force_login(self.admin)
        r = self.client.get(job.get_absolute_url())
        self.assertContains(r, "Decide on the new field")
        self.assertContains(r, "Fields used for comparison")
        self.assertContains(r, 'class="nav-count"')
        r = self.client.get(reverse("workorders:field_list"))
        self.assertContains(r, "New fields")


class ResetDataTests(TestCase):
    def test_reset_keeps_users_and_rules_and_restores_the_audit_block(self):
        from django.core.management import call_command
        from django.db import DatabaseError, connection

        user = make_user("r_admin", "ADMIN")
        FieldRule.objects.filter(wo_key="RN#").update(example_value="54867", last_seen_wo="SW00000001A")
        AuditLog.objects.create(category="SYSTEM", action="test.entry")
        with override_settings(MEDIA_ROOT=Path(tempfile.mkdtemp(prefix="lv_reset_"))):
            call_command("reset_data", "--yes", stdout=open(__import__("os").devnull, "w"))
        self.assertTrue(type(user).objects.filter(pk=user.pk).exists())
        self.assertEqual(FieldRule.objects.count(), 66)
        rn = FieldRule.objects.get(wo_key="RN#")
        self.assertEqual((rn.mode, rn.example_value, rn.last_seen_wo), ("REQUIRED", "", ""))
        self.assertFalse(AuditLog.objects.exists())
        entry = AuditLog.objects.create(category="SYSTEM", action="after.reset")
        with self.assertRaises(DatabaseError):
            with connection.cursor() as cur:
                cur.execute("DELETE FROM audit_auditlog WHERE id = %s", [entry.pk])
