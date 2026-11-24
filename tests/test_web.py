"""Web app tests: users and roles, audit log, upload -> result, history search."""

import shutil
import tempfile
import unittest
from contextlib import ExitStack
from datetime import timedelta
from unittest import mock

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from accounts.models import User
from audit.models import AuditLog
from verification.models import MatchResult, VerificationJob

from .samples import available, pair, perfect_ocr

TMP_MEDIA = tempfile.mkdtemp(prefix="labelcheck_test_media_")


def make_user(username, role, password="Correct-Horse-42!"):
    u = User.objects.create_user(username=username, email=f"{username}@example.test", password=password, role=role)
    u.must_change_password = False
    u.save()
    return u


@override_settings(MEDIA_ROOT=TMP_MEDIA, OCR_SPACE_API_KEY="", RENDER_DPI=150, VERIFICATION_RUN_MODE="inline",
                   Q_CLUSTER={"name": "test", "sync": True, "orm": "default"})
class WebTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TMP_MEDIA, ignore_errors=True)

    def setUp(self):
        self.admin = make_user("t_admin", "ADMIN")
        self.verifier = make_user("t_verifier", "VERIFIER")
        self.viewer = make_user("t_viewer", "VIEWER")

    # --- authentication -------------------------------------------------
    def test_login_required(self):
        r = self.client.get(reverse("reports:dashboard"))
        self.assertEqual(r.status_code, 302)
        self.assertIn(reverse("accounts:login"), r["Location"])

    def test_login_is_audited(self):
        self.client.post(reverse("accounts:login"), {"username": "t_viewer", "password": "Correct-Horse-42!"})
        self.assertTrue(AuditLog.objects.filter(action="auth.login", username="t_viewer").exists())

    def test_lockout_after_failed_logins(self):
        for _ in range(5):
            self.client.post(reverse("accounts:login"), {"username": "t_viewer", "password": "wrong"})
        self.viewer.refresh_from_db()
        self.assertTrue(self.viewer.is_locked)
        r = self.client.post(reverse("accounts:login"), {"username": "t_viewer", "password": "Correct-Horse-42!"})
        self.assertContains(r, "locked")
        self.assertTrue(AuditLog.objects.filter(action="auth.login_failed").exists())

    def test_temporary_password_forces_change(self):
        self.viewer.must_change_password = True
        self.viewer.save()
        self.client.force_login(self.viewer)
        r = self.client.get(reverse("reports:history"))
        self.assertRedirects(r, reverse("accounts:password_change"))

    # --- roles ----------------------------------------------------------
    def test_viewer_cannot_upload_or_manage_users(self):
        self.client.force_login(self.viewer)
        self.assertEqual(self.client.get(reverse("verification:new")).status_code, 403)
        self.assertEqual(self.client.get(reverse("accounts:user_list")).status_code, 403)
        self.assertEqual(self.client.get(reverse("audit:log_list")).status_code, 403)
        self.assertEqual(self.client.get(reverse("reports:history")).status_code, 200)

    def test_admin_creates_user_and_change_is_audited(self):
        self.client.force_login(self.admin)
        r = self.client.post(reverse("accounts:user_create"), {
            "username": "newbie", "first_name": "New", "last_name": "User", "email": "newbie@example.test",
            "department": "QA", "role": "VERIFIER"})
        u = User.objects.get(username="newbie")
        self.assertRedirects(r, reverse("accounts:user_temp_password", args=[u.pk]), fetch_redirect_response=False)
        self.assertTrue(u.must_change_password)
        self.assertTrue(AuditLog.objects.filter(action="user.created", object_id=str(u.pk)).exists())
        # the generated password is shown once, works, and is not shown again
        password = self.client.get(r.url).context["password"]
        self.assertTrue(u.check_password(password))
        self.assertIsNone(self.client.get(r.url).context["password"])

    def test_admin_resets_password_with_generated_one(self):
        self.viewer.locked_until = timezone.now() + timedelta(minutes=5)
        self.viewer.save()
        self.client.force_login(self.admin)
        r = self.client.post(reverse("accounts:user_password_reset", args=[self.viewer.pk]))
        self.assertRedirects(r, reverse("accounts:user_temp_password", args=[self.viewer.pk]), fetch_redirect_response=False)
        password = self.client.get(r.url).context["password"]
        self.viewer.refresh_from_db()
        self.assertTrue(self.viewer.check_password(password))
        self.assertFalse(self.viewer.check_password("Correct-Horse-42!"))
        self.assertTrue(self.viewer.must_change_password)
        self.assertFalse(self.viewer.is_locked)
        self.assertTrue(AuditLog.objects.filter(action="user.password_reset", object_id=str(self.viewer.pk)).exists())

    def test_generated_passwords_pass_validators(self):
        from django.contrib.auth.password_validation import validate_password
        from accounts.passwords import generate_temporary_password
        for _ in range(50):
            validate_password(generate_temporary_password())

    def test_admin_cannot_demote_self(self):
        self.client.force_login(self.admin)
        r = self.client.post(reverse("accounts:user_update", args=[self.admin.pk]), {
            "first_name": "", "last_name": "", "email": self.admin.email, "department": "", "role": "VIEWER",
            "is_active": "on"})
        self.assertEqual(r.status_code, 200)
        self.admin.refresh_from_db()
        self.assertEqual(self.admin.role, "ADMIN")

    # --- audit log is append-only ------------------------------------------
    def test_audit_entries_cannot_change(self):
        entry = AuditLog.objects.create(category="SYSTEM", action="test")
        entry.message = "edited"
        with self.assertRaises(PermissionError):
            entry.save()
        with self.assertRaises(PermissionError):
            entry.delete()
        with self.assertRaises(PermissionError):
            AuditLog.objects.all().delete()

    # --- upload -> result -------------------------------------------------
    def _upload(self, wo_number, artwork_number=None, ocr=True):
        """Upload a sample pair. With `ocr`, OCR reads the labels perfectly (tests.samples.perfect_ocr)."""
        wo, _ = pair(wo_number)
        _, art = pair(artwork_number or wo_number)
        self.client.force_login(self.verifier)
        with ExitStack() as stack:
            if ocr:
                stack.enter_context(perfect_ocr(patch_service=True))
            stack.enter_context(self.captureOnCommitCallbacks(execute=True))
            r = self.client.post(reverse("verification:new"), {
                "work_order": SimpleUploadedFile(wo.name, wo.read_bytes(), "application/pdf"),
                "artwork": SimpleUploadedFile(art.name, art.read_bytes(), "application/pdf")})
        self.assertEqual(r.status_code, 302)
        return VerificationJob.objects.latest("id")

    @unittest.skipUnless(available(), "sample folders not present")
    def test_upload_runs_and_shows_results(self):
        job = self._upload("SW02186811W")
        self.assertEqual(job.status, "COMPLETED", job.error_message)
        self.assertEqual(job.score, 100.0)
        self.assertEqual(job.wo_number, "SW02186811W")
        self.assertTrue(job.work_order_doc.file.name.startswith("workorders/SW02186811W/"))
        self.assertTrue(job.artwork_doc.file.name.startswith("artworks/SW02186811W/"))
        r = self.client.get(reverse("verification:result", args=[job.pk]))
        self.assertContains(r, "Compliance analysis")
        self.assertContains(r, "100% match score")
        actions = set(AuditLog.objects.values_list("action", flat=True))
        self.assertTrue({"document.uploaded", "job.created", "job.started", "job.completed", "result.viewed"} <= actions)

    @unittest.skipUnless(available(), "sample folders not present")
    def test_result_page_shows_care_symbols(self):
        from engine.care import classifier
        from verification.models import CareIconResult
        if not classifier.available():
            self.skipTest("care icon model not present")
        job = self._upload("SW02184898W")
        self.assertTrue(job.care_summary.get("passed"), job.care_summary)
        self.assertEqual(CareIconResult.objects.filter(job=job, status="MATCHED").count(), 15)
        r = self.client.get(reverse("verification:result", args=[job.pk]))
        self.assertContains(r, "Care symbols")
        self.assertContains(r, "All 15 match")
        self.assertContains(r, "ASTM D5489")
        self.assertNotContains(r, "US (ASTM)")
        # comparison table: names on both sides, how each label icon was read
        self.assertContains(r, "Tumble drying possible, lower temperature 60 °C")
        self.assertContains(r, "sure")                   # every icon is named by the model
        self.assertNotContains(r, "Read from the care font")
        # one view only: the comparison table (the side-by-side view was removed)
        self.assertNotContains(r, "Side by side")
        self.assertContains(r, "Model similarity")
        self.assertContains(r, "SSIM")
        self.assertContains(r, "Pixel corr.")
        self.assertContains(r, "What do these numbers mean?")
        self.assertContains(r, 'id="care-metrics-sheet"')
        from verification.models import CareIconResult as C
        row = C.objects.filter(job=job).first()
        self.assertIsNotNone(row.ssim)
        self.assertIsNotNone(row.pixel_correlation)
        # the care card follows the size chips; this block is on a side shared by every size
        self.assertContains(r, 'data-care-size="__all"')
        self.assertContains(r, 'data-care-size="XS/XP/ECH/165/84A"')
        self.assertContains(r, "shared by every size")

    @unittest.skipUnless(available(), "sample folders not present")
    @mock.patch("engine.rules.OCR_IGNORE_SPACING", False)  # so the CA spacing is WRONG
    def test_results_have_extracted_tab_scores_and_no_label_type(self):
        job = self._upload("SW02184898W")
        r = self.client.get(reverse("verification:result", args=[job.pk]))
        self.assertContains(r, "Extracted data")
        self.assertContains(r, "Work order text vs label text")
        self.assertNotContains(r, "All text read from the label")
        self.assertContains(r, "How scores work")
        self.assertContains(r, "All sizes")
        self.assertNotContains(r, "Double-side label")
        row = MatchResult.objects.filter(job=job, status="WRONG").first()
        self.assertIsNotNone(row.char_similarity)
        self.assertLess(row.char_similarity, 100)
        self.assertEqual(MatchResult.objects.filter(job=job, status="MATCHED", char_similarity=100.0).count(),
                         MatchResult.objects.filter(job=job, status="MATCHED", is_informational=False).count())
        h = self.client.get(reverse("reports:history"))
        self.assertNotContains(h, "Double side")

    @unittest.skipUnless(available(), "sample folders not present")
    def test_progress_page_lists_steps(self):
        job = self._upload("SW02186811W")
        from verification.views import progress_stages
        stages = progress_stages(job)
        self.assertEqual(len(stages), 6)
        self.assertTrue(all(s["state"] == "done" for s in stages))
        VerificationJob.objects.filter(pk=job.pk).update(status="PROCESSING", progress=40,
                                                          progress_step="Reading label 3 of 8 with OCR")
        job.refresh_from_db()
        states = [s["state"] for s in progress_stages(job)]
        self.assertEqual(states, ["done", "done", "done", "active", "todo", "todo"])
        r = self.client.get(reverse("verification:progress", args=[job.pk]), HTTP_HX_REQUEST="true")
        self.assertContains(r, "Reading label 3 of 8 with OCR")
        self.assertContains(r, "40%")

    @unittest.skipUnless(available(), "sample folders not present")
    def test_mismatched_pair_fails_with_message(self):
        job = self._upload("SW02184704W", artwork_number="SW02186811W")
        self.assertEqual(job.status, "FAILED")
        self.assertIn("SW02186811W", job.error_message)
        self.assertTrue(AuditLog.objects.filter(action="job.pair_mismatch").exists())

    @unittest.skipUnless(available(), "sample folders not present")
    def test_no_artwork_has_a_score_without_ocr(self):
        # outlined artwork and an artwork with a PDF text layer alike
        for wo in ("SW02191273W", "SW02186811W"):
            with self.subTest(wo=wo):
                job = self._upload(wo, ocr=False)
                self.assertTrue(job.ocr_pending)
                self.assertIsNone(job.score)

    @unittest.skipUnless(available(), "sample folders not present")
    @mock.patch("engine.rules.OCR_IGNORE_SPACING", False)  # so the CA spacing is WRONG
    def test_history_search_review_and_export(self):
        job = self._upload("SW02184898W")
        r = self.client.get(reverse("reports:history"), {"q": "1848"})
        self.assertContains(r, "SW02184898W")
        r = self.client.get(reverse("reports:history"), {"q": "nothing-like-this"})
        self.assertNotContains(r, "SW02184898W")
        row = MatchResult.objects.filter(job=job, status="WRONG").first()
        r = self.client.post(reverse("verification:review", args=[row.pk]),
                             {"decision": "CONFIRMED", "reason": "CA spacing differs"})
        self.assertEqual(row.reviews.count(), 1)
        r = self.client.get(reverse("reports:job_export", args=[job.pk]))
        self.assertEqual(r.status_code, 200)
        self.assertTrue(AuditLog.objects.filter(action="result.exported").exists())
        self.assertTrue(AuditLog.objects.filter(action="history.searched").exists())

    def test_non_pdf_upload_rejected(self):
        self.client.force_login(self.verifier)
        r = self.client.post(reverse("verification:new"), {
            "work_order": SimpleUploadedFile("a.pdf", b"not a pdf", "application/pdf"),
            "artwork": SimpleUploadedFile("b.txt", b"hello", "text/plain")})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(VerificationJob.objects.count(), 0)

    # --- no internet: OCR is online, so a check must not start ---------------
    def _post_pair(self):
        return self.client.post(reverse("verification:new"), {
            "work_order": SimpleUploadedFile("wo.pdf", b"%PDF-1.4 wo", "application/pdf"),
            "artwork": SimpleUploadedFile("art.pdf", b"%PDF-1.4 art", "application/pdf")})

    @override_settings(OCR_SPACE_API_KEY="test-key")
    @mock.patch("verification.connectivity.ocr_reachable", return_value=False)
    def test_offline_upload_is_refused_with_message(self, _reachable):
        self.client.force_login(self.verifier)
        # the guard runs before anything is stored, so the PDFs are never opened
        with mock.patch("verification.forms.validate_upload"), mock.patch("verification.views.create_job") as create:
            r = self._post_pair()
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "No internet connection")
        create.assert_not_called()
        self.assertEqual(VerificationJob.objects.count(), 0)
        self.assertTrue(AuditLog.objects.filter(action="ocr.offline").exists())

    @override_settings(OCR_SPACE_API_KEY="test-key")
    @mock.patch("verification.connectivity.ocr_reachable", return_value=True)
    def test_online_upload_goes_ahead(self, _reachable):
        self.client.force_login(self.verifier)
        with mock.patch("verification.forms.validate_upload"), mock.patch("verification.views.create_job") as create:
            create.return_value = mock.Mock(pk=1)
            r = self._post_pair()
        self.assertEqual(r.status_code, 302)
        create.assert_called_once()

    @override_settings(OCR_SPACE_API_KEY="test-key")
    def test_connectivity_endpoint(self):
        self.client.force_login(self.verifier)
        url = reverse("verification:connectivity")
        with mock.patch("verification.connectivity.ocr_reachable", return_value=False):
            data = self.client.get(url).json()
        self.assertFalse(data["online"])
        self.assertIn("No internet connection", data["message"])
        with mock.patch("verification.connectivity.ocr_reachable", return_value=True):
            self.assertEqual(self.client.get(url).json(), {"online": True, "message": ""})

    def test_connectivity_not_needed_without_ocr_key(self):
        self.client.force_login(self.verifier)
        with mock.patch("verification.connectivity.ocr_reachable", return_value=False) as reach:
            self.assertTrue(self.client.get(reverse("verification:connectivity")).json()["online"])
        reach.assert_not_called()

    def test_connectivity_requires_verifier(self):
        self.client.force_login(self.viewer)
        r = self.client.get(reverse("verification:connectivity"))
        self.assertNotEqual(r.status_code, 200)

    def test_media_requires_login(self):
        r = self.client.get("/media/previews/x.png")
        self.assertEqual(r.status_code, 302)
