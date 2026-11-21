"""Run every sample work order + artwork pair and print the results.

    python manage.py verify_samples                 # engine only, nothing saved
    python manage.py verify_samples --save --user demo_verifier   # also create jobs in the database
    python manage.py verify_samples --only SW02184704W --details

Pairs are found by work order number: "<side> Side/Artwork/<WO>*.pdf" with
"<side> Side/Work Order*/<WO>*.pdf".
"""

import glob
import os
import tempfile
from pathlib import Path

from django.conf import settings
from django.core.files import File
from django.core.management.base import BaseCommand, CommandError

from engine.pipeline import OutputDirs, PairMismatchError, run_verification


def find_pairs(root: Path):
    pairs = []
    for art in sorted(glob.glob(str(root / "*" / "Artwork" / "*.pdf"))):
        wo_number = Path(art).name[:11]
        side_dir = Path(art).parent.parent
        matches = sorted(glob.glob(str(side_dir / "Work Order*" / f"{wo_number}*.pdf")))
        if matches:
            pairs.append((wo_number, side_dir.name, Path(matches[0]), Path(art)))
    return pairs


class Command(BaseCommand):
    help = "Verify all sample pairs in the 'Single Side' and 'Double Side' folders"

    def add_arguments(self, parser):
        parser.add_argument("--root", default=str(settings.BASE_DIR), help="Folder holding the sample folders")
        parser.add_argument("--only", nargs="*", help="Work order numbers to run")
        parser.add_argument("--details", action="store_true", help="Print every non-matched row")
        parser.add_argument("--save", action="store_true", help="Create verification jobs in the database")
        parser.add_argument("--user", default="", help="Username that owns saved jobs (with --save)")

    def handle(self, *args, **opts):
        pairs = find_pairs(Path(opts["root"]))
        if opts["only"]:
            pairs = [p for p in pairs if p[0] in opts["only"]]
        if not pairs:
            raise CommandError("No sample pairs found.")

        if opts["save"]:
            return self._save(pairs, opts["user"])

        from verification.services import ocr_client
        ocr = ocr_client()
        from workorders.services import current_config
        config = current_config()  # the Label fields rules from the database
        out = Path(tempfile.mkdtemp(prefix="labelcheck_samples_"))
        self.stdout.write(f"OCR: {'OCR.space' if ocr else 'not configured (outlined text will not be read)'}")
        self.stdout.write(f"{'Work order':13} {'Folder':12} {'Type':7} {'Score':>7} {'M':>4} {'W':>4} {'Mi':>4} {'A':>4}  Notes")
        for wo_number, folder, wo_pdf, art_pdf in pairs:
            dirs = OutputDirs(out / wo_number / "p", out / wo_number / "c", out / wo_number / "o")
            try:
                o = run_verification(wo_pdf, art_pdf, dirs, ocr=ocr, dpi=settings.RENDER_DPI, config=config)
            except PairMismatchError as exc:
                self.stdout.write(self.style.ERROR(f"{wo_number:13} {folder:12} PAIR MISMATCH: {exc}"))
                continue
            s = o.summary
            note = "; ".join(w[:70] for w in o.warnings[:2])
            unread = any(r.text_source in ("none", "partial") for r in o.artwork.regions)
            score = "OCR?" if unread else f"{s['score']}%"
            style = self.style.WARNING if unread else (
                self.style.SUCCESS if s["score"] >= 100 else (self.style.WARNING if s["score"] >= 80 else self.style.ERROR))
            self.stdout.write(style(f"{wo_number:13} {folder:12} {o.label_type:7} {score:>7} "
                                    f"{s['matched']:>4} {s['wrong']:>4} {s['missing']:>4} {s['additional']:>4}  {note}"))
            if opts["details"]:
                for r in o.rows:
                    if r.status != "MATCHED":
                        self.stdout.write(f"    {r.status:10} [{r.instance_key[:18]}] {r.label}: "
                                          f"expected={r.expected[:60]!r} found={r.found[:60]!r} {r.panel}")
        self.stdout.write(f"Crops and previews written to {out}")

    def _save(self, pairs, username):
        from accounts.models import User
        from verification.services import create_job

        user = User.objects.filter(username=username).first() if username else \
            User.objects.filter(role__in=["ADMIN", "VERIFIER"], is_active=True).first()
        if not user:
            raise CommandError("No user to own the jobs. Pass --user or run create_demo_users first.")
        from django.db import transaction
        settings.VERIFICATION_RUN_MODE = "inline"  # finish each job before printing its result
        for wo_number, folder, wo_pdf, art_pdf in pairs:
            with open(wo_pdf, "rb") as w, open(art_pdf, "rb") as a, transaction.atomic():
                job = create_job(user, File(w, name=wo_pdf.name), File(a, name=art_pdf.name))
            job.refresh_from_db()
            self.stdout.write(f"{wo_number}: {job.reference} {job.status} {job.score}")
