"""Start fresh: delete all verification data, keep user accounts and the Label fields rules.

    python manage.py reset_data            # asks for confirmation
    python manage.py reset_data --yes      # no question

Deleted: verification jobs and results, review notes, parsed work orders and
artworks, uploaded documents, background task history, the audit log, and the
files under storage/ (uploads, previews, crops, OCR responses, OCR cache).

Kept: user accounts and the Label fields rules (their example values from the
deleted work orders are cleared, so the rules read as new).

Back up db.sqlite3 and storage/ first if you may want the old data back.
"""

import shutil
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

# Folders under storage/ that hold files made by checks (".gitkeep" files are kept).
STORAGE_DIRS = ["workorders", "artworks", "previews", "crops", "ocr_responses", "ocr_cache", "exports"]


class Command(BaseCommand):
    help = "Delete all verification data and the audit log; keep users and Label fields rules"

    def add_arguments(self, parser):
        parser.add_argument("--yes", action="store_true", help="Do not ask for confirmation")

    def handle(self, *args, **opts):
        if not opts["yes"]:
            answer = input("Delete ALL verifications, uploaded files, the OCR cache and the audit log? "
                           "Users and Label fields rules are kept. Type 'yes': ")
            if answer.strip().lower() != "yes":
                raise CommandError("Cancelled. Nothing was deleted.")

        from artworks.models import Artwork
        from audit.models import AuditLog
        from documents.models import Document
        from verification.models import VerificationJob
        from workorders.models import FieldRule

        with transaction.atomic():
            jobs = VerificationJob.objects.count()
            VerificationJob.objects.update(parent=None)
            VerificationJob.objects.all().delete()  # cascades: results, reviews, work orders, artworks
            Artwork.objects.all().delete()
            docs = Document.objects.count()
            Document.objects.all().delete()
            try:
                from django_q.models import OrmQ, Task
                Task.objects.all().delete()
                OrmQ.objects.all().delete()
            except ImportError:  # pragma: no cover
                pass
            FieldRule.objects.update(example_value="", first_seen_wo="", last_seen_wo="", last_seen_at=None)
            audit = AuditLog.objects.count()
            self._clear_audit_log()

        removed = self._clear_storage()
        self.stdout.write(self.style.SUCCESS(
            f"Deleted {jobs} verification(s), {docs} document(s), {audit} audit entr{'y' if audit == 1 else 'ies'} "
            f"and {removed} stored file(s). Kept users and {FieldRule.objects.count()} Label fields rules."))

    def _clear_audit_log(self):
        """The audit table is append-only (database triggers); lift the block only for this delete."""
        import importlib

        if connection.vendor != "sqlite":
            raise CommandError("reset_data clears the audit log on SQLite only.")
        triggers = importlib.import_module("audit.migrations.0003_sqlite_append_only_trigger")
        with connection.cursor() as cur:
            for sql in triggers.DROP:
                cur.execute(sql)
            cur.execute("DELETE FROM audit_auditlog")
            for sql in triggers.CREATE:  # the block is back before the transaction ends
                cur.execute(sql)

    def _clear_storage(self) -> int:
        root = settings.MEDIA_ROOT
        removed = 0
        for name in STORAGE_DIRS:
            folder = Path(root) / name
            if not folder.is_dir():
                continue
            for child in folder.iterdir():
                if child.name == ".gitkeep":
                    continue
                if child.is_dir():
                    removed += sum(1 for p in child.rglob("*") if p.is_file())
                    shutil.rmtree(child)
                else:
                    child.unlink()
                    removed += 1
        return removed
