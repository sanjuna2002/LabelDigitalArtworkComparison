import hashlib
import re
import uuid
from pathlib import Path

from django.conf import settings
from django.db import models
from django.utils.text import get_valid_filename

WO_RE = re.compile(r"SW\d{8}[A-Z]")


def upload_path(instance: "Document", filename: str) -> str:
    """storage/workorders/<WO>/<uuid>_<name>.pdf  or  storage/artworks/<WO>/..."""
    folder = "workorders" if instance.kind == Document.Kind.WORK_ORDER else "artworks"
    wo = instance.wo_hint or "unassigned"
    safe = get_valid_filename(Path(filename).name)
    return f"{folder}/{wo}/{uuid.uuid4().hex[:8]}_{safe}"


class Document(models.Model):
    """An uploaded PDF. Files are never overwritten; the SHA-256 proves which file was checked."""

    class Kind(models.TextChoices):
        WORK_ORDER = "WORK_ORDER", "Work order"
        ARTWORK = "ARTWORK", "Artwork"

    kind = models.CharField(max_length=16, choices=Kind.choices)
    file = models.FileField(upload_to=upload_path, max_length=255)
    original_name = models.CharField(max_length=255)
    sha256 = models.CharField(max_length=64, db_index=True)
    size_bytes = models.PositiveIntegerField()
    page_count = models.PositiveSmallIntegerField(default=0)
    wo_hint = models.CharField(max_length=16, blank=True, help_text="Work order number read at upload time.")
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="documents")
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return f"{self.get_kind_display()}: {self.original_name}"

    @property
    def path(self) -> Path:
        return Path(self.file.path)

    @staticmethod
    def hash_file(django_file) -> str:
        h = hashlib.sha256()
        for chunk in django_file.chunks():
            h.update(chunk)
        django_file.seek(0)
        return h.hexdigest()
