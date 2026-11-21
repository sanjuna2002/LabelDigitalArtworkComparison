from django.conf import settings
from django.db import models


class AuditLogQuerySet(models.QuerySet):
    def update(self, **kwargs):
        raise PermissionError("Audit log entries are append-only.")

    def delete(self):
        raise PermissionError("Audit log entries are append-only.")


class AuditLog(models.Model):
    """One immutable record of something that happened in the system.

    Rows can only be inserted. Updates/deletes are blocked here and, on
    PostgreSQL, by a database trigger (see migration 0002).
    """

    class Category(models.TextChoices):
        AUTH = "AUTH", "Authentication"
        USER = "USER", "User management"
        JOB = "JOB", "Verification job"
        DOCUMENT = "DOCUMENT", "Document"
        OCR = "OCR", "OCR"
        RESULT = "RESULT", "Results"
        REVIEW = "REVIEW", "Review"
        SEARCH = "SEARCH", "Search"
        EXPORT = "EXPORT", "Export"
        FIELDS = "FIELDS", "Label fields"
        SYSTEM = "SYSTEM", "System"

    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name="audit_entries"
    )
    username = models.CharField(max_length=150, blank=True, help_text="Snapshot, kept if the user is renamed.")
    category = models.CharField(max_length=16, choices=Category.choices, db_index=True)
    action = models.CharField(max_length=64, db_index=True)
    message = models.TextField(blank=True)
    object_type = models.CharField(max_length=64, blank=True)
    object_id = models.CharField(max_length=64, blank=True, db_index=True)
    object_repr = models.CharField(max_length=255, blank=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    user_agent = models.CharField(max_length=255, blank=True)
    path = models.CharField(max_length=255, blank=True)
    before = models.JSONField(null=True, blank=True)
    after = models.JSONField(null=True, blank=True)
    extra = models.JSONField(null=True, blank=True)

    objects = AuditLogQuerySet.as_manager()

    class Meta:
        ordering = ["-timestamp", "-id"]
        indexes = [models.Index(fields=["object_type", "object_id"])]

    def __str__(self):
        return f"{self.timestamp:%Y-%m-%d %H:%M:%S} {self.username or '-'} {self.action}"

    def save(self, *args, **kwargs):
        if self.pk is not None:
            raise PermissionError("Audit log entries are append-only.")
        super().save(*args, **kwargs)

    def delete(self, *args, **kwargs):
        raise PermissionError("Audit log entries are append-only.")
