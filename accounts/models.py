from datetime import timedelta

from django.conf import settings
from django.contrib.auth.models import AbstractUser
from django.db import models
from django.utils import timezone


class User(AbstractUser):
    """System user. Login is by username; email must be unique."""

    class Role(models.TextChoices):
        ADMIN = "ADMIN", "Admin"
        VERIFIER = "VERIFIER", "Verifier"
        VIEWER = "VIEWER", "Viewer"

    email = models.EmailField(unique=True)
    role = models.CharField(max_length=16, choices=Role.choices, default=Role.VIEWER)
    department = models.CharField(max_length=100, blank=True)
    must_change_password = models.BooleanField(default=True)
    failed_login_count = models.PositiveSmallIntegerField(default=0)
    locked_until = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["username"]

    def __str__(self):
        return self.get_full_name() or self.username

    # --- role helpers ---
    @property
    def is_admin_role(self):
        return self.role == self.Role.ADMIN

    @property
    def can_verify(self):
        return self.role in (self.Role.ADMIN, self.Role.VERIFIER)

    # --- lockout ---
    @property
    def is_locked(self):
        return bool(self.locked_until and self.locked_until > timezone.now())

    def register_failed_login(self):
        self.failed_login_count += 1
        if self.failed_login_count >= settings.MAX_FAILED_LOGINS:
            self.locked_until = timezone.now() + timedelta(minutes=settings.LOCKOUT_MINUTES)
            self.failed_login_count = 0
        self.save(update_fields=["failed_login_count", "locked_until"])

    def reset_failed_logins(self):
        if self.failed_login_count or self.locked_until:
            self.failed_login_count = 0
            self.locked_until = None
            self.save(update_fields=["failed_login_count", "locked_until"])

    def save(self, *args, **kwargs):
        # The Admin role is the full administrator: Django admin access with every
        # permission. Other roles never get Django-admin access.
        # (A superuser created with `createsuperuser` becomes role Admin.)
        if self.is_superuser and self._state.adding:
            self.role = self.Role.ADMIN
        is_admin = self.role == self.Role.ADMIN
        self.is_staff = is_admin
        self.is_superuser = is_admin
        super().save(*args, **kwargs)
