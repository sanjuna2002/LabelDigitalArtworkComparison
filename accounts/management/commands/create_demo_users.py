"""Create one demo user per role with generated passwords.

    python manage.py create_demo_users

Passwords are written to demo_users.txt in the project root (git-ignored),
never printed. Users are created with must_change_password=False so they can
be used straight away for testing; change or delete them before go-live.
"""

import secrets
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from accounts.models import User
from audit.services import Category, log

DEMO = [("demo_admin", "ADMIN"), ("demo_verifier", "VERIFIER"), ("demo_viewer", "VIEWER")]


class Command(BaseCommand):
    help = "Create demo users (admin, verifier, viewer) and write their passwords to demo_users.txt"

    def handle(self, *args, **opts):
        lines = ["# Demo users for local testing. Delete before go-live.", ""]
        for username, role in DEMO:
            password = secrets.token_urlsafe(12)
            user, created = User.objects.get_or_create(
                username=username, defaults={"email": f"{username}@example.test", "role": role})
            user.role = role
            user.is_active = True
            user.must_change_password = False
            user.set_password(password)
            user.save()
            log(Category.USER, "user.created" if created else "user.password_reset", obj=user, user=None,
                message="Demo user created by management command")
            lines.append(f"{username}  ({role.lower()})  {password}")
        path = Path(settings.BASE_DIR) / "demo_users.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.stdout.write(self.style.SUCCESS(f"Created {len(DEMO)} demo users. Passwords are in {path.name}."))
