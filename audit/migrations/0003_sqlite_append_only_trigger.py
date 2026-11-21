"""SQLite triggers that make the audit table append-only at database level.

Even a raw SQL UPDATE/DELETE (or code that bypasses the model) is rejected.
The only column that may change is user_id: if a user account is ever
deleted, Django sets it to NULL, while the username snapshot stays.
"""

from django.db import migrations

PROTECTED = ("timestamp, username, category, action, message, object_type, object_id, object_repr, "
             "ip_address, user_agent, path, before, after, extra")

CREATE = [
    "DROP TRIGGER IF EXISTS audit_log_no_update",
    "DROP TRIGGER IF EXISTS audit_log_no_delete",
    f"""CREATE TRIGGER audit_log_no_update BEFORE UPDATE OF {PROTECTED} ON audit_auditlog
        BEGIN SELECT RAISE(ABORT, 'audit_auditlog is append-only (UPDATE blocked)'); END""",
    """CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_auditlog
        BEGIN SELECT RAISE(ABORT, 'audit_auditlog is append-only (DELETE blocked)'); END""",
]

DROP = ["DROP TRIGGER IF EXISTS audit_log_no_update", "DROP TRIGGER IF EXISTS audit_log_no_delete"]


def forwards(apps, schema_editor):
    if schema_editor.connection.vendor == "sqlite":
        for sql in CREATE:
            schema_editor.execute(sql)


def backwards(apps, schema_editor):
    if schema_editor.connection.vendor == "sqlite":
        for sql in DROP:
            schema_editor.execute(sql)


class Migration(migrations.Migration):
    dependencies = [("audit", "0002_append_only_trigger")]
    operations = [migrations.RunPython(forwards, backwards)]
