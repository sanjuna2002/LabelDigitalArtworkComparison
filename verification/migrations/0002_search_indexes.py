"""PostgreSQL trigram indexes so partial searches ("1847" -> SW02184704W) stay fast.

Skipped on other databases.
"""

from django.db import migrations

CREATE = """
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE INDEX IF NOT EXISTS vj_wo_number_trgm ON verification_verificationjob USING gin (wo_number gin_trgm_ops);
CREATE INDEX IF NOT EXISTS vj_po_number_trgm ON verification_verificationjob USING gin (po_number gin_trgm_ops);
CREATE INDEX IF NOT EXISTS vj_customer_trgm ON verification_verificationjob USING gin (customer gin_trgm_ops);
"""

DROP = """
DROP INDEX IF EXISTS vj_wo_number_trgm;
DROP INDEX IF EXISTS vj_po_number_trgm;
DROP INDEX IF EXISTS vj_customer_trgm;
"""


def forwards(apps, schema_editor):
    if schema_editor.connection.vendor == "postgresql":
        schema_editor.execute(CREATE)


def backwards(apps, schema_editor):
    if schema_editor.connection.vendor == "postgresql":
        schema_editor.execute(DROP)


class Migration(migrations.Migration):
    dependencies = [("verification", "0001_initial")]
    operations = [migrations.RunPython(forwards, backwards)]
