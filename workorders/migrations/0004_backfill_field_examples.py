"""Fill example values and "last seen" from the work orders already checked.

Only existing rules are updated; fields without a rule are left for the next
check to report as new (with an audit entry).
"""

import re

from django.db import migrations


def _norm(key):
    return re.sub(r"\s+", " ", key.replace(":", " ")).strip().casefold()


def backfill(apps, schema_editor):
    FieldRule = apps.get_model("workorders", "FieldRule")
    WorkOrder = apps.get_model("workorders", "WorkOrder")
    rules = {r.key_norm: r for r in FieldRule.objects.filter(block="")}
    touched = {}
    for wo in WorkOrder.objects.select_related("job").order_by("job__created_at"):
        for key, value in (wo.fields or {}).items():
            value = (value or "").strip()
            rule = rules.get(_norm(key))
            if not value or rule is None:
                continue
            rule.example_value = value[:500]
            rule.last_seen_wo = wo.wo_number
            rule.last_seen_at = wo.job.completed_at or wo.job.created_at
            rule.first_seen_wo = rule.first_seen_wo or wo.wo_number
            touched[rule.pk] = rule
    FieldRule.objects.bulk_update(list(touched.values()),
                                  ["example_value", "last_seen_wo", "last_seen_at", "first_seen_wo"])


class Migration(migrations.Migration):
    dependencies = [("workorders", "0003_seed_field_rules"), ("verification", "0005_verificationjob_field_rules_and_more")]
    operations = [migrations.RunPython(backfill, migrations.RunPython.noop)]
