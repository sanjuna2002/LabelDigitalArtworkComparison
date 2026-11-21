"""Label field rules: database <-> engine.fields.FieldConfig."""

from django.db import IntegrityError, transaction
from django.utils import timezone

from audit.services import Category, log
from engine import fields as fieldrules
from engine.fields import FieldConfig, FieldSpec

from .models import FieldRule

RULE_FIELDS = ["wo_key", "label", "mode", "formats"]


def current_config() -> FieldConfig:
    """The rules the next check runs with. Falls back to the starting rules if the table is empty."""
    rules = list(FieldRule.objects.all())
    if not rules:
        return fieldrules.default_config()
    specs, blocks = [], {}
    for r in rules:
        if r.block:
            blocks[r.block] = r.mode if r.mode != FieldRule.Mode.NEW else fieldrules.IGNORED
        else:
            specs.append(FieldSpec(wo_key=r.wo_key, field_id=r.field_id, label=r.label, mode=r.mode,
                                   formats=list(r.formats or ["{v}"])))
    return FieldConfig(fields=specs, blocks=blocks)


def record_seen(fields: dict[str, str], wo_number: str, user=None) -> list[FieldRule]:
    """Note which fields a work order had: update examples, and add unknown fields as NEW.

    Only fields with a value are recorded (empty headings are layout, not data).
    Returns the rules created.
    """
    now = timezone.now()
    by_norm = {r.key_norm: r for r in FieldRule.objects.filter(block="")}
    created, touched = [], []
    for key, value in fields.items():
        value = (value or "").strip()
        if not value or fieldrules.is_block_key(key):
            continue
        norm = fieldrules.norm_key(key)
        rule = by_norm.get(norm)
        if rule is None:
            try:
                with transaction.atomic():
                    rule = FieldRule.objects.create(
                        wo_key=key, field_id=fieldrules.slug(key), label=key, mode=FieldRule.Mode.NEW,
                        formats=["{v}"], example_value=value[:500], first_seen_wo=wo_number,
                        last_seen_wo=wo_number, last_seen_at=now)
            except IntegrityError:  # created by a check running at the same time
                continue
            by_norm[norm] = rule
            created.append(rule)
            log(Category.FIELDS, "field.discovered", obj=rule, user=user,
                message=f"New work order field “{key}” found in {wo_number}",
                after={"wo_key": key, "example": value[:200], "work_order": wo_number})
            continue
        rule.example_value, rule.last_seen_wo, rule.last_seen_at = value[:500], wo_number, now
        if not rule.first_seen_wo:
            rule.first_seen_wo = wo_number
        touched.append(rule)
    if touched:
        FieldRule.objects.bulk_update(touched, ["example_value", "last_seen_wo", "last_seen_at", "first_seen_wo"])
    return created


def snapshot(rule: FieldRule) -> dict:
    return {f: getattr(rule, f) for f in RULE_FIELDS}
