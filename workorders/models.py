from django.conf import settings
from django.db import models


class WorkOrder(models.Model):
    """The parsed work order for one verification job."""

    job = models.OneToOneField("verification.VerificationJob", on_delete=models.CASCADE, related_name="work_order")
    wo_number = models.CharField(max_length=16, db_index=True)
    brand = models.CharField(max_length=100, blank=True)
    customer = models.CharField(max_length=255, blank=True)
    po_number = models.CharField(max_length=64, blank=True, db_index=True)
    product_code = models.CharField(max_length=100, blank=True, db_index=True)
    product_description = models.CharField(max_length=255, blank=True)
    product_type = models.CharField(max_length=100, blank=True)
    season = models.CharField(max_length=50, blank=True)
    care_code = models.CharField(max_length=50, blank=True)
    sizes = models.JSONField(default=list, help_text="[{size, quantity, extras}]")
    fields = models.JSONField(default=dict, help_text="Every field/value read from the work order.")
    warnings = models.JSONField(default=list)

    def __str__(self):
        return self.wo_number


class Requirement(models.Model):
    """One piece of text the work order says must be on the label."""

    work_order = models.ForeignKey(WorkOrder, on_delete=models.CASCADE, related_name="requirements")
    field = models.CharField(max_length=50)
    label = models.CharField(max_length=100)
    raw_value = models.TextField(help_text="As printed in the work order.")
    expected_value = models.TextField(help_text="After text cleaning; what must appear on the label.")
    variants = models.JSONField(default=list, help_text="Accepted renderings, e.g. RN54867 / RN# 54867.")
    size_key = models.CharField(max_length=120, blank=True, help_text="Blank = applies to every label.")
    is_allowed_only = models.BooleanField(default=False, help_text="Allowed on the label but not required (brand).")
    order = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["order"]

    def __str__(self):
        return f"{self.label}: {self.expected_value[:40]}"


class FieldRule(models.Model):
    """What happens to one work order field: checked on the label, allowed, ignored, or new.

    Edited by admins on the Label fields page. The engine receives these rules
    as an engine.fields.FieldConfig (see workorders.services.current_config).
    """

    class Mode(models.TextChoices):
        REQUIRED = "REQUIRED", "Check"
        ALLOWED = "ALLOWED", "Allow"
        IGNORED = "IGNORED", "Ignore"
        NEW = "NEW", "New"

    class Block(models.TextChoices):
        NONE = "", "Simple field"
        FIBRE = "fibre", "Fibre content"
        CARE = "care", "Care phrases"
        SIZE = "size", "Size table"
        BRAND = "brand", "Brand"

    wo_key = models.CharField("Work order field", max_length=200,
                              help_text="The field name exactly as printed in the work order, without the colon.")
    key_norm = models.CharField(max_length=200, unique=True, editable=False)
    block = models.CharField(max_length=10, choices=Block.choices, blank=True, default="")
    field_id = models.SlugField(max_length=60, help_text="Short key stored on result rows.")
    label = models.CharField("Shown as", max_length=100, help_text="Name used on the results page.")
    mode = models.CharField(max_length=10, choices=Mode.choices, default=Mode.NEW, db_index=True)
    formats = models.JSONField(default=list, blank=True,
                               help_text="Accepted ways of printing the value on the label; {v} is the work order value.")
    order = models.PositiveIntegerField(default=1000)
    example_value = models.TextField(blank=True, help_text="Value from the last work order this field was seen in.")
    first_seen_wo = models.CharField(max_length=16, blank=True)
    last_seen_wo = models.CharField(max_length=16, blank=True)
    last_seen_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    updated_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name="+")

    class Meta:
        ordering = ["order", "label"]

    def __str__(self):
        return f"{self.wo_key} ({self.get_mode_display()})"

    @staticmethod
    def normalise(key: str, block: str = "") -> str:
        from engine.fields import norm_key
        return f"__block__{block}" if block else norm_key(key)

    def save(self, *args, **kwargs):
        self.key_norm = self.normalise(self.wo_key, self.block)
        super().save(*args, **kwargs)

    @property
    def is_block(self) -> bool:
        return bool(self.block)

    @property
    def mode_choices(self):
        """Modes an admin can pick (NEW is set by the system only)."""
        return [(v, l) for v, l in self.Mode.choices if v != self.Mode.NEW]

    @property
    def format_parts(self) -> list[tuple[str, str]]:
        """Each format split around {v}, to show the value as a placeholder: [("RN# ", "")]."""
        return [tuple(f.split("{v}", 1)) if "{v}" in f else (f, "") for f in (self.formats or ["{v}"])]

    @property
    def example_variants(self) -> list[str]:
        from engine.fields import render_variants
        if self.is_block or not self.example_value:
            return []
        return render_variants(self.formats, self.example_value)
