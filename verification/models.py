from django.conf import settings
from django.db import models
from django.urls import reverse


class VerificationJob(models.Model):
    """One check of an artwork against its work order. Read-only once finished."""

    class Status(models.TextChoices):
        QUEUED = "QUEUED", "Queued"
        PROCESSING = "PROCESSING", "Processing"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"

    reference = models.CharField(max_length=20, unique=True, editable=False)
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.QUEUED, db_index=True)
    progress = models.PositiveSmallIntegerField(default=0)
    progress_step = models.CharField(max_length=80, blank=True)

    work_order_doc = models.ForeignKey("documents.Document", on_delete=models.PROTECT, related_name="+")
    artwork_doc = models.ForeignKey("documents.Document", on_delete=models.PROTECT, related_name="+")

    # denormalised for fast search/listing
    wo_number = models.CharField(max_length=16, blank=True, db_index=True)
    customer = models.CharField(max_length=255, blank=True)
    brand = models.CharField(max_length=100, blank=True)
    po_number = models.CharField(max_length=64, blank=True, db_index=True)
    product_code = models.CharField(max_length=100, blank=True)
    label_type = models.CharField(max_length=8, blank=True)

    score = models.FloatField(null=True, blank=True)
    matched_count = models.PositiveIntegerField(default=0)
    wrong_count = models.PositiveIntegerField(default=0)
    missing_count = models.PositiveIntegerField(default=0)
    additional_count = models.PositiveIntegerField(default=0)
    total_count = models.PositiveIntegerField(default=0)
    used_ocr = models.BooleanField(default=False)
    ocr_pending = models.BooleanField(
        default=False, help_text="Some label text is outlined and could not be read (no OCR key); no score is given.")
    warnings = models.JSONField(default=list)
    error_message = models.TextField(blank=True)
    field_rules = models.JSONField(
        default=dict, blank=True, help_text="Copy of the label field rules this check ran with (engine.fields.FieldConfig).")
    new_fields = models.JSONField(
        default=list, blank=True, help_text="Work order fields with a value that no admin had classified yet.")
    care_summary = models.JSONField(
        default=dict, blank=True,
        help_text="Care symbol check: counts per status, 'passed', or 'skipped' with the reason (engine.care).")

    version = models.PositiveSmallIntegerField(default=1)
    parent = models.ForeignKey("self", null=True, blank=True, on_delete=models.SET_NULL, related_name="reruns")

    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="jobs")
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        permissions = [("run_verification", "Can run verifications")]

    def __str__(self):
        return f"{self.reference} {self.wo_number}".strip()

    def save(self, *args, **kwargs):
        if not self.reference:
            super().save(*args, **kwargs)
            self.reference = f"VJ-{self.pk:06d}"
            kwargs.pop("force_insert", None)
            return super().save(update_fields=["reference"])
        return super().save(*args, **kwargs)

    def get_absolute_url(self):
        return reverse("verification:result", args=[self.pk])

    @property
    def is_finished(self):
        return self.status in (self.Status.COMPLETED, self.Status.FAILED)

    @property
    def storage_slug(self):
        return f"{self.wo_number or 'unassigned'}/job_{self.pk}"

    @property
    def score_band(self):
        if self.score is None:
            return "none"
        if self.score >= 100:
            return "pass"
        return "warn" if self.score >= 80 else "fail"


class MatchResult(models.Model):
    class Status(models.TextChoices):
        MATCHED = "MATCHED", "Matched"
        WRONG = "WRONG", "Wrong"
        MISSING = "MISSING", "Missing"
        ADDITIONAL = "ADDITIONAL", "Additional"

    job = models.ForeignKey(VerificationJob, on_delete=models.CASCADE, related_name="results")
    instance_key = models.CharField(max_length=120, help_text="Size of the label, or ALL.")
    field = models.CharField(max_length=50)
    label = models.CharField(max_length=100)
    status = models.CharField(max_length=12, choices=Status.choices, db_index=True)
    expected = models.TextField(blank=True)
    found = models.TextField(blank=True)
    side = models.CharField(max_length=40, blank=True)
    bbox = models.JSONField(null=True, blank=True, help_text="[x0, y0, x1, y1] in PDF points")
    similarity = models.FloatField(null=True, blank=True, help_text="Fuzzy-search score used to decide WRONG.")
    # Similarity measurements (engine/similarity.py); also features for the planned ML step.
    char_similarity = models.FloatField(null=True, blank=True, help_text="Normalised Levenshtein similarity, %.")
    token_jaccard = models.FloatField(null=True, blank=True, help_text="Word overlap (Jaccard), %.")
    cer = models.FloatField(null=True, blank=True, help_text="Character error rate, % (OCR rows only).")
    source = models.CharField(max_length=16, blank=True)
    note = models.TextField(blank=True)
    is_informational = models.BooleanField(default=False, help_text="Allowed text (brand); not scored.")
    order = models.IntegerField(default=0)

    class Meta:
        ordering = ["job", "id"]

    def __str__(self):
        return f"{self.status} {self.label}"

    @property
    def band(self):
        from engine.similarity import band
        return band(self.char_similarity)


class CareIconResult(models.Model):
    """One care symbol position: work order icon vs label icon (engine.care.compare)."""

    job = models.ForeignKey(VerificationJob, on_delete=models.CASCADE, related_name="care_results")
    block = models.CharField(max_length=40, help_text="Care block on the label, e.g. 'Block 2'.")
    size_key = models.CharField(
        max_length=120, blank=True,
        help_text="Label (size) the block is printed on; blank = on a side shared by every size, or not placed.")
    block_bbox = models.JSONField(null=True, blank=True, help_text="[x0, y0, x1, y1] of the care block, PDF points")
    system = models.CharField(max_length=8, help_text="Symbol system: ASTM, ISO or CHINA.")
    position = models.PositiveSmallIntegerField()
    expected = models.CharField(max_length=40, blank=True, help_text="Icon name from the work order.")
    found = models.CharField(max_length=40, blank=True, help_text="Icon name on the label.")
    status = models.CharField(max_length=12, choices=MatchResult.Status.choices, db_index=True)
    confidence = models.FloatField(default=0, help_text="Model confidence for the label icon (1.0 = care font letter).")
    similarity = models.FloatField(
        null=True, blank=True,
        help_text="Icon-to-icon similarity of the work order and artwork icons (cosine of fingerprints); decides MATCHED / WRONG.")
    pixel_correlation = models.FloatField(
        null=True, blank=True, help_text="Pixel correlation of the two icon pictures (reference only, not used to decide).")
    ssim = models.FloatField(
        null=True, blank=True, help_text="Structural similarity (SSIM) of the two icon pictures (reference only, not used to decide).")
    how = models.CharField(max_length=8, blank=True, help_text="font: read from the care font letter; model: recognised by the model.")
    note = models.CharField(max_length=120, blank=True)
    expected_crop = models.CharField(max_length=255, blank=True)
    found_crop = models.CharField(max_length=255, blank=True)
    order = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["job", "order"]

    def __str__(self):
        return f"{self.status} {self.block} {self.system} {self.position}"

    @property
    def expected_text(self):
        from engine.care.names import text
        return text(self.expected) if self.expected else ""

    @property
    def found_text(self):
        from engine.care.names import text
        return text(self.found) if self.found else ""

    @property
    def expected_short(self):
        from engine.care.names import short
        return short(self.expected)

    @property
    def found_short(self):
        from engine.care.names import short
        return short(self.found)

    @property
    def category(self):
        """Care category of this position (wash, bleach, ...), from the work order icon, else the label's."""
        from engine.care.names import category_text
        return category_text(self.expected or self.found)

    @property
    def system_text(self):
        return {"ASTM": "ASTM D5489", "ISO": "ISO 3758", "CHINA": "GB/T 8685"}.get(self.system, self.system)


class ReviewAction(models.Model):
    """A reviewer's note on a result row. Never changes the original result."""

    class Decision(models.TextChoices):
        CONFIRMED = "CONFIRMED", "Confirmed artwork error"
        OCR_ERROR = "OCR_ERROR", "OCR misread - artwork is correct"
        ACCEPTED = "ACCEPTED", "Accepted by customer / not an error"

    result = models.ForeignKey(MatchResult, on_delete=models.CASCADE, related_name="reviews")
    decision = models.CharField(max_length=16, choices=Decision.choices)
    reason = models.TextField()
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="reviews")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
