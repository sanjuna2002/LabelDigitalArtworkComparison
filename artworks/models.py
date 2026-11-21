from django.db import models


class Artwork(models.Model):
    """What was read from the artwork PDF for one job."""

    class LabelType(models.TextChoices):
        SINGLE = "SINGLE", "Single side"
        DOUBLE = "DOUBLE", "Double side"

    job = models.OneToOneField("verification.VerificationJob", on_delete=models.CASCADE, related_name="artwork")
    wo_number_on_artwork = models.CharField(max_length=16, blank=True)
    header = models.JSONField(default=dict)
    label_type = models.CharField(max_length=8, choices=LabelType.choices, default=LabelType.SINGLE)
    page_width = models.FloatField(default=0)
    page_height = models.FloatField(default=0)
    preview_path = models.CharField(max_length=255, blank=True, help_text="Relative to storage/.")
    preview_width = models.PositiveIntegerField(default=0)
    preview_height = models.PositiveIntegerField(default=0)
    warnings = models.JSONField(default=list)

    def __str__(self):
        return f"Artwork for job {self.job_id}"


class LabelRegion(models.Model):
    """One label (or one physical piece) found on the artwork."""

    artwork = models.ForeignKey(Artwork, on_delete=models.CASCADE, related_name="regions")
    index = models.PositiveSmallIntegerField()
    bbox = models.JSONField(help_text="[x0, y0, x1, y1] in PDF points")
    size_key = models.CharField(max_length=120, blank=True)
    crop_path = models.CharField(max_length=255, blank=True)
    text_source = models.CharField(max_length=16, default="text_layer")
    outlined_rows = models.PositiveSmallIntegerField(default=0)

    class Meta:
        ordering = ["index"]

    def __str__(self):
        return f"Region {self.index}"


class LabelSide(models.Model):
    """One printable side of a label region (Side 1, Side 2, Fold...)."""

    region = models.ForeignKey(LabelRegion, on_delete=models.CASCADE, related_name="sides")
    name = models.CharField(max_length=40)
    number = models.PositiveIntegerField(default=0)
    bbox = models.JSONField()
    source = models.CharField(max_length=16, default="text_layer")
    crop_path = models.CharField(max_length=255, blank=True)

    class Meta:
        ordering = ["number", "id"]

    def __str__(self):
        return self.name


class ExtractedText(models.Model):
    """A line of text read from a label side (raw + cleaned)."""

    side = models.ForeignKey(LabelSide, on_delete=models.CASCADE, related_name="lines")
    order = models.PositiveIntegerField()
    raw_text = models.TextField()
    clean_text = models.TextField()
    bbox = models.JSONField()
    source = models.CharField(max_length=16)
    confidence = models.FloatField(null=True, blank=True)

    class Meta:
        ordering = ["order"]


class OcrCall(models.Model):
    """Every OCR.space request, kept for the audit trail."""

    artwork = models.ForeignKey(Artwork, on_delete=models.CASCADE, related_name="ocr_calls")
    region_index = models.PositiveSmallIntegerField()
    side_name = models.CharField(max_length=40)
    image_path = models.CharField(max_length=255, blank=True)
    response_path = models.CharField(max_length=255, blank=True)
    request = models.JSONField(default=dict)
    response = models.JSONField(null=True, blank=True)
    elapsed_ms = models.PositiveIntegerField(null=True, blank=True)
    success = models.BooleanField(default=False)
    error = models.TextField(blank=True)
    line_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["region_index", "id"]
