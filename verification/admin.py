from django.contrib import admin

from core.admin_mixins import ReadOnlyAdminMixin

from .models import MatchResult, ReviewAction, VerificationJob


class MatchResultInline(ReadOnlyAdminMixin, admin.TabularInline):
    model = MatchResult
    extra = 0
    fields = ("instance_key", "label", "status", "expected", "found", "side", "source")


@admin.register(VerificationJob)
class VerificationJobAdmin(ReadOnlyAdminMixin, admin.ModelAdmin):
    list_display = ("reference", "wo_number", "status", "score", "ocr_pending", "label_type", "created_by", "created_at")
    list_filter = ("status", "label_type", "ocr_pending")
    search_fields = ("reference", "wo_number", "po_number", "customer")
    inlines = [MatchResultInline]


@admin.register(ReviewAction)
class ReviewActionAdmin(ReadOnlyAdminMixin, admin.ModelAdmin):
    list_display = ("result", "decision", "user", "created_at")
    list_filter = ("decision",)
