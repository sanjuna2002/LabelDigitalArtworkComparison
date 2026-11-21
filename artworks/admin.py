from django.contrib import admin

from core.admin_mixins import ReadOnlyAdminMixin

from .models import Artwork, LabelRegion, OcrCall


class LabelRegionInline(ReadOnlyAdminMixin, admin.TabularInline):
    model = LabelRegion
    extra = 0
    fields = ("index", "size_key", "text_source", "outlined_rows", "crop_path")


@admin.register(Artwork)
class ArtworkAdmin(ReadOnlyAdminMixin, admin.ModelAdmin):
    list_display = ("job", "wo_number_on_artwork", "label_type")
    search_fields = ("wo_number_on_artwork", "job__reference")
    inlines = [LabelRegionInline]


@admin.register(OcrCall)
class OcrCallAdmin(ReadOnlyAdminMixin, admin.ModelAdmin):
    list_display = ("artwork", "region_index", "side_name", "success", "elapsed_ms", "line_count", "created_at")
    list_filter = ("success",)
