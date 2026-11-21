from django.contrib import admin

from .models import Document


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("original_name", "kind", "wo_hint", "page_count", "uploaded_by", "uploaded_at")
    list_filter = ("kind",)
    search_fields = ("original_name", "wo_hint", "sha256")
    readonly_fields = [f.name for f in Document._meta.fields]

    def has_add_permission(self, request):
        return False
