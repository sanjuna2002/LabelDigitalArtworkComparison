from django.contrib import admin

from .models import AuditLog


@admin.register(AuditLog)
class AuditLogAdmin(admin.ModelAdmin):
    """Read-only view of the audit log."""

    list_display = ("timestamp", "username", "category", "action", "object_repr", "ip_address")
    list_filter = ("category",)
    search_fields = ("username", "action", "object_repr", "object_id", "message")

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
