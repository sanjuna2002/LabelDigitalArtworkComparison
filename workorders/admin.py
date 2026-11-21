from django.contrib import admin

from core.admin_mixins import ReadOnlyAdminMixin

from .models import Requirement, WorkOrder


class RequirementInline(ReadOnlyAdminMixin, admin.TabularInline):
    model = Requirement
    extra = 0
    fields = ("field", "label", "expected_value", "size_key", "is_allowed_only")


@admin.register(WorkOrder)
class WorkOrderAdmin(ReadOnlyAdminMixin, admin.ModelAdmin):
    list_display = ("wo_number", "customer", "po_number", "product_code", "season")
    search_fields = ("wo_number", "po_number", "product_code")
    inlines = [RequirementInline]
