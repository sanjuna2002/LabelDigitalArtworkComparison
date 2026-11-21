import csv

from django.http import HttpResponse
from django.utils.dateparse import parse_date
from django.views.generic import DetailView, ListView, View

from core.mixins import AdminRequiredMixin

from .models import AuditLog
from .services import Category, log


def filtered_entries(params):
    qs = AuditLog.objects.select_related("user")
    if params.get("user"):
        qs = qs.filter(username__icontains=params["user"])
    if params.get("category"):
        qs = qs.filter(category=params["category"])
    if params.get("action"):
        qs = qs.filter(action__icontains=params["action"])
    if params.get("object_id"):
        qs = qs.filter(object_id=params["object_id"])
    if d := parse_date(params.get("date_from") or ""):
        qs = qs.filter(timestamp__date__gte=d)
    if d := parse_date(params.get("date_to") or ""):
        qs = qs.filter(timestamp__date__lte=d)
    return qs


class AuditLogListView(AdminRequiredMixin, ListView):
    template_name = "audit/log_list.html"
    context_object_name = "entries"
    paginate_by = 50

    def get_queryset(self):
        return filtered_entries(self.request.GET)

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        params = self.request.GET.copy()
        params.pop("page", None)
        ctx.update(categories=AuditLog.Category.choices, querystring=params.urlencode())
        return ctx


class AuditLogDetailView(AdminRequiredMixin, DetailView):
    model = AuditLog
    template_name = "audit/log_detail.html"
    context_object_name = "entry"


class AuditLogExportView(AdminRequiredMixin, View):
    def get(self, request):
        qs = filtered_entries(request.GET)
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = 'attachment; filename="audit_log.csv"'
        writer = csv.writer(response)
        writer.writerow(["timestamp", "user", "category", "action", "object_type", "object_id",
                         "object", "message", "ip", "path"])
        count = 0
        for e in qs.iterator():
            writer.writerow([e.timestamp.isoformat(), e.username, e.category, e.action, e.object_type,
                             e.object_id, e.object_repr, e.message, e.ip_address or "", e.path])
            count += 1
        log(Category.EXPORT, "audit.exported", message=f"Exported {count} audit entries",
            extra={"filters": request.GET.dict()})
        return response
