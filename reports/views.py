from datetime import timedelta

from django.conf import settings
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import Avg, Count, Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.utils.dateparse import parse_date
from django.views.generic import ListView, TemplateView, View
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from audit.models import AuditLog
from audit.services import Category, log
from verification.models import VerificationJob

STATUS_FILL = {"MATCHED": "DCFCE7", "WRONG": "FEE2E2", "MISSING": "FEF3C7", "ADDITIONAL": "E0E7FF"}


class DashboardView(LoginRequiredMixin, TemplateView):
    template_name = "reports/dashboard.html"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        jobs = VerificationJob.objects.all()
        week = timezone.now() - timedelta(days=7)
        done = jobs.filter(status=VerificationJob.Status.COMPLETED)
        ctx.update(
            total_jobs=jobs.count(),
            week_jobs=jobs.filter(created_at__gte=week).count(),
            passed=done.filter(score__gte=100).count(),
            with_issues=done.filter(score__lt=100).count(),
            failed=jobs.filter(status=VerificationJob.Status.FAILED).count(),
            running=jobs.filter(status__in=[VerificationJob.Status.QUEUED, VerificationJob.Status.PROCESSING]).count(),
            avg_score=done.aggregate(a=Avg("score"))["a"],
            recent=jobs.select_related("created_by")[:8],
            activity=AuditLog.objects.select_related("user")[:8] if self.request.user.is_admin_role else [],
            issue_breakdown=done.aggregate(
                wrong=Count("results", filter=Q(results__status="WRONG")),
                missing=Count("results", filter=Q(results__status="MISSING")),
                additional=Count("results", filter=Q(results__status="ADDITIONAL")),
            ),
            ocr_ready=bool(settings.OCR_SPACE_API_KEY),
            needs_ocr=done.filter(ocr_pending=True).count(),
        )
        return ctx


def search_jobs(params):
    qs = VerificationJob.objects.select_related("created_by")
    q = (params.get("q") or "").strip()
    if q:
        qs = qs.filter(Q(wo_number__icontains=q) | Q(po_number__icontains=q) | Q(reference__icontains=q)
                       | Q(customer__icontains=q) | Q(product_code__icontains=q) | Q(brand__icontains=q))
    if params.get("status"):
        qs = qs.filter(status=params["status"])
    if params.get("label_type"):
        qs = qs.filter(label_type=params["label_type"])
    if params.get("user"):
        qs = qs.filter(created_by__username__icontains=params["user"])
    result = params.get("result")
    if result == "pass":
        qs = qs.filter(score__gte=100)
    elif result == "issues":
        qs = qs.filter(score__lt=100)
    if d := parse_date(params.get("date_from") or ""):
        qs = qs.filter(created_at__date__gte=d)
    if d := parse_date(params.get("date_to") or ""):
        qs = qs.filter(created_at__date__lte=d)
    for key, lookup in (("score_min", "score__gte"), ("score_max", "score__lte")):
        try:
            if params.get(key) not in (None, ""):
                qs = qs.filter(**{lookup: float(params[key])})
        except ValueError:
            pass
    return qs


class HistoryView(LoginRequiredMixin, ListView):
    template_name = "reports/history.html"
    context_object_name = "jobs"
    paginate_by = 25

    def get_queryset(self):
        return search_jobs(self.request.GET)

    def get(self, request, *args, **kwargs):
        if any(request.GET.get(k) for k in ("q", "status", "result", "user", "date_from", "date_to", "label_type")):
            log(Category.SEARCH, "history.searched", extra={k: v for k, v in request.GET.items() if k != "page"})
        return super().get(request, *args, **kwargs)

    def get_template_names(self):
        if self.request.htmx and not self.request.htmx.boosted:
            return ["reports/_history_table.html"]
        return [self.template_name]

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        params = self.request.GET.copy()
        params.pop("page", None)
        ctx.update(querystring=params.urlencode(), statuses=VerificationJob.Status.choices, params=self.request.GET,
                   searching=any(self.request.GET.get(k) for k in ("q", "status", "result", "user", "date_from", "date_to", "label_type")))
        return ctx


class JobExcelExportView(LoginRequiredMixin, View):
    def get(self, request, pk):
        job = get_object_or_404(VerificationJob, pk=pk)
        wb = Workbook()
        ws = wb.active
        ws.title = "Results"
        ws.append(["Verification", job.reference])
        ws.append(["Work order", job.wo_number])
        ws.append(["Customer", job.customer])
        ws.append(["PO", job.po_number])
        ws.append(["Score", f"{job.score}%" if job.score is not None else "-"])
        ws.append(["Run by", str(job.created_by), "at", job.created_at.strftime("%Y-%m-%d %H:%M")])
        ws.append([])
        header = ["Label (size)", "Field", "Client requirement", "Label information", "Status", "Side", "Source",
                  "Character similarity %", "Word overlap %", "CER %", "Note"]
        ws.append(header)
        for c in ws[ws.max_row]:
            c.font = Font(bold=True)
        for r in job.results.all():
            ws.append([r.instance_key, r.label, r.expected, r.found, r.status, r.side, r.source,
                       r.char_similarity, r.token_jaccard, r.cer, r.note])
            ws.cell(ws.max_row, 5).fill = PatternFill("solid", fgColor=STATUS_FILL.get(r.status, "FFFFFF"))
        for col, width in zip("ABCDEFGHIJK", (24, 22, 60, 60, 12, 10, 11, 12, 12, 9, 40)):
            ws.column_dimensions[col].width = width
        response = HttpResponse(content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        response["Content-Disposition"] = f'attachment; filename="{job.reference}_{job.wo_number}.xlsx"'
        wb.save(response)
        log(Category.EXPORT, "result.exported", obj=job, extra={"format": "xlsx"})
        return response


class HistoryExportView(LoginRequiredMixin, View):
    def get(self, request):
        qs = search_jobs(request.GET)
        wb = Workbook()
        ws = wb.active
        ws.title = "History"
        ws.append(["Reference", "Work order", "PO", "Customer", "Product", "Status", "Score",
                   "Matched", "Wrong", "Missing", "Additional", "Run by", "Created"])
        for c in ws[1]:
            c.font = Font(bold=True)
        n = 0
        for j in qs.iterator():
            ws.append([j.reference, j.wo_number, j.po_number, j.customer, j.product_code,
                       j.status, j.score, j.matched_count, j.wrong_count, j.missing_count, j.additional_count,
                       str(j.created_by), j.created_at.strftime("%Y-%m-%d %H:%M")])
            n += 1
        response = HttpResponse(content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        response["Content-Disposition"] = 'attachment; filename="verification_history.xlsx"'
        wb.save(response)
        log(Category.EXPORT, "history.exported", message=f"{n} jobs", extra=request.GET.dict())
        return response
