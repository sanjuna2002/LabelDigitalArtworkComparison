from collections import OrderedDict

from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views import View
from django.views.generic import FormView

from audit.services import Category, log
from core.mixins import VerifierRequiredMixin

from .connectivity import OFFLINE_MESSAGE, ocr_offline
from .forms import NewVerificationForm, ReviewForm
from .models import MatchResult, ReviewAction, VerificationJob
from .services import create_job, rerun_job

STATUS_ORDER = {"WRONG": 0, "MISSING": 1, "ADDITIONAL": 2, "MATCHED": 3}


class NewVerificationView(VerifierRequiredMixin, FormView):
    template_name = "verification/new.html"
    form_class = NewVerificationForm

    def form_valid(self, form):
        # Label text is read online: refuse before storing anything when the OCR service is unreachable.
        if ocr_offline():
            log(Category.OCR, "ocr.offline", message="Verification refused: OCR service not reachable")
            form.add_error(None, OFFLINE_MESSAGE)
            return self.form_invalid(form)
        job = create_job(self.request.user, form.cleaned_data["work_order"], form.cleaned_data["artwork"])
        return redirect("verification:progress", pk=job.pk)


class ConnectivityView(VerifierRequiredMixin, View):
    """Asked by the upload page before it sends the PDFs."""

    def get(self, request):
        offline = ocr_offline()
        return JsonResponse({"online": not offline, "message": OFFLINE_MESSAGE if offline else ""},
                            headers={"Cache-Control": "no-store"})


# Steps of a check, with the progress % at which each one starts (see engine.pipeline / services).
PROGRESS_STAGES = [
    (0, "Upload the work order and artwork"),
    (5, "Read the artwork and find the labels"),
    (12, "Read the work order"),
    (20, "Read the text on each label with OCR"),
    (82, "Compare every label with the work order"),
    (92, "Save the results"),
]


def progress_stages(job):
    pct = job.progress or 0
    out = []
    for i, (start, label) in enumerate(PROGRESS_STAGES):
        end = PROGRESS_STAGES[i + 1][0] if i + 1 < len(PROGRESS_STAGES) else 100
        if i == 0 or job.is_finished or pct >= end:
            state = "done"  # the upload always finished before this page exists
        elif pct >= start and job.status == VerificationJob.Status.PROCESSING:
            state = "active"
        else:
            state = "todo"
        out.append({"label": label, "state": state})
    return out


class JobProgressView(LoginRequiredMixin, View):
    """Progress page; HTMX polls the same URL every second for the status card."""

    def get(self, request, pk):
        job = get_object_or_404(VerificationJob, pk=pk)
        ctx = {"job": job, "stages": progress_stages(job)}
        if request.htmx:
            response = render(request, "verification/_progress_card.html", ctx)
            if job.is_finished:
                response["HX-Redirect"] = reverse("verification:result", args=[job.pk])
            return response
        if job.is_finished:
            return redirect("verification:result", pk=job.pk)
        return render(request, "verification/progress.html", ctx)


def _group_results(job):
    """{instance_key: {"rows": [...], "counts": {...}, "score": x}} in WO size order."""
    groups: "OrderedDict[str, dict]" = OrderedDict()
    sizes = [s["size"] for s in getattr(job.work_order, "sizes", [])] if hasattr(job, "work_order") else []
    for key in sizes:
        groups[key] = {"rows": [], "counts": {k: 0 for k in STATUS_ORDER}}
    for r in job.results.all().prefetch_related("reviews__user"):
        g = groups.setdefault(r.instance_key, {"rows": [], "counts": {k: 0 for k in STATUS_ORDER}})
        g["rows"].append(r)
        if not r.is_informational:
            g["counts"][r.status] += 1
    for key, g in list(groups.items()):
        if not g["rows"]:
            del groups[key]
            continue
        total = sum(g["counts"].values())
        g["score"] = round(100 * g["counts"]["MATCHED"] / total, 1) if total else 0
        g["rows"].sort(key=lambda r: (STATUS_ORDER.get(r.status, 9) if not r.is_informational else 8, r.order))
        g["issues"] = total - g["counts"]["MATCHED"]
    return groups


SYSTEM_ORDER = {"ASTM": 0, "ISO": 1, "CHINA": 2}
SYSTEM_NAMES = {"ASTM": "US (ASTM)", "ISO": "EU (ISO)", "CHINA": "China (GB)", "UNK": "Row"}


def _care_context(job):
    """Care symbol results grouped by label block, each block a grid of
    system rows x positions."""
    summary = job.care_summary or {}
    rows = list(job.care_results.all())
    blocks: "OrderedDict[str, dict]" = OrderedDict()
    for r in rows:
        b = blocks.setdefault(r.block, {"name": r.block, "systems": OrderedDict(), "issues": 0, "count": 0,
                                        "problems": []})
        b["systems"].setdefault(r.system, []).append(r)
        b["count"] += 1
        if r.status != "MATCHED":
            b["issues"] += 1
            b["problems"].append(r)
    for b in blocks.values():
        b["grid"] = [{"system": sys, "label": SYSTEM_NAMES.get(sys, sys), "cells": sorted(cells, key=lambda c: c.position)}
                     for sys, cells in sorted(b["systems"].items(), key=lambda kv: SYSTEM_ORDER.get(kv[0], 9))]
        b["cols"] = max((len(g["cells"]) for g in b["grid"]), default=0)
    return {"summary": summary, "blocks": list(blocks.values()), "has_rows": bool(rows),
            "issues": sum(b["issues"] for b in blocks.values())}


MM = 72 / 25.4
CROP_PAD = 1.0 * MM  # crops are rendered with a 1 mm margin (engine.pipeline)


def _viewer(groups, regions):
    """For each label instance: its region crops with ✓/✗ marks positioned from the result bboxes."""
    shared = [r for r in regions if not r.size_key]
    by_size = {}
    for r in regions:
        if r.size_key:
            by_size.setdefault(r.size_key, []).append(r)
    out = {}
    for key, g in groups.items():
        own = by_size.get(key, [])
        regs = (own + shared) if key != "ALL" else regions
        if key not in by_size and key != "ALL" and not key.startswith("UNLISTED:"):
            regs = []  # size with no label on the artwork
        figures = []
        for reg in regs:
            x0, y0, x1, y1 = reg.bbox
            cx0, cy0 = x0 - CROP_PAD, y0 - CROP_PAD
            cw, ch = (x1 - x0) + 2 * CROP_PAD, (y1 - y0) + 2 * CROP_PAD
            marks = []
            for row in g["rows"]:
                if not row.bbox or row.status == "MISSING":
                    continue
                bx0, by0, bx1, by1 = row.bbox
                mx, my = (bx0 + bx1) / 2, (by0 + by1) / 2
                if not (x0 - 1 <= mx <= x1 + 1 and y0 - 1 <= my <= y1 + 1):
                    continue
                marks.append({
                    "row": row,
                    "left": round(min(98.0, max(2.0, (bx1 - cx0) / cw * 100 + 1.5)), 2),
                    "top": round((my - cy0) / ch * 100, 2),
                    "box": {"left": round((bx0 - cx0) / cw * 100, 2), "top": round((by0 - cy0) / ch * 100, 2),
                            "width": round((bx1 - bx0) / cw * 100, 2), "height": round((by1 - by0) / ch * 100, 2)},
                })
            sides = ", ".join(dict.fromkeys(s.name for s in reg.sides.all() if s.name not in ("Label", "Fold")))
            figures.append({"region": reg, "marks": marks, "shared": not reg.size_key and key != "ALL",
                            "sides": sides})
        out[key] = figures
    return out


SECTION_NAMES = {"fibre": "Fibre content", "care": "Care phrases", "size": "Size", "brand": "Brand"}


def _rules_used(job):
    """The Label fields rules this check ran with, for display (None for checks made before rules existed)."""
    data = job.field_rules or {}
    if not data:
        return None
    checked, allowed = [], []
    for block, mode in data.get("blocks", {}).items():
        name = SECTION_NAMES.get(block, block)
        (checked if mode == "REQUIRED" else allowed if mode == "ALLOWED" else []).append(name)
    for f in data.get("fields", []):
        (checked if f.get("mode") == "REQUIRED" else allowed if f.get("mode") == "ALLOWED" else []).append(f.get("label") or f.get("wo_key"))
    return {"checked": checked, "allowed": allowed}


class JobResultView(LoginRequiredMixin, View):
    def get(self, request, pk):
        job = get_object_or_404(VerificationJob.objects.select_related("created_by", "work_order_doc", "artwork_doc"), pk=pk)
        if not job.is_finished:
            return redirect("verification:progress", pk=job.pk)
        log(Category.RESULT, "result.viewed", obj=job)
        ctx = {"job": job, "review_form": ReviewForm()}
        if job.status == VerificationJob.Status.COMPLETED:
            artwork = job.artwork
            regions = list(artwork.regions.prefetch_related("sides__lines"))
            groups = _group_results(job)
            viewer = _viewer(groups, regions)
            for key, g in groups.items():
                g["figures"] = viewer.get(key, [])
            ctx.update(
                artwork=artwork,
                regions=regions,
                groups=groups,
                total_issues=sum(g["issues"] for g in groups.values()),
                ocr_calls=artwork.ocr_calls.all(),
                region_for_size={r.size_key: r for r in regions if r.size_key},
                shared_regions=[r for r in regions if not r.size_key],
                history=VerificationJob.objects.filter(wo_number=job.wo_number).exclude(pk=job.pk)[:10],
                rules_used=_rules_used(job),
                care=_care_context(job),
            )
        return render(request, "verification/result.html", ctx)


class JobRerunView(VerifierRequiredMixin, View):
    def post(self, request, pk):
        job = get_object_or_404(VerificationJob, pk=pk)
        if ocr_offline():
            log(Category.OCR, "ocr.offline", obj=job, message="Re-run refused: OCR service not reachable")
            messages.error(request, OFFLINE_MESSAGE)
            return redirect(job.get_absolute_url())
        new = rerun_job(request.user, job)
        messages.info(request, f"Re-running as {new.reference} (version {new.version}).")
        return redirect("verification:progress", pk=new.pk)


class ReviewCreateView(VerifierRequiredMixin, View):
    def post(self, request, pk):
        result = get_object_or_404(MatchResult.objects.select_related("job"), pk=pk)
        form = ReviewForm(request.POST)
        if form.is_valid() and form.cleaned_data["reason"].strip():
            review = form.save(commit=False)
            review.result = result
            review.user = request.user
            review.save()
            log(Category.REVIEW, "review.added", obj=result.job,
                after={"result_id": result.pk, "field": result.label, "status": result.status,
                       "decision": review.decision, "reason": review.reason})
            if request.htmx:
                return render(request, "verification/_reviews.html", {"r": result, "review_form": ReviewForm()})
            messages.success(request, "Review note saved.")
        else:
            messages.error(request, "A decision and a reason are required.")
        return redirect(result.job.get_absolute_url() + f"#row-{result.pk}")
