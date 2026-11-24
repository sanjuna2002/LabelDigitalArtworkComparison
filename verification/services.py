"""Create jobs and store pipeline outcomes in the database."""

import logging
import threading
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from artworks.models import Artwork, ExtractedText, LabelRegion, LabelSide, OcrCall
from audit.services import Category, log
from documents.models import Document
from documents.services import store_document
from engine.ocr_client import OcrSpaceClient
from engine.similarity import scores as similarity_scores
from engine.pipeline import OutputDirs, PairMismatchError, VerificationOutcome, run_verification
from workorders.models import Requirement, WorkOrder
from workorders.services import current_config, record_seen

from .models import CareIconResult, MatchResult, VerificationJob

logger = logging.getLogger(__name__)


def media_rel(path) -> str:
    """Absolute path under storage/ -> path relative to storage/ (for URLs)."""
    if not path:
        return ""
    try:
        return Path(path).resolve().relative_to(Path(settings.MEDIA_ROOT).resolve()).as_posix()
    except ValueError:
        return str(path)


def create_job(user, work_order_file, artwork_file, parent: VerificationJob | None = None) -> VerificationJob:
    wo_doc = store_document(work_order_file, Document.Kind.WORK_ORDER, user)
    art_doc = store_document(artwork_file, Document.Kind.ARTWORK, user, wo_hint=wo_doc.wo_hint)
    return _new_job(user, wo_doc, art_doc, parent)


def _new_job(user, wo_doc, art_doc, parent=None) -> VerificationJob:
    job = VerificationJob.objects.create(
        work_order_doc=wo_doc, artwork_doc=art_doc, wo_number=wo_doc.wo_hint or art_doc.wo_hint,
        created_by=user, parent=parent, version=(parent.version + 1) if parent else 1,
    )
    log(Category.JOB, "job.created" if not parent else "job.rerun", obj=job,
        after={"work_order": wo_doc.original_name, "artwork": art_doc.original_name,
               "parent": parent.reference if parent else None})
    enqueue(job)
    return job


def rerun_job(user, job: VerificationJob) -> VerificationJob:
    return _new_job(user, job.work_order_doc, job.artwork_doc, parent=job)


def enqueue(job: VerificationJob):
    """Start the check once the upload is committed.

    VERIFICATION_RUN_MODE (settings):
      "queue"  - django-q2 worker (`manage.py qcluster`)
      "thread" - a background thread in the web server (no worker needed); the
                 upload returns at once so the progress page shows each step
      "inline" - inside the request (tests)
    """
    mode = settings.VERIFICATION_RUN_MODE

    def _send():
        if mode == "inline":
            from .tasks import run_job
            run_job(job.pk)
        elif mode == "thread":
            threading.Thread(target=_run_in_thread, args=(job.pk,), daemon=True,
                             name=f"verify-{job.reference}").start()
        else:
            from django_q.tasks import async_task
            async_task("verification.tasks.run_job", job.pk, task_name=job.reference)

    transaction.on_commit(_send)


def _run_in_thread(job_id: int):
    from django.db import connection

    from .tasks import run_job
    try:
        run_job(job_id)
    except Exception:  # pragma: no cover - logged; the job is marked failed by process()
        logger.exception("Background verification %s crashed", job_id)
    finally:
        connection.close()


def ocr_client():
    if not settings.OCR_SPACE_API_KEY:
        return None
    return OcrSpaceClient(settings.OCR_SPACE_API_KEY, settings.OCR_SPACE_ENDPOINT,
                          engine=settings.OCR_SPACE_ENGINE, timeout=settings.OCR_SPACE_TIMEOUT,
                          min_interval=settings.OCR_SPACE_MIN_INTERVAL, cache_dir=settings.OCR_CACHE_DIR)


def set_progress(job, pct, step):
    VerificationJob.objects.filter(pk=job.pk).update(progress=pct, progress_step=step)


def process(job: VerificationJob) -> VerificationJob:
    """Run the engine for a job and persist everything. Called by the background task."""
    job.status = VerificationJob.Status.PROCESSING
    job.started_at = timezone.now()
    job.save(update_fields=["status", "started_at"])
    log(Category.JOB, "job.started", obj=job, user=job.created_by)
    set_progress(job, 3, "Starting the check")

    root = Path(settings.MEDIA_ROOT)
    slug = job.storage_slug
    dirs = OutputDirs(previews=root / "previews" / slug, crops=root / "crops" / slug,
                      ocr=root / "ocr_responses" / slug)
    config = current_config()  # the admin's Label fields rules at the moment the check starts
    try:
        outcome = run_verification(job.work_order_doc.path, job.artwork_doc.path, dirs,
                                   ocr=ocr_client(), dpi=settings.RENDER_DPI,
                                   progress=lambda pct, step: set_progress(job, pct, step), config=config)
    except PairMismatchError as exc:
        return _fail(job, str(exc), "job.pair_mismatch")
    except Exception as exc:  # pragma: no cover - logged and shown to the user
        logger.exception("Verification %s failed", job.reference)
        return _fail(job, f"{type(exc).__name__}: {exc}", "job.failed")

    set_progress(job, 92, "Saving results")
    with transaction.atomic():
        _persist(job, outcome, config)
    record_seen(outcome.wo.fields, outcome.wo.wo_number, user=job.created_by)
    log(Category.JOB, "job.completed", obj=job, user=job.created_by,
        after={"score": job.score, "matched": job.matched_count, "wrong": job.wrong_count,
               "missing": job.missing_count, "additional": job.additional_count, "ocr_calls": len(outcome.ocr_calls)})
    return job


def _fail(job, message, action):
    job.status = VerificationJob.Status.FAILED
    job.error_message = message
    job.completed_at = timezone.now()
    job.progress = 100
    job.save(update_fields=["status", "error_message", "completed_at", "progress"])
    log(Category.JOB, action, obj=job, user=job.created_by, message=message)
    return job


def _place_care_blocks(blocks, regions) -> dict:
    """{block label: (size_key, bbox)}: the label a care block sits on is the
    label area that holds the centre of the block. A block on an area with no
    size (a side shared by every size), or outside every area, gets ""."""
    out = {}
    for b in blocks:
        x0, y0, x1, y1 = b.bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        size = ""
        for reg in regions:
            rx0, ry0, rx1, ry1 = reg.bbox
            if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                size = reg.size_key or ""
                break
        out[b.label] = (size, [round(float(v), 2) for v in b.bbox])
    return out


def _persist(job: VerificationJob, o: VerificationOutcome, config=None):
    wo = o.wo
    work_order = WorkOrder.objects.create(
        job=job, wo_number=wo.wo_number, brand=wo.fields.get("Brand", ""), customer=wo.customer,
        po_number=wo.po_number, product_code=wo.product_code,
        product_description=wo.fields.get("Product Description", ""), product_type=wo.fields.get("Product Type", ""),
        season=wo.fields.get("Season", ""), care_code=wo.fields.get("Care Code", ""),
        sizes=[{"size": s.size, "quantity": s.quantity, "extras": s.extras} for s in wo.sizes],
        fields=wo.fields, warnings=wo.warnings,
    )
    Requirement.objects.bulk_create(
        [Requirement(work_order=work_order, field=r.field, label=r.label, raw_value=r.raw,
                     expected_value=r.expected, variants=r.variants, size_key=r.size_key or "", order=r.order)
         for r in wo.requirements]
        + [Requirement(work_order=work_order, field=r.field, label=r.label, raw_value=r.raw,
                       expected_value=r.expected, variants=r.variants, size_key=r.size_key or "",
                       is_allowed_only=True, order=0)
           for r in wo.allowed]
    )

    art = o.artwork
    artwork = Artwork.objects.create(
        job=job, wo_number_on_artwork=art.wo_number or "", header=art.header, label_type=o.label_type,
        page_width=art.page_size[0], page_height=art.page_size[1], preview_path=media_rel(o.preview_path),
        preview_width=o.preview_size[0], preview_height=o.preview_size[1], warnings=art.warnings,
    )
    for ri, region in enumerate(art.regions):
        reg = LabelRegion.objects.create(
            artwork=artwork, index=ri + 1, bbox=list(region.bbox), size_key=region.size_key or "",
            crop_path=media_rel(region.crop_path), text_source=region.text_source,
            outlined_rows=region.outlined_rows,
        )
        for panel in region.panels:
            side = LabelSide.objects.create(region=reg, name=panel.name, number=int(panel.number),
                                            bbox=list(panel.bbox), source=panel.source,
                                            crop_path=media_rel(panel.crop_path))
            ExtractedText.objects.bulk_create([
                ExtractedText(side=side, order=i, raw_text=l.raw, clean_text=l.text, bbox=list(l.bbox),
                              source=l.source, confidence=l.confidence)
                for i, l in enumerate(panel.lines)
            ])
    import json
    for call in o.ocr_calls:
        response = None
        if call.response_path:
            try:
                response = json.loads(Path(call.response_path).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                response = None
        OcrCall.objects.create(
            artwork=artwork, region_index=call.region_index + 1, side_name=call.panel,
            image_path=media_rel(call.image_path), response_path=media_rel(call.response_path),
            request=call.request, response=response, elapsed_ms=call.elapsed_ms, success=call.success,
            error=call.error, line_count=call.line_count,
        )
        log(Category.OCR, "ocr.call" if call.success else "ocr.failed", obj=job, user=job.created_by,
            message=call.error, extra={"region": call.region_index + 1, "side": call.panel,
                                       "elapsed_ms": call.elapsed_ms, "lines": call.line_count})

    MatchResult.objects.bulk_create([
        MatchResult(job=job, instance_key=r.instance_key, field=r.field, label=r.label, status=r.status,
                    expected=r.expected, found=r.found, side=r.panel, bbox=list(r.bbox) if r.bbox else None,
                    similarity=r.similarity, source=r.source, note=r.note, is_informational=r.order == -1,
                    order=r.order, **similarity_scores(r.expected, r.found, r.source))
        for r in o.rows
    ])

    if o.care is not None:
        placed = _place_care_blocks(o.care.label_blocks, art.regions)
        CareIconResult.objects.bulk_create([
            CareIconResult(job=job, block=r.block, size_key=placed.get(r.block, ("", None))[0],
                           block_bbox=placed.get(r.block, ("", None))[1],
                           system=r.system, position=r.position, expected=r.expected,
                           found=r.found, status=r.status, confidence=r.confidence, similarity=r.similarity,
                           pixel_correlation=r.pixel_correlation, ssim=r.ssim,
                           how=getattr(r.found_icon, "how", "") if r.found_icon else "", note=r.note,
                           expected_crop=media_rel(r.expected_crop) if r.expected_crop else "",
                           found_crop=media_rel(r.found_crop) if r.found_crop else "", order=i)
            for i, r in enumerate(o.care.rows)
        ])
        job.care_summary = o.care.summary()
    else:
        job.care_summary = {"skipped": o.care_skipped}

    s = o.summary
    job.wo_number = wo.wo_number
    job.customer = wo.customer
    job.brand = wo.fields.get("Brand", "")
    job.po_number = wo.po_number
    job.product_code = wo.product_code
    job.label_type = o.label_type
    job.score = s["score"]
    job.matched_count, job.wrong_count = s["matched"], s["wrong"]
    job.missing_count, job.additional_count, job.total_count = s["missing"], s["additional"], s["total"]
    job.used_ocr = bool(o.ocr_calls)
    # Unread label text must not look like a 0% artwork: no score until OCR can run.
    job.ocr_pending = any(r.text_source == "none" for r in art.regions) or any(not c.success for c in o.ocr_calls)
    if job.ocr_pending:
        job.score = None
    job.warnings = o.warnings
    job.field_rules = config.to_dict() if config else {}
    job.new_fields = list(wo.new_fields)
    job.status = VerificationJob.Status.COMPLETED
    job.progress, job.progress_step = 100, "Done"
    job.completed_at = timezone.now()
    job.save()
