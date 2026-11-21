"""Background task run by django-q2 (`python manage.py qcluster`)."""

from .models import VerificationJob
from .services import process


def run_job(job_id: int):
    job = VerificationJob.objects.select_related("work_order_doc", "artwork_doc", "created_by").get(pk=job_id)
    if job.is_finished:
        return job.status
    return process(job).status
