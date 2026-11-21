"""Validate and store uploaded PDFs."""

import pymupdf
from django.conf import settings
from django.core.exceptions import ValidationError

from audit.services import Category, log

from .models import WO_RE, Document


def inspect_pdf(django_file) -> tuple[int, str]:
    """Return (page count, first work order number found). Raises ValidationError if not a PDF."""
    data = django_file.read()
    django_file.seek(0)
    if not data.startswith(b"%PDF"):
        raise ValidationError("The file is not a PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages = doc.page_count
            text = "".join(doc[i].get_text() for i in range(min(2, pages)))
    except Exception as exc:  # corrupt PDF
        raise ValidationError(f"The PDF could not be read: {exc}") from exc
    m = WO_RE.search(text)
    return pages, m.group(0) if m else ""


def validate_upload(django_file):
    limit = settings.MAX_PDF_UPLOAD_MB * 1024 * 1024
    if django_file.size > limit:
        raise ValidationError(f"File is larger than {settings.MAX_PDF_UPLOAD_MB} MB.")
    if not django_file.name.lower().endswith(".pdf"):
        raise ValidationError("Only PDF files are accepted.")
    inspect_pdf(django_file)


def store_document(django_file, kind: str, user, wo_hint: str = "") -> Document:
    pages, found = inspect_pdf(django_file)
    doc = Document(
        kind=kind,
        original_name=django_file.name[:255],
        sha256=Document.hash_file(django_file),
        size_bytes=django_file.size,
        page_count=pages,
        wo_hint=wo_hint or found,
        uploaded_by=user,
    )
    doc.file.save(django_file.name, django_file, save=False)
    doc.save()
    log(Category.DOCUMENT, "document.uploaded", obj=doc,
        after={"kind": kind, "name": doc.original_name, "sha256": doc.sha256, "size": doc.size_bytes,
               "pages": pages, "path": doc.file.name})
    return doc
