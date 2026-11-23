"""Is the OCR service reachable? Checked before a check starts, since label text is read online.

A plain TCP connection to the OCR.space host: it proves DNS and the route work
without sending an image, so it never uses any of the OCR call allowance.
"""

from __future__ import annotations

import logging
import socket
from urllib.parse import urlsplit

from django.conf import settings

logger = logging.getLogger(__name__)

OFFLINE_MESSAGE = ("No internet connection. Label text is read by an online OCR service (OCR.space), "
                   "so the check can't start until this computer is back online.")


def ocr_required() -> bool:
    """OCR runs only when an API key is configured; without one no internet is needed."""
    return bool(settings.OCR_SPACE_API_KEY)


def ocr_reachable(timeout: float = 3.0) -> bool:
    parts = urlsplit(settings.OCR_SPACE_ENDPOINT)
    host = parts.hostname
    if not host:
        return False
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError as exc:
        logger.warning("OCR service %s:%s not reachable: %s", host, port, exc)
        return False


def ocr_offline() -> bool:
    """True when OCR is needed but the service cannot be reached."""
    return ocr_required() and not ocr_reachable()
