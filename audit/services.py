"""The single entry point for writing audit entries: `audit.services.log()`."""

import logging

from .context import get_context
from .models import AuditLog

logger = logging.getLogger(__name__)
Category = AuditLog.Category


def log(category, action, *, obj=None, message="", before=None, after=None, extra=None, user=None):
    """Write one audit entry.

    `user` defaults to the signed-in user of the current request. Never raises:
    an audit failure is logged loudly but does not break the user's action.
    """
    ctx = get_context()
    request = ctx.get("request")
    if user is None and request is not None and getattr(request, "user", None) and request.user.is_authenticated:
        user = request.user
    try:
        return AuditLog.objects.create(
            user=user if (user and getattr(user, "pk", None)) else None,
            username=getattr(user, "username", "") or "",
            category=category,
            action=action,
            message=message,
            object_type=obj.__class__.__name__ if obj is not None else "",
            object_id=str(obj.pk) if obj is not None and getattr(obj, "pk", None) else "",
            object_repr=str(obj)[:255] if obj is not None else "",
            ip_address=ctx.get("ip"),
            user_agent=ctx.get("user_agent", ""),
            path=ctx.get("path", ""),
            before=before,
            after=after,
            extra=extra,
        )
    except Exception:  # pragma: no cover - defensive
        logger.exception("Failed to write audit entry %s/%s", category, action)
        return None


def snapshot(instance, fields):
    """Plain-JSON snapshot of selected model fields (for before/after)."""
    data = {}
    for f in fields:
        value = getattr(instance, f, None)
        data[f] = value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
    return data
