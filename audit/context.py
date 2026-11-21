"""Per-request context (user, IP, user agent) for audit entries.

Uses contextvars so it is safe across threads and async code. Background
tasks have no request, so entries they write carry only what they pass in.
"""

from contextvars import ContextVar

_request_ctx: ContextVar[dict | None] = ContextVar("audit_request_ctx", default=None)


def set_context(**values):
    return _request_ctx.set(values)


def reset_context(token):
    _request_ctx.reset(token)


def get_context() -> dict:
    return _request_ctx.get() or {}


def client_ip(request):
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR")
