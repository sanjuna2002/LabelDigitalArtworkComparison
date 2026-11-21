from .context import client_ip, reset_context, set_context


class AuditContextMiddleware:
    """Store who/where for the current request so audit.log() can use it."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        token = set_context(
            request=request,
            ip=client_ip(request),
            user_agent=request.META.get("HTTP_USER_AGENT", "")[:255],
            path=request.path[:255],
        )
        try:
            return self.get_response(request)
        finally:
            reset_context(token)
