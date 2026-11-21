def roles(request):
    """Expose role flags to every template (used for navigation)."""
    user = getattr(request, "user", None)
    role = getattr(user, "role", None) if user and user.is_authenticated else None
    ctx = {
        "is_admin_role": role == "ADMIN",
        "is_verifier_role": role in ("ADMIN", "VERIFIER"),
    }
    if role == "ADMIN":
        from workorders.models import FieldRule
        ctx["new_field_count"] = FieldRule.objects.filter(mode=FieldRule.Mode.NEW).count()
    return ctx
