"""Shared view mixins for role-based access."""

from django.contrib.auth.mixins import LoginRequiredMixin, UserPassesTestMixin


class RoleRequiredMixin(LoginRequiredMixin, UserPassesTestMixin):
    """Allow the view only for users whose role is in `allowed_roles`."""

    allowed_roles: tuple[str, ...] = ()

    def test_func(self):
        user = self.request.user
        if not user.is_authenticated or not user.is_active:
            return False
        return not self.allowed_roles or user.role in self.allowed_roles


class AdminRequiredMixin(RoleRequiredMixin):
    allowed_roles = ("ADMIN",)


class VerifierRequiredMixin(RoleRequiredMixin):
    allowed_roles = ("ADMIN", "VERIFIER")
