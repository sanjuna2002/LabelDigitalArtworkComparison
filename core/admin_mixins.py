"""Admin helpers."""


class ReadOnlyAdminMixin:
    """Records created by the verification process: viewable in the admin, never edited by hand."""

    def has_add_permission(self, request, obj=None):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
