from django.contrib import messages
from django.contrib.auth import update_session_auth_hash
from django.contrib.auth import views as auth_views
from django.contrib.auth.forms import PasswordChangeForm
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import Q
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse_lazy
from django.views import View
from django.views.decorators.cache import never_cache
from django.utils.decorators import method_decorator
from django.views.generic import CreateView, FormView, ListView, UpdateView

from audit.services import Category, log, snapshot
from core.mixins import AdminRequiredMixin

from .forms import LoginForm, UserCreateForm, UserUpdateForm, set_temporary_password
from .models import User

TEMP_PASSWORD_KEY = "temporary_password"

USER_FIELDS = ["username", "first_name", "last_name", "email", "department", "role", "is_active"]


class LoginView(auth_views.LoginView):
    template_name = "accounts/login.html"
    authentication_form = LoginForm
    redirect_authenticated_user = True


class LogoutView(auth_views.LogoutView):
    pass


class PasswordChangeView(LoginRequiredMixin, FormView):
    template_name = "accounts/password_change.html"
    form_class = PasswordChangeForm
    success_url = reverse_lazy("reports:dashboard")

    def get_form_kwargs(self):
        return {**super().get_form_kwargs(), "user": self.request.user}

    def form_valid(self, form):
        user = form.save()
        user.must_change_password = False
        user.save(update_fields=["must_change_password"])
        update_session_auth_hash(self.request, user)
        log(Category.AUTH, "auth.password_changed", obj=user, message="Password changed by user")
        messages.success(self.request, "Your password has been changed.")
        return super().form_valid(form)


class UserListView(AdminRequiredMixin, ListView):
    model = User
    template_name = "accounts/user_list.html"
    context_object_name = "users"
    paginate_by = 25

    def get_queryset(self):
        qs = User.objects.all()
        q = self.request.GET.get("q", "").strip()
        role = self.request.GET.get("role", "")
        if q:
            qs = qs.filter(
                Q(username__icontains=q) | Q(email__icontains=q)
                | Q(first_name__icontains=q) | Q(last_name__icontains=q)
            )
        if role:
            qs = qs.filter(role=role)
        return qs

    def get_context_data(self, **kwargs):
        return {**super().get_context_data(**kwargs), "roles": User.Role.choices}


def reveal_temporary_password(request, user, password):
    """Hold the password in the session for exactly one viewing, then go to the reveal page."""
    request.session[TEMP_PASSWORD_KEY] = {"user_id": user.pk, "password": password}
    return redirect("accounts:user_temp_password", pk=user.pk)


class UserCreateView(AdminRequiredMixin, CreateView):
    model = User
    form_class = UserCreateForm
    template_name = "accounts/user_form.html"

    def form_valid(self, form):
        self.object = form.save()
        log(Category.USER, "user.created", obj=self.object, after=snapshot(self.object, USER_FIELDS),
            message="User created with a generated temporary password")
        messages.success(self.request, f"User '{self.object.username}' created.")
        return reveal_temporary_password(self.request, self.object, form.temporary_password)


class UserUpdateView(AdminRequiredMixin, UpdateView):
    model = User
    form_class = UserUpdateForm
    template_name = "accounts/user_form.html"
    success_url = reverse_lazy("accounts:user_list")

    def form_valid(self, form):
        before = snapshot(User.objects.get(pk=self.object.pk), USER_FIELDS)
        if self.object.pk == self.request.user.pk and (
            not form.cleaned_data["is_active"] or form.cleaned_data["role"] != User.Role.ADMIN
        ):
            form.add_error(None, "You cannot deactivate yourself or remove your own Admin role.")
            return self.form_invalid(form)
        response = super().form_valid(form)
        after = snapshot(self.object, USER_FIELDS)
        changed = {k: v for k, v in after.items() if before.get(k) != v}
        action = "user.updated"
        if "role" in changed:
            action = "user.role_changed"
        if "is_active" in changed:
            action = "user.activated" if after["is_active"] else "user.deactivated"
        log(Category.USER, action, obj=self.object, before=before, after=after,
            message=f"Changed: {', '.join(changed) or 'nothing'}")
        messages.success(self.request, f"User '{self.object.username}' updated.")
        return response


class UserPasswordResetView(AdminRequiredMixin, View):
    """Confirm, then replace the user's password with a generated temporary one."""

    template_name = "accounts/user_password_reset.html"

    def dispatch(self, request, *args, **kwargs):
        self.target = get_object_or_404(User, pk=kwargs["pk"])
        return super().dispatch(request, *args, **kwargs)

    def get(self, request, *args, **kwargs):
        return render(request, self.template_name, {"target": self.target})

    def post(self, request, *args, **kwargs):
        password = set_temporary_password(self.target)
        self.target.save()
        log(Category.USER, "user.password_reset", obj=self.target,
            message="Password reset by admin; temporary password generated")
        messages.success(request, f"Password reset for '{self.target.username}'.")
        return reveal_temporary_password(request, self.target, password)


@method_decorator(never_cache, name="dispatch")
class UserTemporaryPasswordView(AdminRequiredMixin, View):
    """Show a just-generated temporary password once. Reloading the page does not show it again."""

    def get(self, request, pk):
        target = get_object_or_404(User, pk=pk)
        held = request.session.pop(TEMP_PASSWORD_KEY, None)
        password = held["password"] if held and held.get("user_id") == target.pk else None
        return render(request, "accounts/user_temp_password.html", {"target": target, "password": password})
