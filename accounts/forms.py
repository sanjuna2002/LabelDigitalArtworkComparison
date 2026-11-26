from django import forms
from django.contrib.auth import authenticate
from django.contrib.auth.forms import AuthenticationForm

from .models import User
from .passwords import generate_temporary_password


class LoginForm(AuthenticationForm):
    """Login form with account lockout after repeated failures."""

    error_messages = {
        **AuthenticationForm.error_messages,
        "locked": "This account is locked after too many failed attempts. Try again later.",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Empty fields with hints; ask the browser not to pre-fill a saved account.
        self.fields["username"].widget.attrs.update(
            {"placeholder": "Enter your username", "autocomplete": "off", "autofocus": True}
        )
        self.fields["password"].widget.attrs.update(
            {"placeholder": "Enter your password", "autocomplete": "off"}
        )

    def clean(self):
        username = self.cleaned_data.get("username")
        password = self.cleaned_data.get("password")
        if username and password:
            account = User.objects.filter(username__iexact=username).first()
            if account and account.is_locked:
                raise forms.ValidationError(self.error_messages["locked"], code="locked")
            self.user_cache = authenticate(self.request, username=username, password=password)
            if self.user_cache is None:
                if account:
                    account.register_failed_login()
                raise self.get_invalid_login_error()
            self.confirm_login_allowed(self.user_cache)
            self.user_cache.reset_failed_logins()
        return self.cleaned_data


class UserCreateForm(forms.ModelForm):
    """New user with a generated temporary password (read back from `temporary_password`)."""

    class Meta:
        model = User
        fields = ["username", "first_name", "last_name", "email", "department", "role"]

    def save(self, commit=True):
        user = super().save(commit=False)
        self.temporary_password = set_temporary_password(user)
        if commit:
            user.save()
        return user


class UserUpdateForm(forms.ModelForm):
    class Meta:
        model = User
        fields = ["first_name", "last_name", "email", "department", "role", "is_active"]


def set_temporary_password(user):
    """Give `user` a fresh generated password they must change at next sign-in. Returns it."""
    password = generate_temporary_password()
    user.set_password(password)
    user.must_change_password = True
    user.failed_login_count = 0
    user.locked_until = None
    return password
