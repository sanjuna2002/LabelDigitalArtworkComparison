from django.contrib.auth.signals import user_logged_in, user_logged_out, user_login_failed
from django.dispatch import receiver

from .services import Category, log


@receiver(user_logged_in)
def on_login(sender, request, user, **kwargs):
    log(Category.AUTH, "auth.login", obj=user, user=user, message="Signed in")


@receiver(user_logged_out)
def on_logout(sender, request, user, **kwargs):
    if user is not None:
        log(Category.AUTH, "auth.logout", obj=user, user=user, message="Signed out")


@receiver(user_login_failed)
def on_login_failed(sender, credentials, request=None, **kwargs):
    log(
        Category.AUTH,
        "auth.login_failed",
        message="Failed sign-in attempt",
        extra={"username": (credentials or {}).get("username", "")},
    )
