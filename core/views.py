from django.contrib.auth.decorators import login_required
from django.http import FileResponse, Http404
from django.shortcuts import redirect
from django.conf import settings


def home(request):
    if request.user.is_authenticated:
        return redirect("reports:dashboard")
    return redirect("accounts:login")


@login_required
def protected_media(request, path):
    """Serve files from storage/ only to signed-in users."""
    root = settings.MEDIA_ROOT.resolve()
    target = (root / path).resolve()
    if root not in target.parents or not target.is_file():
        raise Http404
    return FileResponse(open(target, "rb"))
