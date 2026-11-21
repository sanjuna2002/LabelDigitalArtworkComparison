from django.contrib import admin
from django.urls import include, path

from core import views as core_views

urlpatterns = [
    path("", core_views.home, name="home"),
    path("accounts/", include("accounts.urls")),
    path("audit/", include("audit.urls")),
    path("verification/", include("verification.urls")),
    path("reports/", include("reports.urls")),
    path("label-fields/", include("workorders.urls")),
    path("media/<path:path>", core_views.protected_media, name="media"),
    path("django-admin/", admin.site.urls),
]
