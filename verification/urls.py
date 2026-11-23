from django.urls import path

from . import views

app_name = "verification"

urlpatterns = [
    path("new/", views.NewVerificationView.as_view(), name="new"),
    path("connectivity/", views.ConnectivityView.as_view(), name="connectivity"),
    path("<int:pk>/progress/", views.JobProgressView.as_view(), name="progress"),
    path("<int:pk>/", views.JobResultView.as_view(), name="result"),
    path("<int:pk>/rerun/", views.JobRerunView.as_view(), name="rerun"),
    path("results/<int:pk>/review/", views.ReviewCreateView.as_view(), name="review"),
]
