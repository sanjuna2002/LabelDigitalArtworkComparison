from django.urls import path

from . import views

app_name = "reports"

urlpatterns = [
    path("", views.DashboardView.as_view(), name="dashboard"),
    path("history/", views.HistoryView.as_view(), name="history"),
    path("history/export.xlsx", views.HistoryExportView.as_view(), name="history_export"),
    path("jobs/<int:pk>/export.xlsx", views.JobExcelExportView.as_view(), name="job_export"),
]
