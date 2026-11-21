from django.urls import path

from . import views

app_name = "workorders"

urlpatterns = [
    path("", views.FieldRuleListView.as_view(), name="field_list"),
    path("new/", views.FieldRuleCreateView.as_view(), name="field_create"),
    path("<int:pk>/edit/", views.FieldRuleUpdateView.as_view(), name="field_update"),
    path("<int:pk>/rule/", views.FieldRuleModeView.as_view(), name="field_mode"),
]
