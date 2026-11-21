"""Label fields: admins choose which work order fields are compared with the label."""

from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse, reverse_lazy
from django.views import View
from django.views.generic import CreateView, UpdateView

from audit.services import Category, log
from core.mixins import AdminRequiredMixin

from .forms import FieldRuleForm
from .models import FieldRule
from .services import snapshot

# Groups on the page, in order. NEW comes first: those fields wait for a decision.
GROUPS = [
    (FieldRule.Mode.NEW, "New fields", "Found in a work order and not classified yet. They are not checked until you choose."),
    (FieldRule.Mode.REQUIRED, "Checked on the label", "Must be on the label exactly. Reported as matched, wrong or missing."),
    (FieldRule.Mode.ALLOWED, "Allowed on the label", "May be on the label. Matched when present, never missing and not scored."),
    (FieldRule.Mode.IGNORED, "Not checked", "Order details that are not label text. If one is printed on the label it is reported as additional text."),
]


def grouped_rules(changed_pk=None):
    rules = list(FieldRule.objects.select_related("updated_by"))
    groups = []
    for mode, title, help_text in GROUPS:
        rows = [r for r in rules if r.mode == mode]
        rows.sort(key=lambda r: (not r.block, r.order, r.wo_key.lower()))
        groups.append({"mode": mode, "title": title, "help": help_text, "rows": rows})
    return {"groups": groups, "changed_pk": changed_pk, "total": len(rules),
            "new_count": sum(1 for r in rules if r.mode == FieldRule.Mode.NEW)}


class FieldRuleListView(AdminRequiredMixin, View):
    def get(self, request):
        return render(request, "workorders/field_list.html", grouped_rules())


class FieldRuleModeView(AdminRequiredMixin, View):
    """Set one field's rule from the list (Check / Allow / Ignore)."""

    def post(self, request, pk):
        rule = get_object_or_404(FieldRule, pk=pk)
        mode = request.POST.get("mode", "")
        if mode not in (FieldRule.Mode.REQUIRED, FieldRule.Mode.ALLOWED, FieldRule.Mode.IGNORED):
            messages.error(request, "Choose Check, Allow or Ignore.")
            return redirect("workorders:field_list")
        if mode != rule.mode:
            before = snapshot(rule)
            old = rule.get_mode_display()
            rule.mode, rule.updated_by = mode, request.user
            rule.save(update_fields=["mode", "updated_by", "updated_at", "key_norm"])
            log(Category.FIELDS, "field.rule_changed", obj=rule, before=before, after=snapshot(rule),
                message=f"“{rule.wo_key}”: {old} → {rule.get_mode_display()}")
        if request.htmx:
            return render(request, "workorders/_field_groups.html", grouped_rules(changed_pk=rule.pk))
        messages.success(request, f"“{rule.wo_key}” is set to {rule.get_mode_display().lower()}.")
        return redirect(reverse("workorders:field_list") + f"#field-{rule.pk}")


class FieldRuleCreateView(AdminRequiredMixin, CreateView):
    model = FieldRule
    form_class = FieldRuleForm
    template_name = "workorders/field_form.html"

    def form_valid(self, form):
        form.instance.updated_by = self.request.user
        form.instance.order = 5000
        rule = form.save()
        self.object = rule
        log(Category.FIELDS, "field.created", obj=rule, after=snapshot(rule),
            message=f"Rule added for “{rule.wo_key}” ({rule.get_mode_display()})")
        messages.success(self.request, f"Rule added for “{rule.wo_key}”. It applies from the next check.")
        return redirect(reverse("workorders:field_list") + f"#field-{rule.pk}")


class FieldRuleUpdateView(AdminRequiredMixin, UpdateView):
    model = FieldRule
    form_class = FieldRuleForm
    template_name = "workorders/field_form.html"
    success_url = reverse_lazy("workorders:field_list")

    def form_valid(self, form):
        before = snapshot(FieldRule.objects.get(pk=self.object.pk))
        form.instance.updated_by = self.request.user
        rule = form.save()
        after = snapshot(rule)
        changed = [k for k in after if before.get(k) != after[k]]
        if changed:
            log(Category.FIELDS, "field.updated", obj=rule, before=before, after=after,
                message=f"“{rule.wo_key}”: changed {', '.join(changed)}")
            messages.success(self.request, f"“{rule.wo_key}” saved. It applies from the next check.")
        return redirect(reverse("workorders:field_list") + f"#field-{rule.pk}")
