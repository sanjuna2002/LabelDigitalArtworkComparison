from django import forms

from engine import fields as fieldrules

from .models import FieldRule


class FieldRuleForm(forms.ModelForm):
    formats_text = forms.CharField(
        label="Accepted on the label",
        required=False,
        widget=forms.Textarea(attrs={"rows": 6, "spellcheck": "false", "autocomplete": "off"}),
        help_text="One per line. {v} stands for the value in the work order, so “RN# {v}” accepts “RN# 54867”.",
    )

    class Meta:
        model = FieldRule
        fields = ["wo_key", "label", "mode"]
        widgets = {"mode": forms.RadioSelect}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["mode"].choices = [(v, l) for v, l in FieldRule.Mode.choices if v != FieldRule.Mode.NEW]
        self.fields["mode"].label = "Rule"
        self.fields["wo_key"].widget.attrs.update({"autocomplete": "off", "spellcheck": "false"})
        if self.instance.pk and self.instance.mode == FieldRule.Mode.NEW:
            self.initial["mode"] = FieldRule.Mode.REQUIRED  # a decision is being made now
        if self.instance.pk:
            self.initial["formats_text"] = "\n".join(self.instance.formats or ["{v}"])
        else:
            self.initial.setdefault("formats_text", "{v}")
            self.initial.setdefault("mode", FieldRule.Mode.REQUIRED)
        if self.instance.block:
            # Sections keep their name; their lines are compared as printed.
            self.fields["wo_key"].disabled = True
            del self.fields["formats_text"]

    def clean_wo_key(self):
        key = " ".join((self.cleaned_data.get("wo_key") or "").replace(":", " ").split())
        if self.instance.block:
            return self.instance.wo_key
        if not key:
            raise forms.ValidationError("Enter the field name as it is printed in the work order.")
        if fieldrules.is_block_key(key):
            raise forms.ValidationError("This is a section of the work order (fibre, care, size or brand). "
                                        "Set its rule in the list instead.")
        clash = FieldRule.objects.filter(key_norm=FieldRule.normalise(key)).exclude(pk=self.instance.pk).first()
        if clash:
            raise forms.ValidationError(f"“{clash.wo_key}” already has a rule. Field names are compared "
                                        "without upper/lower case and extra spaces.")
        return key

    def clean_formats_text(self):
        lines = [l.strip() for l in (self.cleaned_data.get("formats_text") or "").splitlines() if l.strip()]
        lines = list(dict.fromkeys(lines))
        errors = fieldrules.format_errors(lines)
        if errors:
            raise forms.ValidationError(errors)
        return lines

    def save(self, commit=True):
        rule = super().save(commit=False)
        if not rule.block:
            rule.formats = self.cleaned_data["formats_text"]
        if not rule.field_id:
            rule.field_id = fieldrules.slug(rule.label or rule.wo_key)
        if commit:
            rule.save()
        return rule
