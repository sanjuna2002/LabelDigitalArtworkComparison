from django import forms
from django.core.exceptions import ValidationError

from documents.services import validate_upload

from .models import ReviewAction


class PdfField(forms.FileField):
    widget = forms.ClearableFileInput(attrs={"accept": "application/pdf,.pdf"})

    def clean(self, data, initial=None):
        f = super().clean(data, initial)
        if f:
            try:
                validate_upload(f)
            except ValidationError as exc:
                raise forms.ValidationError(exc.messages)
        return f


class NewVerificationForm(forms.Form):
    work_order = PdfField(label="Work order (PDF)")
    artwork = PdfField(label="Artwork (PDF)")


class ReviewForm(forms.ModelForm):
    class Meta:
        model = ReviewAction
        fields = ["decision", "reason"]
        widgets = {"reason": forms.Textarea(attrs={"rows": 2, "placeholder": "Why? (required)"})}
