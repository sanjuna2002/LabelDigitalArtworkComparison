"""Care icon codes renamed to the GINETEX names (engine.care.names, 2026-11-24).

Old code -> new code, written out here so this migration never changes.
"""

from django.db import migrations

OLD_TO_NEW = {
    "wash_not": "washing_not",
    "wash_hand": "washing_hand_40",
    "wash_any": "washing_normal_any",
    "wash_30": "washing_normal_30",
    "wash_30_mild": "washing_mild_30",
    "wash_30_verymild": "washing_veryMild_30",
    "wash_40": "washing_normal_40",
    "wash_40_mild": "washing_mild_40",
    "wash_40_verymild": "washing_veryMild_40",
    "wash_50": "washing_normal_50",
    "wash_50_mild": "washing_mild_50",
    "wash_60": "washing_normal_60",
    "wash_60_mild": "washing_mild_60",
    "wash_70": "washing_normal_70",
    "wash_95": "washing_normal_95",
    "wash_30C_dot1": "washing_normal_30C_1dot",
    "wash_30C_dot1_mild": "washing_mild_30C_1dot",
    "wash_30C_dot1_verymild": "washing_veryMild_30C_1dot",
    "wash_40C_dot2": "washing_normal_40C_2dot",
    "wash_40C_dot2_mild": "washing_mild_40C_2dot",
    "wash_40C_dot2_verymild": "washing_veryMild_40C_2dot",
    "wash_50C_dot3": "washing_normal_50C_3dot",
    "wash_50C_dot3_mild": "washing_mild_50C_3dot",
    "wash_50C_dot3_verymild": "washing_veryMild_50C_3dot",
    "wash_60C_dot4": "washing_normal_60C_4dot",
    "wash_60C_dot4_mild": "washing_mild_60C_4dot",
    "wash_60C_dot4_verymild": "washing_veryMild_60C_4dot",
    "wash_dot1": "washing_normal_1dot",
    "wash_dot2": "washing_normal_2dot",
    "wash_dot3": "washing_normal_3dot",
    "wash_dot4": "washing_normal_4dot",
    "bleach_any": "bleaching_any",
    "bleach_nonchlorine": "bleaching_onlySome",
    "bleach_not": "bleaching_not",
    "tumble_any": "drying_tumble_any",
    "tumble_dot1": "drying_tumble_lower_60",
    "tumble_dot2": "drying_tumble_normal_80",
    "tumble_dot3": "drying_tumble_high",
    "tumble_noheat": "drying_tumble_noHeat",
    "tumble_not": "drying_tumble_not",
    "tumble_any_mild": "drying_tumble_any_mild",
    "tumble_any_verymild": "drying_tumble_any_veryMild",
    "tumble_dot1_mild": "drying_tumble_lower_60_mild",
    "tumble_dot2_mild": "drying_tumble_normal_80_mild",
    "dry_line_curve": "drying_line_US",
    "dry_drip_3lines": "drying_drip_US",
    "dry_shade": "drying_shade_US",
    "dry_line": "drying_line",
    "dry_line_drip": "drying_line_drip",
    "dry_flat": "drying_flat",
    "dry_flat_drip": "drying_flat_drip",
    "dry_line_shade": "drying_line_shade",
    "dry_line_drip_shade": "drying_line_drip_shade",
    "dry_flat_shade": "drying_flat_shade",
    "dry_flat_drip_shade": "drying_flat_drip_shade",
    "iron_any": "ironing_any",
    "iron_dot1": "ironing_plate_110",
    "iron_dot2": "ironing_plate_150",
    "iron_dot3": "ironing_plate_200",
    "iron_not": "ironing_not",
    "iron_nosteam": "ironing_noSteam",
    "prof_any": "professional_dry_any",
    "prof_A": "professional_dry_normal_A",
    "prof_P": "professional_dry_normal_P",
    "prof_P_mild": "professional_dry_mild_P",
    "prof_F": "professional_dry_normal_F",
    "prof_F_mild": "professional_dry_mild_F",
    "prof_W": "professional_wet_normal_W",
    "prof_W_mild": "professional_wet_mild_W",
    "prof_W_verymild": "professional_wet_veryMild_W",
    "prof_dry_not": "professional_dry_not",
    "prof_wet_not": "professional_wet_not",
}


def forward(apps, schema_editor):
    CareIconResult = apps.get_model("verification", "CareIconResult")
    for r in CareIconResult.objects.all().only("id", "expected", "found"):
        e, f = OLD_TO_NEW.get(r.expected, r.expected), OLD_TO_NEW.get(r.found, r.found)
        if (e, f) != (r.expected, r.found):
            CareIconResult.objects.filter(pk=r.pk).update(expected=e, found=f)


def backward(apps, schema_editor):
    back = {v: k for k, v in OLD_TO_NEW.items()}
    CareIconResult = apps.get_model("verification", "CareIconResult")
    for r in CareIconResult.objects.all().only("id", "expected", "found"):
        CareIconResult.objects.filter(pk=r.pk).update(expected=back.get(r.expected, r.expected),
                                                      found=back.get(r.found, r.found))


class Migration(migrations.Migration):
    dependencies = [("verification", "0007_care_icon_size")]
    operations = [migrations.RunPython(forward, backward)]
