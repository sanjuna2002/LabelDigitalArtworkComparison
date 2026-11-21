"""Start the Label fields page with today's rules, so results do not change.

* the fields in engine/rules.py SIMPLE_FIELDS -> Check, with their formats
* the four blocks (fibre, care, size, brand) -> their starting modes
* order bookkeeping fields seen in the sample work orders -> Ignore
"""

from django.db import migrations

# Frozen copy of the starting rules (engine/rules.py and engine/fields.py at the time
# of this migration), so later edits to those files do not change this migration.
SIMPLE = [
    ("Silhouette", "silhouette", "Silhouette", ["{v}"]),
    ("Country Of Origin", "coo", "Country of Origin", ["{v}"]),
    ("RN#", "rn", "RN Number", ["RN{v}", "RN# {v}", "RN#{v}", "RN {v}", "RN #{v}"]),
    ("CA#", "ca", "CA Number", ["CA{v}", "CA# {v}", "CA#{v}", "CA {v}", "CA #{v}"]),
    ("Factory ID", "factory_id", "Factory ID", ["ID{v}", "ID# {v}", "ID#{v}", "ID {v}", "ID #{v}"]),
    ("VSD#", "vsd", "VSD Style", ["{v}"]),
    ("VSS#", "vss", "VSS Style", ["{v}"]),
    ("Date of MFR#", "date_code", "Date of Manufacture", ["{v}"]),
    ("ITL Factory Code", "factory_code", "Factory Code", ["{v}"]),
    ("Additional Instructions", "additional", "Additional Instructions", ["{v}"]),
]
BLOCKS = [
    ("fibre", "Garment Components & Fibre Contents", "Fibre content and garment components", "REQUIRED"),
    ("care", "Care Instructions", "Care phrases", "REQUIRED"),
    ("size", "Size/Age Breakdown", "Size (and text columns of the size table)", "REQUIRED"),
    ("brand", "Brand", "Brand (work order heading)", "ALLOWED"),
]
IGNORED = [
    "Works Order No", "Order Header Details", "Customer", "Customer Order No", "VS PO Number", "PO#",
    "PO to ITL", "PO Received Date", "Order Date", "Branch", "Contact", "To", "Customer Delivery Name",
    "Deliver To", "Delivery Account No", "Delivery Date (ex factory)", "Delivery Method",
    "Order Delivery Details", "Comments / Special Requirements / Delivery Instructions",
    "Product Details", "Product Code", "Product Description", "Product Type", "Product Image",
    "Product Image1", "Product Image2", "Item Code", "Line Item", "Quantity", "SO Number", "Season",
    "VS Stores", "Reg. No", "Size ID", "Care Code", "Technical Specifications", "Fabric Name",
    "Fold Type", "Ground Shade", "ITL Test Report", "Length", "Width", "Number of Size Changes",
    "Colour", "Colours Front 1", "Colours Front 2", "End of Works Order", "1st Entry",
    "COLLECTION", "COMBO COLOR", "DELIVERY DATE", "REF",
]


def _norm(key):
    import re
    return re.sub(r"\s+", " ", key.replace(":", " ")).strip().casefold()


def _slug(text):
    import re
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:50] or "field"


def seed(apps, schema_editor):
    FieldRule = apps.get_model("workorders", "FieldRule")
    rows, order = [], 0
    for block, key, label, mode in BLOCKS:
        order += 10
        rows.append(FieldRule(wo_key=key, key_norm=f"__block__{block}", block=block, field_id=block,
                              label=label, mode=mode, formats=[], order=order))
    for key, fid, label, formats in SIMPLE:
        order += 10
        rows.append(FieldRule(wo_key=key, key_norm=_norm(key), field_id=fid, label=label,
                              mode="REQUIRED", formats=formats, order=order))
    for key in IGNORED:
        order += 10
        rows.append(FieldRule(wo_key=key, key_norm=_norm(key), field_id=_slug(key), label=key,
                              mode="IGNORED", formats=["{v}"], order=order))
    existing = set(FieldRule.objects.values_list("key_norm", flat=True))
    FieldRule.objects.bulk_create([r for r in rows if r.key_norm not in existing])


def unseed(apps, schema_editor):
    apps.get_model("workorders", "FieldRule").objects.all().delete()


class Migration(migrations.Migration):
    dependencies = [("workorders", "0002_fieldrule")]
    operations = [migrations.RunPython(seed, unseed)]
