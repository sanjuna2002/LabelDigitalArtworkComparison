# Label Verifier — apparel label artwork verification

Checks that the client-required text in an ITL **work order** appears **exactly** on the label
**artwork** before production. Every required line is reported per size (and per side on double-side
labels) as **MATCHED**, **WRONG**, **MISSING**, or **ADDITIONAL** (on the label but not in the work order).

Django (MVT, separate apps) · SQLite · django-q2 background jobs · PyMuPDF + OpenCV · OCR.space.

## Setup (Windows)

```bash
py -3.14 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # then edit .env (see below)
```

### Database (SQLite)

The database is one file, `db.sqlite3`, in the project root. It runs in WAL mode so the web server
and the background worker can use it at the same time. Back it up by copying the file while the
server is stopped. Database triggers (migration `audit/0003`) make the audit table append-only.

Fill in `.env`:

```
OCR_SPACE_API_KEY=your-key-from-ocr.space
OCR_SPACE_ENGINE=3
Q_SYNC=False
```

```bash
.venv\Scripts\python manage.py migrate
.venv\Scripts\python manage.py createsuperuser        # your own admin account
.venv\Scripts\python manage.py create_demo_users      # optional: admin/verifier/viewer, passwords in demo_users.txt
```

### Run

Two terminals:

```bash
.venv\Scripts\python manage.py runserver
```
```bash
.venv\Scripts\python manage.py qcluster
```

`qcluster` runs the verification jobs in the background. With `Q_SYNC=True` in `.env` jobs run
inside the upload request instead and `qcluster` is not needed (handy for development).

Open http://localhost:8000.

## Tests with the sample data

```bash
.venv\Scripts\python manage.py test tests
```

79 tests: label field rules (parser, matcher hint, admin page, rule snapshots), text cleaning and matching rules, the work order parser and artwork reader on the real
samples in `Single Side/` and `Double Side/`, the full pipeline, the OCR path (with a fake OCR client),
and the web app (roles, lockout, audit log, upload → result, search, review, export).

Run every sample pair and print a results table (nothing is saved):

```bash
.venv\Scripts\python manage.py verify_samples --details
```

Save them as real verifications you can open in the app:

```bash
.venv\Scripts\python manage.py verify_samples --save --user demo_verifier
```

## Start fresh

Delete every verification, uploaded file, the OCR cache and the audit log, keeping user accounts and
the Label fields rules (stop `runserver` and `qcluster` first; copy `db.sqlite3` and `storage/` if you
may want the old data back):

```bash
.venv\Scripts\python manage.py reset_data
```

`STORAGE_DIR` (and `SQLITE_NAME`) in `.env` point the app at another storage folder and database,
e.g. to look at a backup copy without touching the live data.

## Project layout

```
config/          settings, URLs
core/            base template helpers (icons, filters), role mixins, protected media
accounts/        custom User (Admin / Verifier / Viewer), login + lockout, user management
audit/           append-only AuditLog, request-context middleware, login signals, viewer + CSV export
documents/       uploaded PDFs: validation, SHA-256, storage paths
workorders/      parsed work order + required text (Requirement), Label fields rules (FieldRule) + admin page
artworks/        label regions, sides, extracted text lines, OCR calls
verification/    jobs, match results, review notes, background task, upload/progress/results pages
reports/         dashboard, history search, Excel exports
engine/          pure Python (no Django): wo_parser, pdf_text, imaging, ocr_client, cleaning, matcher, pipeline, fields
templates/       base layout + shared partials;  each app has its own templates/<app>/
static/          app.css, app.js
storage/         every file the system keeps (see below)
tests/           test suite
```

### storage/

```
storage/workorders/<WO>/          uploaded work order PDFs
storage/artworks/<WO>/            uploaded artwork PDFs
storage/previews/<WO>/job_<id>/   rendered artwork page
storage/crops/<WO>/job_<id>/      cropped labels (region_NN.png), per-side crops and OCR input images
storage/ocr_responses/<WO>/job_<id>/   raw OCR.space JSON for every call
storage/exports/                  reserved for generated exports
```

Files under `storage/` are only served to signed-in users.

## How matching works

1. **Work order** (`engine/wo_parser.py`): reads the printed form by layout (bold field names, values to the
   right), so it handles the normal print and the large "job card" print. Multi-work-order PDFs are split;
   the one matching the artwork is used.
2. **Artwork** (`engine/pdf_text.py`): finds each label from its outline (rectangles, rounded or ring
   outlines) or, if there is none, by clustering ink with OpenCV. Fold lines split a label into sides;
   "Side N" captions name them. The PDF text layer is used only for the work order number in the header,
   the side captions and leaving out proof-sheet annotations — **never for label text**.
3. **OCR** (`engine/imaging.py`, `engine/ocr_client.py`): **all label text is read by OCR.** Every label is
   cropped at 400 dpi, cleaned (guide colours and long rules removed, padded, upscaled, kept under 1 MB) and
   sent to OCR.space. Without an API key, or when an OCR call fails, the job is marked **Needs OCR** and gets
   no score; there is no fallback to the PDF text layer.
4. **Cleaning** (`engine/cleaning.py`): Unicode NFC, zero-width characters removed, runs of spaces collapsed.
   Nothing is auto-corrected.
5. **Matching** (`engine/matcher.py`), per size: exact search, where a label **line break** may stand for a
   space or for nothing (labels wrap text into narrow columns). Spaces, case and punctuation within a line
   are strict. Close-but-not-exact → WRONG (with the label's text), nothing close → MISSING, leftover label
   text → ADDITIONAL. Text that runs across sides is checked as one stream.

### Label fields: which work order fields are checked

Every field in the work order is read. **Admins choose which ones are compared with the label** on the
**Label fields** page (Administration menu). Each field has a rule:

| Rule | Meaning |
|---|---|
| **Check** | Must be on the label exactly: MATCHED / WRONG / MISSING |
| **Allow** | May be on the label: matched when present, never missing, not scored (the brand starts here) |
| **Ignore** | Not compared. If its text is printed on the label it is ADDITIONAL, with a note naming the field |
| **New** | Found in a work order but not classified yet. Not checked; flagged on the result and in the menu |

Checked fields list their **accepted formats**, where `{v}` is the work order value (`RN{v}`, `RN# {v}` …).
The four sections with their own parsing (fibre content, care phrases, size table, brand) have a rule too.

- The rules are stored in `workorders.FieldRule` and start as the old fixed list (`engine/rules.py`
  `SIMPLE_FIELDS` checked, known order bookkeeping ignored), so results did not change.
- A field name never seen before is added as **New** when a check runs, with an example value, and an audit entry.
- Every check saves a copy of the rules it ran with (`VerificationJob.field_rules`); the result page lists
  them. Re-run a check to apply today's rules. Every rule change is in the audit log ("Label fields").
- Field names are compared without case and extra spaces (`Country of Origin` = `Country Of Origin`).
- The engine stays Django-free: it receives the rules as an `engine.fields.FieldConfig`; without one
  (command line, tests) it uses the starting rules.

Other matching rules (OCR spacing, care-symbol fonts, size patterns) still live in `engine/rules.py`.

## Sample results (OCR.space engine 3)

> These results were recorded before label text moved to OCR only (when text-layer artworks used the PDF
> text). Re-run `python manage.py verify_samples` with an OCR key to refresh them.

| Work order | Score | Findings |
|---|---|---|
| SW02184704W, SW02185459W, SW02186811W, SW02188294W, SW02185207W, SW02191004W, SW02191172W, SW02185435W | 100% | none |
| SW02184898W | 92.9% | `CA # 67359` on all 6 sizes is not an accepted format (`CA67359`, `CA# 67359`, …) |
| SW02132230W | 92.9% | "INTELLIGENT LABEL SOLUTIONS" printed on every label, not in the work order |
| SW02187580W | 92.3% | "PINK" on every label, not in the work order |
| SW02188265W | 87.5% | "VS Europe Trading B.V. …" address printed, not in the work order |
| SW02191273W, SW02191274W | 66.7%, 61.9% | "PINK" on every label; one OCR misread (`XRP` for `XXP`) flagged for a visual check |
| SW02182859W | 74.0% | OCR struggles with this artwork's long two-column strips; remaining rows need a visual check |

## Known limits

- **OCR.space limits.** The free plan refuses bursts of calls (HTTP 429). Label Verifier sends one call per
  label, waits `OCR_SPACE_MIN_INTERVAL` seconds (default 1) between calls, caches every result in
  `storage/ocr_cache/` so a re-run never repeats a call, and stops after a refusal instead of hanging.
  Old 15-character keys run at reduced limits; get a new free key at https://ocr.space/ocrapi/freekey.
- **OCR and spacing.** OCR cannot measure the narrow spaces in label fonts, so text read by OCR that differs
  from the work order only in spaces is MATCHED with a "check spacing visually" note
  (`OCR_IGNORE_SPACING` in `engine/rules.py`; set it to `False` for strict spacing).

- Care symbols are not checked (out of scope for now); the care code is shown for reference.
- OCR.space Engine 2 auto-detects Latin languages; check Chinese text quality on your key/engine before
  relying on OCR results for the Chinese parts. OCR results are labelled "OCR" and WRONG rows suggest a
  visual check.
- Only the first page of an artwork PDF is read.
