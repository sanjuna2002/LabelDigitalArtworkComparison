"""
Settings for the Label Artwork Verification System.

All secrets and machine-specific values come from the `.env` file in the
project root (see `.env.example`).
"""

from pathlib import Path

import environ

BASE_DIR = Path(__file__).resolve().parent.parent

env = environ.Env(
    DEBUG=(bool, False),
    ALLOWED_HOSTS=(list, ["localhost", "127.0.0.1"]),
    OCR_SPACE_API_KEY=(str, ""),
    OCR_SPACE_ENDPOINT=(str, "https://api.ocr.space/parse/image"),
    OCR_SPACE_ENGINE=(int, 3),
    OCR_SPACE_TIMEOUT=(int, 60),
    OCR_SPACE_MIN_INTERVAL=(float, 3.0),
    RENDER_DPI=(int, 400),
)
environ.Env.read_env(BASE_DIR / ".env")

SECRET_KEY = env("SECRET_KEY")
DEBUG = env("DEBUG")
ALLOWED_HOSTS = env("ALLOWED_HOSTS")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django_htmx",
    "django_q",
    # Project apps
    "core",
    "accounts",
    "audit",
    "documents",
    "workorders",
    "artworks",
    "verification",
    "reports",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "django_htmx.middleware.HtmxMiddleware",
    "audit.middleware.AuditContextMiddleware",
    "accounts.middleware.ForcePasswordChangeMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "core.context_processors.roles",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

# --- Database -----------------------------------------------------------
# SQLite, one file in the project root. WAL mode lets the web server and the
# background worker (qcluster) read and write at the same time.
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / env("SQLITE_NAME", default="db.sqlite3"),
        "ATOMIC_REQUESTS": True,
        "OPTIONS": {
            "timeout": 20,
            "transaction_mode": "IMMEDIATE",
            "init_command": "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;",
        },
    }
}

# --- Auth ---------------------------------------------------------------
AUTH_USER_MODEL = "accounts.User"
LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "reports:dashboard"
LOGOUT_REDIRECT_URL = "accounts:login"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
     "OPTIONS": {"min_length": 10}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
# Failed-login lockout
MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15

SESSION_COOKIE_AGE = 60 * 60 * 8  # one working day
SESSION_EXPIRE_AT_BROWSER_CLOSE = True

# --- i18n ---------------------------------------------------------------
LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Colombo"
USE_I18N = True
USE_TZ = True

# --- Static & storage ---------------------------------------------------
STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

# Every file the system touches lives under storage/:
#   storage/workorders/<WO>/        uploaded work order PDFs
#   storage/artworks/<WO>/          uploaded artwork PDFs
#   storage/previews/<WO>/job_<id>/ rendered artwork pages
#   storage/crops/<WO>/job_<id>/    cropped label sides (input to OCR / shown in results)
#   storage/ocr_responses/<WO>/job_<id>/  raw OCR.space JSON responses
#   storage/exports/                generated Excel exports
MEDIA_ROOT = BASE_DIR / env("STORAGE_DIR", default="storage")  # STORAGE_DIR: another folder, e.g. for a review copy
MEDIA_URL = "/media/"

DATA_UPLOAD_MAX_MEMORY_SIZE = 25 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024
MAX_PDF_UPLOAD_MB = 25

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# --- OCR.space ----------------------------------------------------------
OCR_SPACE_API_KEY = env("OCR_SPACE_API_KEY")
OCR_SPACE_ENDPOINT = env("OCR_SPACE_ENDPOINT")
OCR_SPACE_ENGINE = env("OCR_SPACE_ENGINE")
OCR_SPACE_TIMEOUT = env("OCR_SPACE_TIMEOUT")
# seconds between OCR calls (the free OCR.space plan refuses bursts with 429)
OCR_SPACE_MIN_INTERVAL = env("OCR_SPACE_MIN_INTERVAL")
# OCR results are cached by image fingerprint so a re-run never pays for the same crop twice
OCR_CACHE_DIR = MEDIA_ROOT / "ocr_cache"
RENDER_DPI = env("RENDER_DPI")

# --- Background worker (django-q2, database broker) ---------------------
Q_CLUSTER = {
    "name": "labelcheck",
    "workers": 2,
    "timeout": 600,
    "retry": 900,
    "orm": "default",
    "catch_up": False,
    # Set Q_SYNC=True in .env to run jobs inline (no qcluster needed).
    "sync": env.bool("Q_SYNC", default=False),
}

# How verification jobs run: "thread" (default with Q_SYNC=True; no worker needed,
# progress shows live), "queue" (django-q2 worker: `manage.py qcluster`), "inline" (tests).
VERIFICATION_RUN_MODE = env("VERIFICATION_RUN_MODE", default="thread" if Q_CLUSTER["sync"] else "queue")

# --- Logging ------------------------------------------------------------
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "loggers": {
        "engine": {"handlers": ["console"], "level": "INFO"},
        "verification": {"handlers": ["console"], "level": "INFO"},
    },
}
