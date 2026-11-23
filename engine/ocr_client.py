"""OCR.space API client (https://ocr.space/ocrapi).

All label text is read through this client (the PDF text layer is not used for label text).
Every call returns the raw JSON so the caller can store it for the audit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)


class OcrError(RuntimeError):
    pass


OFFLINE_MESSAGE = ("Lost the internet connection while reading labels: OCR.space could not be reached. "
                   "Re-run the check once the computer is back online.")


@dataclass
class OcrWord:
    text: str
    left: float
    top: float
    width: float
    height: float


@dataclass
class OcrLine:
    text: str
    words: list[OcrWord]

    @property
    def bbox(self):
        x0 = min(w.left for w in self.words)
        y0 = min(w.top for w in self.words)
        x1 = max(w.left + w.width for w in self.words)
        y1 = max(w.top + w.height for w in self.words)
        return x0, y0, x1, y1


@dataclass
class OcrResult:
    text: str
    lines: list[OcrLine]
    orientation: str
    raw: dict
    elapsed_ms: int
    request: dict = field(default_factory=dict)
    from_cache: bool = False
    has_positions: bool = True


class OcrSpaceClient:
    def __init__(self, api_key: str, endpoint: str = "https://api.ocr.space/parse/image",
                 engine: int = 3, language: str = "auto", timeout: int = 60, retries: int = 3,
                 min_interval: float = 1.0, cache_dir=None):
        if not api_key:
            raise OcrError("OCR.space API key is not configured (OCR_SPACE_API_KEY in .env).")
        self.api_key = api_key
        self.endpoint = endpoint
        self.engine = engine
        self.language = language
        self.timeout = timeout
        self.retries = retries
        self.min_interval = min_interval
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.rate_limited = False  # set after the service keeps refusing; later calls fail fast
        self.offline = False  # set after the service could not be reached at all; later calls fail fast
        self._last_call = 0.0

    # -- cache: identical crops are never sent twice --------------------
    def _cache_path(self, image_png: bytes) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(image_png + f"|e{self.engine}|{self.language}".encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def recognize(self, image_png: bytes, filename: str = "label.png") -> OcrResult:
        data = {
            "language": self.language,
            "OCREngine": str(self.engine),
            "isOverlayRequired": "true",
            "detectOrientation": "true",
            "scale": "true",
            "isTable": "false",
        }
        cache = self._cache_path(image_png)
        if cache and cache.is_file():
            try:
                payload = json.loads(cache.read_text(encoding="utf-8"))
                result = self._parse(payload, 0, data)
                result.from_cache = True
                return result
            except (OSError, ValueError, OcrError):
                pass
        if self.rate_limited:
            raise OcrError("OCR.space rate limit reached; try again later (the call allowance resets over time).")
        if self.offline:
            raise OcrError(OFFLINE_MESSAGE)

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            started = time.monotonic()
            self._last_call = started
            try:
                resp = requests.post(
                    self.endpoint,
                    headers={"apikey": self.api_key},
                    data=data,
                    files={"file": (filename, image_png, "image/png")},
                    timeout=self.timeout,
                )
                elapsed = int((time.monotonic() - started) * 1000)
                if resp.status_code == 429:
                    # Rate limited. Retry once after a short pause (a burst limit clears
                    # quickly); if it persists, stop for this run instead of making the
                    # user wait minutes. The service's own explanation is kept.
                    service_msg = _service_error(resp)
                    last_error = OcrError(f"429 Too Many Requests{': ' + service_msg if service_msg else ''}")
                    if attempt == 0:
                        retry_after = resp.headers.get("Retry-After", "")
                        delay = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 5.0
                        logger.warning("OCR.space rate limit; retrying once in %.0fs", min(delay, 10))
                        time.sleep(min(delay, 10))
                        continue
                    break
                resp.raise_for_status()
                payload = resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                logger.warning("OCR.space call failed (attempt %s): %s", attempt + 1, exc)
                time.sleep(3 * (attempt + 1))
                continue
            result = self._parse(payload, elapsed, data)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return result
        if isinstance(last_error, OcrError) and "429" in str(last_error):
            self.rate_limited = True
            raise OcrError(f"OCR.space refused the request (rate limit). {str(last_error).split(': ', 1)[-1]}")
        if isinstance(last_error, requests.ConnectionError):
            # No route to the service (internet lost mid-run). The remaining labels would each wait
            # through the same retries, so stop calling for this run; cached labels still read.
            self.offline = True
            raise OcrError(OFFLINE_MESSAGE)
        raise OcrError(f"OCR.space request failed: {last_error}")

    @staticmethod
    def _parse(payload: dict, elapsed: int, request: dict) -> OcrResult:
        if payload.get("IsErroredOnProcessing"):
            msg = payload.get("ErrorMessage") or payload.get("ErrorDetails") or "unknown error"
            if isinstance(msg, list):
                msg = "; ".join(map(str, msg))
            raise OcrError(f"OCR.space error: {msg}")
        results = payload.get("ParsedResults") or []
        lines: list[OcrLine] = []
        text_parts = []
        orientation = "0"
        has_positions = True
        for res in results:
            parsed = res.get("ParsedText", "") or ""
            text_parts.append(parsed)
            overlay = res.get("TextOverlay") or {}
            orientation = str(res.get("TextOrientation", orientation))
            found = 0
            for ln in overlay.get("Lines") or []:
                words = [OcrWord(w.get("WordText", ""), float(w.get("Left", 0)), float(w.get("Top", 0)),
                                 float(w.get("Width", 0)), float(w.get("Height", 0)))
                         for w in ln.get("Words") or []]
                if words:
                    lines.append(OcrLine(ln.get("LineText") or " ".join(w.text for w in words), words))
                    found += 1
            if not found and parsed.strip():
                # The service sometimes returns the text without line positions;
                # keep the text, positions are then only known to label level.
                has_positions = False
                for t in parsed.splitlines():
                    if t.strip():
                        lines.append(OcrLine(t, [OcrWord(t, 0, 0, 0, 0)]))
        return OcrResult(text="\n".join(text_parts), lines=lines, orientation=orientation, raw=payload,
                         elapsed_ms=elapsed, request={k: v for k, v in request.items()},
                         has_positions=has_positions)


def _service_error(resp) -> str:
    """The error text OCR.space returns with a refusal (first sentence or two)."""
    try:
        msg = resp.json().get("error", "")
    except ValueError:
        msg = resp.text or ""
    msg = str(msg).strip()
    return msg[:220]
