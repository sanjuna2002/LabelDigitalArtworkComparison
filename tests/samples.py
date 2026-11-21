"""Locate the sample work order / artwork pairs shipped in the project folder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pair(wo_number: str) -> tuple[Path, Path]:
    for side in ("Single Side", "Double Side"):
        arts = sorted((ROOT / side / "Artwork").glob(f"{wo_number}*.pdf"))
        wos = [p for d in (ROOT / side).glob("Work Order*") for p in sorted(d.glob(f"{wo_number}*.pdf"))]
        if arts and wos:
            return wos[0], arts[0]
    raise FileNotFoundError(wo_number)


def available() -> bool:
    return (ROOT / "Single Side").is_dir() and (ROOT / "Double Side").is_dir()
