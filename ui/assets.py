"""Local asset loader returning cached base64 data URIs for crisp offline rendering."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


@lru_cache(maxsize=16)
def get_asset_data_uri(filename: str) -> str:
    """Return a data URI for an image in assets/, or empty string if missing."""
    path = ASSETS_DIR / filename
    if not path.exists():
        return ""
    mime = MIME_TYPES.get(path.suffix.lower(), "image/jpeg")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def get_asset_path(filename: str) -> Path:
    """Return the Path to an asset file."""
    return ASSETS_DIR / filename
