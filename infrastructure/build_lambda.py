"""Package the FogSense AI AWS Lambda handler and source modules into dist/lambda.zip."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
OUTPUT_ZIP = DIST_DIR / "fogsense_lambda.zip"

INCLUDE_FILES = ["config.py"]
INCLUDE_DIRS = ["aws", "ml", "services"]


def build_zip() -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            fp = ROOT / rel
            if fp.exists():
                zf.write(fp, arcname=rel)
        for dirname in INCLUDE_DIRS:
            dpath = ROOT / dirname
            for fp in dpath.rglob("*.py"):
                if "__pycache__" in fp.parts:
                    continue
                zf.write(fp, arcname=str(fp.relative_to(ROOT)))
    return OUTPUT_ZIP


if __name__ == "__main__":
    zip_path = build_zip()
    size_kb = zip_path.stat().st_size / 1024.0
    print(f"Created Lambda source package: {zip_path} ({size_kb:.1f} KB)")
    print("Note: Install runtime dependencies (scikit-learn, joblib, pandas, numpy, requests) via Lambda Layer or SAM build.")
