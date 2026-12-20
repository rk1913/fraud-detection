"""Helper script to download the real PaySim dataset via Kaggle CLI or print instructions.

Does not scrape or bypass authentication. Requires user's own Kaggle credentials.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.load_data import format_missing_dataset_message

KAGGLE_DATASET_SLUG = "ealaxi/paysim1"
EXPECTED_FILENAME = "PS_20174392719_1491204439457_log.csv"


def main() -> int:
    settings = get_settings()
    target_path = settings.resolved_dataset_path
    target_dir = target_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    if target_path.is_file() and target_path.stat().st_size > 0:
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"Dataset already present at {target_path} ({size_mb:.1f} MB).")
        return 0

    kaggle_bin = shutil.which("kaggle")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_bin or not kaggle_json.is_file():
        print(format_missing_dataset_message(target_path))
        print("\nNote: Automatic download requires both the `kaggle` CLI and `~/.kaggle/kaggle.json`.")
        return 1

    print(f"Downloading {KAGGLE_DATASET_SLUG} into {target_dir} ...")
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET_SLUG,
        "-p",
        str(target_dir),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print("Kaggle CLI download failed. Check your credentials and dataset terms acceptance.")
        return result.returncode

    zip_path = target_dir / "paysim1.zip"
    if zip_path.is_file():
        print(f"Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink()

    extracted = target_dir / EXPECTED_FILENAME
    if extracted.is_file() and extracted != target_path:
        extracted.rename(target_path)

    if target_path.is_file():
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"Success: {target_path} ({size_mb:.1f} MB)")
        return 0

    print(f"Download completed, but expected file was not found at {target_path}.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
