"""Fetch an official GridFormer checkpoint; never silently overwrite files.

Usage: python tools/download_gridformer.py --output-dir models/source
Only gdown is needed. Conversion is a separate Linux-only step.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen
import zipfile

COMMIT = "d0ec11c2bf3bb0f09e00059006523c4c44c535a0"
FILE_ID = "1aNyEQPHFviCYr_H_rrz8m3mqlRUGqEuR"
EXPECTED_BYTES = 243056049
SOURCE_URL = f"https://raw.githubusercontent.com/TaoWangzj/GridFormer/{COMMIT}/basicsr/archs/GridFormer_arch.py"
CONFIG_ROOT = f"https://raw.githubusercontent.com/TaoWangzj/GridFormer/{COMMIT}/options/test/GridFormer"
VARIANTS = {
    "multi_weather": (FILE_ID, "Multi_weather_Restoration/GridFormer_mixed.yml", EXPECTED_BYTES),
    "outdoor_rain": ("1VH8TY_Hi0s-zObuhDcIw10Mevo4x6EIT", "Dehazing%26Deraining/GridFormer_Outdoor-Rain.yml", None),
    "raindrop": ("1LiS_Z-RLrJhvhuOtAeEpSArRXS5-ZUPw", "Raindrop_Removal/GridFormer_RainDrop.yml", None),
    "haze4k": ("1M72ffFh1AsFhAXTvBobBl9gCFNeRoUj5", "Dehazing/Haze4K/GridFormer_Haze4K.yml", None),
    "sots_indoor": ("1GDCOCoKfsu2ytQ01DM2MTl6TyKVEB3LD", "Dehazing/SOTS-Indoor/GridFormer_SOTS-Indoor.yml", None),
    "snow100k": ("1gC6jTSizxEZBKEqIdM01Yw-se2pNtfNx", "Desonwing/GridFormer_Snow100K.yml", None),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_text(url: str, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}. Use another output directory.")
    with urlopen(Request(url, headers={"User-Agent": "GridFormer-Mobile-BTL/1"}), timeout=60) as response:
        content = response.read()
    if len(content) < 100 or b"<html" in content[:100].lower():
        raise ValueError(f"Unexpected source response from {url}")
    target.write_bytes(content)


def inspect_checkpoint(path: Path, expected_bytes: int | None = EXPECTED_BYTES) -> dict:
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"Checkpoint size {path.stat().st_size:,} != verified official size {expected_bytes:,}. It may be incomplete or changed.")
    # torch.save stores ZIP archives. No pickle is loaded or executed here.
    if not zipfile.is_zipfile(path):
        raise ValueError("Expected a PyTorch ZIP checkpoint, received another file format.")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not any(name.endswith("/data.pkl") for name in names):
            raise ValueError("Archive does not contain PyTorch data.pkl.")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP CRC validation failed: {bad}")
    return {"bytes": path.stat().st_size, "sha256": sha256(path), "zip_crc_passed": True, "entries": len(names)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="multi_weather")
    parser.add_argument("--output-dir", type=Path, default=Path("models/source"))
    parser.add_argument("--inspect-only", type=Path, help="Validate an existing official checkpoint without downloading")
    args = parser.parse_args()
    file_id, config, expected_bytes = VARIANTS[args.variant]
    if args.inspect_only:
        print(json.dumps(inspect_checkpoint(args.inspect_only, expected_bytes), indent=2))
        return 0
    try:
        import gdown
    except ImportError:
        parser.error("Install download dependencies: python -m pip install -r tools/requirements-download.txt")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "net_g_best.pth"
    if checkpoint.exists() or (directory / "download_manifest.json").exists():
        raise FileExistsError("Output directory already has downloaded artifacts. Inspect them or choose another directory.")
    fetch_text(SOURCE_URL, directory / "GridFormer_arch.py")
    config_file = directory / config.rsplit("/", 1)[1]
    fetch_text(f"{CONFIG_ROOT}/{config}", config_file)
    partial = directory / "net_g_best.pth.partial"
    if partial.exists():
        raise FileExistsError(f"Refusing to reuse an unverified partial download: {partial}")
    result = gdown.download(id=file_id, output=str(partial), quiet=False)
    if not result:
        raise RuntimeError("Google Drive did not return a checkpoint. Download manually using the official folder link.")
    validation = inspect_checkpoint(partial, expected_bytes)
    partial.replace(checkpoint)
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "https://github.com/TaoWangzj/GridFormer",
        "source_commit": COMMIT,
        "checkpoint_drive_id": file_id,
        "variant": args.variant,
        "checkpoint": validation,
        "architecture_sha256": sha256(directory / "GridFormer_arch.py"),
        "config_sha256": sha256(config_file),
        "strict_pytorch_load_verified": False,
        "tflite_conversion_verified": False,
    }
    (directory / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"DOWNLOAD FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)
