"""Build a 5-image labelled test ZIP (1 scene x 5 weather types) and run on-device
GridFormer + YOLO Detection & Segmentation mAP evaluation on Android via ADB.

Usage examples:
  # Create test/datasets/GridRestore-test-5.zip only (for manual import in app):
  python tools/run_android_eval_5.py --build-zip-only

  # Run full 5-image evaluation on a connected Android phone:
  python tools/run_android_eval_5.py

  # Specify device serial, scene id (285, 724, or 776), or skip APK install:
  python tools/run_android_eval_5.py --serial ad463c39 --scene-id 724 --skip-install
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "vn.edu.gridrestore"
RUNNER = f"{PACKAGE}.test/androidx.test.runner.AndroidJUnitRunner"
TEST_METHOD = f"{PACKAGE}.DeviceWorkflowTest#testRealModelWorkflow"
REMOTE_ZIP = "/data/local/tmp/gridrestore-test.zip"

DEFAULT_SOURCE_ZIP = ROOT / "test/datasets/GridRestore-test-15.zip"
DEFAULT_OUTPUT_ZIP = ROOT / "test/datasets/GridRestore-test-5.zip"

APK_CANDIDATES = (
    ROOT / "app/build/outputs/apk/debug/app-debug.apk",
    ROOT / "dist/GridRestore-debug.apk",
)
TEST_APK_CANDIDATES = (
    ROOT / "app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk",
    ROOT / "dist/GridRestore-androidTest.apk",
)
REQUIRED_DEGRADATIONS = ("rain", "haze", "rain_haze", "snow", "multi_weather")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_5_image_zip(source_zip: Path, output_zip: Path, scene_id: str) -> dict:
    if not source_zip.is_file():
        raise FileNotFoundError(f"Source dataset ZIP not found: {source_zip}")

    with zipfile.ZipFile(source_zip, "r") as zin:
        manifest = json.loads(zin.read("manifest.json").decode("utf-8"))
        suffix = f"_{scene_id}"
        selected = [im for im in manifest["images"] if im["id"].endswith(suffix)]
        found_degradations = {im["degradation"] for im in selected}
        if len(selected) != 5 or found_degradations != set(REQUIRED_DEGRADATIONS):
            available = sorted({im["id"].rsplit("_", 1)[-1] for im in manifest["images"]})
            raise ValueError(
                f"Scene '{scene_id}' does not have all 5 degradations {REQUIRED_DEGRADATIONS}. "
                f"Available scenes in {source_zip.name}: {available}"
            )

        new_manifest = dict(manifest)
        new_manifest["name"] = f"COCO val2017 · 5 weather tasks · scene {scene_id} (5 images)"
        new_manifest["images"] = selected
        if isinstance(new_manifest.get("provenance"), dict):
            prov = dict(new_manifest["provenance"])
            prov["subsetOf"] = source_zip.name
            prov["selectedSceneId"] = scene_id
            prov["imageCount"] = len(selected)
            if isinstance(prov.get("images"), list):
                prov["images"] = [
                    img for img in prov["images"] if str(img.get("cocoImageId")) == str(scene_id)
                ]
            new_manifest["provenance"] = prov

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        copied_files: set[str] = set()
        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr(
                "manifest.json",
                json.dumps(new_manifest, ensure_ascii=False, indent=2) + "\n",
            )
            for item in selected:
                for key in ("file", "cleanFile"):
                    rel = item.get(key)
                    if rel and rel not in copied_files and rel in zin.namelist():
                        zout.writestr(rel, zin.read(rel))
                        copied_files.add(rel)

    info = {
        "zip": str(output_zip),
        "sceneId": scene_id,
        "imageCount": len(selected),
        "degradations": [im["degradation"] for im in selected],
        "annotationsPerImage": len(selected[0]["annotations"]),
        "sha256": sha256_file(output_zip),
    }
    print(f"Created 5-image test ZIP: {output_zip} (scene={scene_id}, sha256={info['sha256'][:12]}...)", flush=True)
    return info


def detect_serial(explicit_serial: str | None) -> str:
    if explicit_serial:
        return explicit_serial
    out = subprocess.check_output(["adb", "devices"], text=True, encoding="utf-8", errors="replace")
    devices = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    if not devices:
        raise RuntimeError("No connected Android device found via 'adb devices'. Connect a phone with USB debugging enabled.")
    if len(devices) > 1:
        raise RuntimeError(f"Multiple devices connected: {devices}. Pass --serial <id> explicitly.")
    return devices[0]


def pick_apk(candidates: tuple[Path, ...], label: str) -> Path:
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {label} in {[str(p) for p in candidates]}. Build APKs first with gradlew.")


def adb_run(serial: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["adb", "-s", serial, *args]
    return subprocess.run(cmd, cwd=ROOT, check=check)


def run_instrumentation(serial: str, log_path: Path) -> None:
    cmd = [
        "adb", "-s", serial, "shell", "am", "instrument", "-w",
        "-e", "class", TEST_METHOD,
        "-e", "runBenchmark", "false",
        RUNNER,
    ]
    print("Running on-device evaluation (GridFormer + YOLO Detection + YOLO Segmentation)...", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        with subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            status = proc.wait()
    content = log_path.read_text(encoding="utf-8")
    if status != 0 or "OK (1 test)" not in content:
        raise RuntimeError(f"Android instrumentation failed (exit={status}). See {log_path}")


def fetch_results(serial: str, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = ["adb", "-s", serial, "exec-out", "run-as", PACKAGE]

    for name in (
        "evaluation.json",
        "device-validation.json",
        "edge-size-validation.json",
        "device-progress.txt",
        "input.png",
        "restored.png",
    ):
        res = subprocess.run(base + ["cat", f"files/{name}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        valid = res.returncode == 0 and not res.stdout.startswith(b"cat: ")
        if valid and name.endswith(".json"):
            try:
                json.loads(res.stdout)
            except ValueError:
                valid = False
        if valid and name.endswith(".png"):
            valid = res.stdout.startswith(b"\x89PNG\r\n\x1a\n")
        if valid:
            (output_dir / name).write_bytes(res.stdout)

    archive = subprocess.run(base + ["tar", "-cf", "-", "files/evaluation-images"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if archive.returncode == 0 and not archive.stdout.startswith(b"tar:"):
        img_dir = output_dir / "evaluation-images"
        img_dir.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            for item in tar.getmembers():
                if not item.isfile():
                    continue
                rel = PurePosixPath(item.name)
                if rel.is_absolute() or ".." in rel.parts or not re.fullmatch(r"sample_\d+\.png", rel.name):
                    continue
                extracted = tar.extractfile(item)
                if extracted is None:
                    continue
                raw = extracted.read()
                if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                    (img_dir / rel.name).write_bytes(raw)

    eval_path = output_dir / "evaluation.json"
    if not eval_path.is_file():
        raise RuntimeError(f"evaluation.json was not pulled from device {serial}")
    return json.loads(eval_path.read_text(encoding="utf-8"))


def print_summary(report: dict) -> None:
    device = report.get("device", {})
    print("\n=== ON-DEVICE YOLO mAP EVALUATION SUMMARY (5 IMAGES) ===")
    print(f"Device: {device.get('manufacturer', '')} {device.get('model', '')} (Android {device.get('release', '')}, API {device.get('sdkInt', '')}, emulator={device.get('isEmulator')})")
    print(f"Images evaluated: {report.get('imageCount')}")
    header = f"{'Degradation':<15} | {'Det mAP50:95 (B -> A)':<23} | {'Delta':>7} | {'Seg mAP50:95 (B -> A)':<23} | {'Delta':>7}"
    print(header)
    print("-" * len(header))
    for row in report.get("results", []):
        deg = row["degradation"]
        db = row["detection"]["before"]["mAP50_95"] * 100.0
        da = row["detection"]["after"]["mAP50_95"] * 100.0
        sb = row["segmentation"]["before"]["mAP50_95"] * 100.0
        sa = row["segmentation"]["after"]["mAP50_95"] * 100.0
        print(
            f"{deg:<15} | {db:6.2f}% -> {da:6.2f}%     | {da - db:+6.2f} | "
            f"{sb:6.2f}% -> {sa:6.2f}%     | {sa - sb:+6.2f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-zip", type=Path, default=DEFAULT_SOURCE_ZIP, help="Source labelled dataset ZIP (default: GridRestore-test-15.zip)")
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_OUTPUT_ZIP, help="Output 5-image dataset ZIP")
    parser.add_argument("--scene-id", default="724", help="COCO scene ID to extract (default: 724, has 4 instances; others in 15-set: 285, 776)")
    parser.add_argument("--build-zip-only", action="store_true", help="Only create the 5-image ZIP and exit")
    parser.add_argument("--serial", help="ADB device serial (auto-detected if only 1 device is connected)")
    parser.add_argument("--skip-install", action="store_true", help="Skip installing app-debug.apk and androidTest APK")
    parser.add_argument("--output-dir", type=Path, help="Directory to store pulled results (default: dist/validation/<serial>-eval-5)")
    args = parser.parse_args()

    build_5_image_zip(args.source_zip, args.output_zip, str(args.scene_id))
    if args.build_zip_only:
        return 0

    serial = detect_serial(args.serial)
    print(f"Using Android device: {serial}", flush=True)

    if not args.skip_install:
        app_apk = pick_apk(APK_CANDIDATES, "app-debug.apk")
        test_apk = pick_apk(TEST_APK_CANDIDATES, "app-debug-androidTest.apk")
        print(f"Installing {app_apk.name} and {test_apk.name}...", flush=True)
        adb_run(serial, "install", "-r", str(app_apk))
        adb_run(serial, "install", "-r", str(test_apk))

    print(f"Pushing {args.output_zip.name} to {REMOTE_ZIP}...", flush=True)
    adb_run(serial, "push", str(args.output_zip), REMOTE_ZIP)

    out_dir = args.output_dir or (ROOT / "dist" / "validation" / f"{serial}-eval-5")
    run_instrumentation(serial, out_dir / "instrumentation.log")

    report = fetch_results(serial, out_dir)
    report_copy = ROOT / "test" / "reports" / f"evaluation-5-{serial}.json"
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    report_copy.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_summary(report)
    print(f"\nSaved full evidence to: {out_dir}")
    print(f"Saved JSON report to:   {report_copy}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
