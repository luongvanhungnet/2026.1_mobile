"""Build and run the three Android benchmark cases, then export results and images."""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile
import hashlib

from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "vn.edu.gridrestore"
RUNNER = PACKAGE + ".test/androidx.test.runner.AndroidJUnitRunner"
TEST_CLASS = PACKAGE + ".BenchmarkDeviceTest"
MODELS = ("gpu_conv", "yolo_detect", "gridformer")
APK = ROOT / "app/build/outputs/apk/debug/app-debug.apk"
TEST_APK = ROOT / "app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk"


def command(args, timeout=60):
    return subprocess.check_output(args, cwd=ROOT, stderr=subprocess.PIPE, timeout=timeout)


def report_name(model):
    if model == "gridformer":
        return "benchmark.json"
    return f"benchmark-{model}.json"


def validate_report(report, model, expected_hash):
    if report.get("restorationModel") != model or report["models"][model]["sha256"] != expected_hash:
        raise ValueError(f"{model}: benchmark report identifies a different model or model file")
    cases = {case["requestedBackend"]: case for case in report["cases"]}
    if set(cases) != {"CPU", "GPU"} or cases["CPU"]["status"] != "measured":
        raise ValueError(f"{model}: missing CPU measurement or GPU attempt")
    for case in cases.values():
        if case["status"] == "unavailable" and case is cases["GPU"] and case.get("reason"):
            continue
        samples = case.get("samplesMs", [])
        if (case["status"] != "measured" or case.get("warmups") != 5 or case.get("runs") != 50
                or len(samples) != 50 or not all(math.isfinite(x) and x >= 0 for x in samples)
                or not math.isclose(sum(samples) / 50, case["meanMs"], rel_tol=1e-9)):
            raise ValueError(f"{model}: incomplete or inconsistent 5+50 result")
    return cases


def make_comparison(output, report):
    with Image.open(output / "benchmark-gridformer-before.png") as im:
        before = im.convert("RGB")
    with Image.open(output / "benchmark-gridformer-after.png") as im:
        after = im.convert("RGB")
    if before.size != after.size:
        raise ValueError("GridFormer comparison images have different sizes")
    w, h = before.size
    gap, top, scale = 16, 46, 2
    canvas = Image.new("RGB", (2 * w * scale + 3 * gap, h * scale + top + gap), "#14212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    for index, (label, image) in enumerate((("Before restoration", before), ("After restoration", after))):
        x = gap + index * (w * scale + gap)
        draw.text((x, 10), label, font=font, fill="white")
        canvas.paste(image.resize((w * scale, h * scale), Image.Resampling.NEAREST), (x, top))
    canvas.save(output / "gridformer-before-after.png")
    delta = ImageChops.difference(before, after)
    bands = delta.split()
    peak = ImageChops.lighter(ImageChops.lighter(bands[0], bands[1]), bands[2])
    stats = {"inputSha256": report["inputPngSha256"], "size": [w, h],
             "changedPixelsAtLeast3Percent": 100 * sum(peak.histogram()[3:]) / (w * h)}
    (output / "comparison.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


class Android:
    def __init__(self, serial):
        self.prefix = ["adb", "-s", serial]

    def run(self, *args, timeout=60):
        return command(self.prefix + list(args), timeout=timeout)

    def private(self, filename):
        return self.run("exec-out", "run-as", PACKAGE, "cat", f"files/{filename}")

    def instrument(self, method, options, log):
        args = self.prefix + ["shell", "am", "instrument", "-w", "-e", "class", f"{TEST_CLASS}#{method}"]
        for name, value in options.items():
            args.extend(("-e", name, value))
        print("Running", method, options, flush=True)
        with log.open("w", encoding="utf-8") as handle:
            with subprocess.Popen(args + [RUNNER], cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    handle.write(line)
                    handle.flush()
                status = proc.wait()
        if status or "OK (1 test)" not in log.read_text(encoding="utf-8"):
            raise RuntimeError(f"Android instrumentation failed. See {log}")

    def nodes(self):
        remote = "/sdcard/gridrestore-benchmark-ui.xml"
        self.run("shell", "uiautomator", "dump", remote)
        return list(ET.fromstring(self.run("shell", "cat", remote)).iter("node"))

    def capture_ui(self, output):
        self.run("shell", "input", "keyevent", "KEYCODE_WAKEUP")
        self.run("shell", "am", "start", "-W", "-n", PACKAGE + "/.MainActivity")
        tab = next(n for n in self.nodes() if n.get("text") == "Hiệu năng")
        x1, y1, x2, y2 = map(int, re.findall(r"\d+", tab.attrib["bounds"]))
        self.run("shell", "input", "tap", str((x1 + x2) // 2), str((y1 + y2) // 2))
        screen = re.findall(rb"(\d+)x(\d+)", self.run("shell", "wm", "size"))[-1]
        width, height = map(int, screen)
        targets = {"Chạy hoàn toàn trên GPU": "gpu-full", "Chạy kết hợp GPU và CPU": "gpu-mixed",
                   "GPU không chạy được": "gpu-unavailable"}
        pending = set(targets)
        for _ in range(12):
            texts = {node.get("text") for node in self.nodes()}
            for title in texts & pending:
                (output / f"screen-{targets[title]}.png").write_bytes(self.run("exec-out", "screencap", "-p"))
                pending.remove(title)
            if not pending:
                return
            self.run("shell", "input", "swipe", str(width // 2), str(height * 4 // 5),
                     str(width // 2), str(height * 2 // 5), "480")
        raise RuntimeError(f"Missing app evidence for: {', '.join(sorted(pending))}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="ADB serial. Optional when exactly one Android device is connected.")
    parser.add_argument("--java-home", type=Path, help="JDK directory used by Gradle.")
    parser.add_argument("--skip-build", action="store_true", help="Use the already-built debug and instrumentation APKs.")
    parser.add_argument("--reuse-gridformer", action="store_true", help="Reuse an on-device 5+50 result for the same GridFormer.")
    parser.add_argument("--wait-gridformer", action="store_true", help="Wait for an active legacy GridFormer benchmark before installing.")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/validation/device/android-benchmark")
    parser.add_argument("--reports", type=Path, default=ROOT / "test/reports")
    args = parser.parse_args()
    if args.wait_gridformer and not args.reuse_gridformer:
        parser.error("--wait-gridformer requires --reuse-gridformer")
    if not shutil.which("adb"):
        parser.error("ADB is not on PATH")
    serials = [line.split()[0] for line in command(["adb", "devices"]).decode().splitlines()[1:]
               if len(line.split()) >= 2 and line.split()[1] == "device"]
    serial = args.serial or (serials[0] if len(serials) == 1 else None)
    if serial not in serials:
        parser.error(f"Choose a connected device with --serial. Available devices: {serials}")
    phone = Android(serial)
    output, reports = args.output.resolve(), args.reports.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        if not (ROOT / "app/src/main/assets/models/manifest.json").is_file():
            subprocess.run([sys.executable, str(ROOT / "tools/bundle_assets.py")], cwd=ROOT, check=True)
        env = os.environ.copy()
        if args.java_home:
            env["JAVA_HOME"] = str(args.java_home.resolve())
        wrapper = ROOT / ("gradlew.bat" if os.name == "nt" else "gradlew")
        subprocess.run([str(wrapper), ":app:testDebugUnitTest", ":app:lintDebug",
                        ":app:assembleDebug", ":app:assembleDebugAndroidTest", "--console=plain"],
                       cwd=ROOT, env=env, check=True)
    if not APK.is_file() or not TEST_APK.is_file():
        raise FileNotFoundError("Build requires both the app and Android instrumentation APKs")
    with ZipFile(APK) as archive:
        manifest = json.loads(archive.read("assets/models/manifest.json"))["models"]
        hashes = {name: manifest[name]["sha256"] for name in ("gridformer", "yolo_detect")}
        hashes["gpu_conv"] = hashlib.sha256(archive.read("assets/benchmark/gpu_conv.tflite")).hexdigest()

    if args.wait_gridformer:
        last = ""
        deadline = time.monotonic() + 5400
        while time.monotonic() < deadline:
            status = phone.private("device-progress.txt").decode().strip()
            if status != last:
                print(status, flush=True)
                last = status
            if status.startswith("DONE: CPU/GPU benchmark") or status.startswith("DONE: gridformer"):
                time.sleep(5)
                break
            time.sleep(15)
        else:
            raise TimeoutError("The active GridFormer benchmark did not complete")
    if args.reuse_gridformer:
        validate_report(json.loads(phone.private("benchmark.json")), "gridformer", hashes["gridformer"])

    for apk in (APK, TEST_APK):
        print(phone.run("install", "-r", str(apk), timeout=480).decode(), flush=True)
    models = MODELS[:-1] if args.reuse_gridformer else MODELS
    phone.instrument("benchmarkOnlyWhenExplicitlyRequested",
                     {"runBenchmark": "true", "benchmarkModels": ",".join(models)}, output / "benchmark.log")
    measured = {}
    for model in MODELS:
        raw = phone.private(report_name(model))
        report = json.loads(raw)
        cases = validate_report(report, model, hashes[model])
        (reports / f"benchmark-{model.replace('_', '-')}-redmi.json").write_bytes(raw)
        measured[model] = cases
        print(model, report["gpuClassification"], {
            key: value.get("meanMs") for key, value in cases.items()}, flush=True)

    phone.instrument("saveGridFormerBenchmarkComparison", {"saveBenchmarkComparison": "true"},
                     output / "comparison-device-test.log")
    for stage in ("before", "after"):
        filename = f"benchmark-gridformer-{stage}.png"
        (output / filename).write_bytes(phone.private(filename))
    make_comparison(output, json.loads(phone.private("benchmark.json")))

    expected = {"gpu_conv": "GPU_FULL", "yolo_detect": "GPU_MIXED", "gridformer": "UNAVAILABLE"}
    actual = {model: cases["GPU"].get("placement", {}).get("classification", "UNAVAILABLE")
              for model, cases in measured.items()}
    if actual != expected:
        raise RuntimeError(f"Reports saved to {reports}. Expected {expected}, observed {actual}")
    phone.capture_ui(output)
    print(f"Reports in {reports}\nAndroid evidence in {output}", flush=True)


if __name__ == "__main__":
    main()

