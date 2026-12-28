"""Fetch reproducible sample (input, gt) image pairs from the official GridFormer paper test splits.

Uses HTTP Range requests against Hugging Face LFS archives so only the selected
sample pairs are downloaded rather than multi-gigabyte archives.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

from PIL import Image


class RangeReader(io.RawIOBase):
    def __init__(self, url: str) -> None:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "GridRestore-PaperSamples/1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.url = resp.geturl()
            self.length = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.length + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self.pos

    def read(self, count: int = -1) -> bytes:
        count = self.length - self.pos if count < 0 else min(count, self.length - self.pos)
        if count <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={self.pos}-{self.pos + count - 1}",
                "User-Agent": "GridRestore-PaperSamples/1",
            },
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            if resp.status not in (200, 206):
                raise RuntimeError(f"Unexpected HTTP status {resp.status} for {self.url}")
            data = resp.read()
        self.pos += len(data)
        return data


ARCHIVES = {
    "raindrop": {
        "dataset": "RainDrop (test_a)",
        "paper_config": "options/test/GridFormer/Raindrop_Removal/GridFormer_RainDrop.yml",
        "repo": "https://huggingface.co/datasets/lime-j/AllWeather",
        "url": "https://huggingface.co/datasets/lime-j/AllWeather/resolve/main/test/RainDrop-test_a.zip",
        "input_prefix": "test/RainDrop-test_a/input/",
        "gt_prefix": "test/RainDrop-test_a/gt/",
    },
    "outdoor_rain": {
        "dataset": "Outdoor-Rain (test1)",
        "paper_config": "options/test/GridFormer/Dehazing&Deraining/GridFormer_Outdoor-Rain.yml",
        "repo": "https://huggingface.co/datasets/lime-j/AllWeather",
        "url": "https://huggingface.co/datasets/lime-j/AllWeather/resolve/main/test/Outdoor-Rain-Test1.zip",
        "input_prefix": "test/Outdoor-Rain-Test1/input/",
        "gt_prefix": "test/Outdoor-Rain-Test1/gt/",
    },
    "snow100k_s": {
        "dataset": "Snow100K-S",
        "paper_config": "options/test/GridFormer/Desonwing/GridFormer_Snow100K.yml",
        "repo": "https://huggingface.co/datasets/lime-j/AllWeather",
        "url": "https://huggingface.co/datasets/lime-j/AllWeather/resolve/main/test/Snow100K-S.zip",
        "input_prefix": "test/Snow100K-S/input/",
        "gt_prefix": "test/Snow100K-S/gt/",
    },
    "snow100k_l": {
        "dataset": "Snow100K-L",
        "paper_config": "options/test/GridFormer/Desonwing/GridFormer_Snow100K.yml",
        "repo": "https://huggingface.co/datasets/lime-j/AllWeather",
        "url": "https://huggingface.co/datasets/lime-j/AllWeather/resolve/main/test/Snow100K-L.zip",
        "input_prefix": "test/Snow100K-L/input/",
        "gt_prefix": "test/Snow100K-L/gt/",
    },
    "sots_indoor": {
        "dataset": "RESIDE SOTS-Indoor",
        "paper_config": "options/test/GridFormer/Dehazing/SOTS-Indoor/GridFormer_SOTS-Indoor.yml",
        "repo": "https://huggingface.co/datasets/desonglll/reside-SOTS",
        "url": "https://huggingface.co/datasets/desonglll/reside-SOTS/resolve/main/SOTS.zip",
        "input_prefix": "SOTS/indoor/hazy/",
        "gt_prefix": "SOTS/indoor/gt/",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pick_even_distinct(names: list[str], count: int, key_fn=None, exclude_keys: set[str] | None = None) -> list[str]:
    exclude_keys = exclude_keys or set()
    by_key: dict[str, str] = {}
    for name in sorted(names):
        key = key_fn(name) if key_fn else name
        if key in exclude_keys or key in by_key:
            continue
        by_key[key] = name
    keys = list(by_key.keys())
    if len(keys) < count:
        raise RuntimeError(f"Requested {count} distinct items, only {len(keys)} available")
    step = max(1, len(keys) // (count + 1))
    indices = [min(len(keys) - 1, step * (i + 1)) for i in range(count)]
    return [by_key[keys[idx]] for idx in indices]


def save_pair(
    zf: zipfile.ZipFile,
    archive_key: str,
    task_group: str,
    model_id: str,
    input_member: str,
    gt_member: str,
    sample_id: str,
    out_root: Path,
) -> dict:
    in_bytes = zf.read(input_member)
    gt_bytes = zf.read(gt_member)

    in_img = Image.open(io.BytesIO(in_bytes)).convert("RGB")
    gt_img = Image.open(io.BytesIO(gt_bytes)).convert("RGB")

    in_ext = Path(input_member).suffix.lower() or ".png"
    gt_ext = Path(gt_member).suffix.lower() or ".png"

    in_rel = Path(task_group) / "input" / f"{sample_id}{in_ext}"
    gt_rel = Path(task_group) / "gt" / f"{sample_id}{gt_ext}"
    (out_root / in_rel).parent.mkdir(parents=True, exist_ok=True)
    (out_root / gt_rel).parent.mkdir(parents=True, exist_ok=True)
    (out_root / in_rel).write_bytes(in_bytes)
    (out_root / gt_rel).write_bytes(gt_bytes)

    meta = ARCHIVES[archive_key]
    return {
        "id": sample_id,
        "taskGroup": task_group,
        "recommendedModel": model_id,
        "sourceDataset": meta["dataset"],
        "paperConfig": meta["paper_config"],
        "sourceRepo": meta["repo"],
        "archiveUrl": meta["url"],
        "archiveInputPath": input_member,
        "archiveGtPath": gt_member,
        "inputFile": in_rel.as_posix(),
        "gtFile": gt_rel.as_posix(),
        "inputSize": list(in_img.size),
        "gtSize": list(gt_img.size),
        "sizeMatches": list(in_img.size) == list(gt_img.size),
        "inputSha256": sha256_bytes(in_bytes),
        "gtSha256": sha256_bytes(gt_bytes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("test/paper-samples"))
    parser.add_argument("--count", type=int, default=3, help="Sample pairs per task group")
    args = parser.parse_args()

    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    used_scenes: dict[str, set[str]] = {}

    # 1. RainDrop test_a (3 samples) + reserve 1 distinct sample for multi_weather
    print("[1/5] Reading RainDrop-test_a.zip...", flush=True)
    with zipfile.ZipFile(RangeReader(ARCHIVES["raindrop"]["url"])) as zf:
        in_prefix = ARCHIVES["raindrop"]["input_prefix"]
        gt_prefix = ARCHIVES["raindrop"]["gt_prefix"]
        inputs = [n for n in zf.namelist() if n.startswith(in_prefix) and not n.endswith("/")]
        picked = pick_even_distinct(inputs, args.count + 1)
        for idx, member in enumerate(picked[: args.count], 1):
            fname = Path(member).name
            records.append(
                save_pair(zf, "raindrop", "raindrop", "gridformer_raindrop", member, gt_prefix + fname, f"raindrop_{idx:02d}_{Path(fname).stem}", out_root)
            )
        mw_member = picked[args.count]
        mw_fname = Path(mw_member).name
        records.append(
            save_pair(zf, "raindrop", "multi_weather", "gridformer", mw_member, gt_prefix + mw_fname, f"mw_raindrop_{Path(mw_fname).stem}", out_root)
        )

    # 2. Outdoor-Rain test1 (3 distinct scenes) + 1 distinct scene for multi_weather
    print("[2/5] Reading Outdoor-Rain-Test1.zip...", flush=True)
    with zipfile.ZipFile(RangeReader(ARCHIVES["outdoor_rain"]["url"])) as zf:
        in_prefix = ARCHIVES["outdoor_rain"]["input_prefix"]
        gt_prefix = ARCHIVES["outdoor_rain"]["gt_prefix"]
        inputs = [n for n in zf.namelist() if n.startswith(in_prefix) and not n.endswith("/")]
        scene_key = lambda p: "_".join(Path(p).stem.split("_")[:2])
        picked = pick_even_distinct(inputs, args.count + 1, key_fn=scene_key)
        for idx, member in enumerate(picked[: args.count], 1):
            fname = Path(member).name
            records.append(
                save_pair(zf, "outdoor_rain", "outdoor_rain", "gridformer_outdoor_rain", member, gt_prefix + fname, f"outdoor_rain_{idx:02d}_{Path(fname).stem}", out_root)
            )
        mw_member = picked[args.count]
        mw_fname = Path(mw_member).name
        records.append(
            save_pair(zf, "outdoor_rain", "multi_weather", "gridformer", mw_member, gt_prefix + mw_fname, f"mw_outdoor_rain_{Path(mw_fname).stem}", out_root)
        )

    # 3. SOTS-Indoor (3 distinct scenes, prefer haze level _10.png if available)
    print("[3/5] Reading SOTS.zip (indoor)...", flush=True)
    with zipfile.ZipFile(RangeReader(ARCHIVES["sots_indoor"]["url"])) as zf:
        in_prefix = ARCHIVES["sots_indoor"]["input_prefix"]
        gt_prefix = ARCHIVES["sots_indoor"]["gt_prefix"]
        all_names = set(zf.namelist())
        hazy_all = [n for n in all_names if n.startswith(in_prefix) and not n.endswith("/")]
        # Prefer strong haze variant (_10.png) per scene for clearer visual comparison
        preferred = [n for n in hazy_all if Path(n).stem.endswith("_10")] or hazy_all
        scene_key = lambda p: Path(p).stem.split("_")[0]
        picked = pick_even_distinct(preferred, args.count, key_fn=scene_key)
        for idx, member in enumerate(picked, 1):
            scene = scene_key(member)
            gt_member = f"{gt_prefix}{scene}.png"
            if gt_member not in all_names:
                raise RuntimeError(f"Missing GT {gt_member} for {member}")
            records.append(
                save_pair(zf, "sots_indoor", "sots_indoor", "gridformer_sots_indoor", member, gt_member, f"sots_indoor_{idx:02d}_{Path(member).stem}", out_root)
            )

    # 4. Snow100K-S (3 distinct scenes for snow100k)
    print("[4/5] Reading Snow100K-S.zip...", flush=True)
    with zipfile.ZipFile(RangeReader(ARCHIVES["snow100k_s"]["url"])) as zf:
        in_prefix = ARCHIVES["snow100k_s"]["input_prefix"]
        gt_prefix = ARCHIVES["snow100k_s"]["gt_prefix"]
        inputs = [n for n in zf.namelist() if n.startswith(in_prefix) and not n.endswith("/")]
        scene_key = lambda p: Path(p).stem.rsplit("_", 1)[0]
        picked = pick_even_distinct(inputs, args.count, key_fn=scene_key)
        used_scenes["snow"] = {scene_key(m) for m in picked}
        for idx, member in enumerate(picked, 1):
            fname = Path(member).name
            records.append(
                save_pair(zf, "snow100k_s", "snow100k", "gridformer_snow100k", member, gt_prefix + fname, f"snow100k_s_{idx:02d}_{Path(fname).stem}", out_root)
            )

    # 5. Snow100K-L (1 distinct scene for multi_weather, completing the 3-weather Multi-Weather test set)
    print("[5/5] Reading Snow100K-L.zip (for multi_weather)...", flush=True)
    with zipfile.ZipFile(RangeReader(ARCHIVES["snow100k_l"]["url"])) as zf:
        in_prefix = ARCHIVES["snow100k_l"]["input_prefix"]
        gt_prefix = ARCHIVES["snow100k_l"]["gt_prefix"]
        inputs = [n for n in zf.namelist() if n.startswith(in_prefix) and not n.endswith("/")]
        scene_key = lambda p: Path(p).stem.rsplit("_", 1)[0]
        picked = pick_even_distinct(inputs, 1, key_fn=scene_key, exclude_keys=used_scenes.get("snow"))
        member = picked[0]
        fname = Path(member).name
        records.append(
            save_pair(zf, "snow100k_l", "multi_weather", "gridformer", member, gt_prefix + fname, f"mw_snow100k_l_{Path(fname).stem}", out_root)
        )

    manifest = {
        "schemaVersion": 1,
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Official GridFormer paper test split samples for on-device restoration demonstration (Option A). These paired restoration images do not have COCO detection/segmentation labels.",
        "paperRepository": "https://github.com/TaoWangzj/GridFormer",
        "paperCommit": "d0ec11c2bf3bb0f09e00059006523c4c44c535a0",
        "totalPairs": len(records),
        "samples": records,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Saved {len(records)} pairs to {out_root} and wrote {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
