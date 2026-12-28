"""Measure installed official GridFormer checkpoints on CPU or Windows DirectML."""
import argparse
import ast
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "tools/downloads"
DATA = ROOT / "tools/test-data"
ARCH = DOWNLOADS / "gridformer/GridFormer_arch.py"
MODEL_NAMES = ("gridformer", "outdoor_rain", "raindrop", "haze4k", "sots_indoor", "snow100k")
SIDE = 256

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def model_class():
    manifest = json.loads((ARCH.parent / "download_manifest.json").read_text(encoding="utf-8"))
    if digest(ARCH) != manifest["architecture_sha256"]:
        raise ValueError("GridFormer source differs from the pinned download")
    tree = ast.parse(ARCH.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module == "basicsr.utils.registry"
    )]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "GridFormer":
            node.decorator_list = []
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), str(ARCH), "exec"), namespace)
    return namespace["GridFormer"]

def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32)

def samples(rain_only):
    for path in sorted((DATA / "images").glob("*.png")):
        weather, image_id = path.stem.rsplit("_", 1)
        if rain_only and weather != "rain":
            continue
        yield path.stem, (read_image(path), read_image(DATA / "clean" / f"{image_id}.png"))

def metrics(output, clean, degraded):
    error = np.abs(output-clean)
    mask = np.max(np.abs(degraded-clean), axis=2) >= 15
    mse = float(np.square(error).mean())
    return {
        "meanAbsoluteError": float(error.mean()),
        "psnrDb": 10*math.log10(255**2/mse) if mse else None,
        "degradedRegionMae": float(error[mask].mean()) if mask.any() else None,
        "otherRegionMae": float(error[~mask].mean()) if (~mask).any() else None,
        "changedAtLeast3Percent": float(100*(np.max(np.abs(output-degraded), axis=2)>=3).mean()),
    }

def run_model(name, row, architecture, device, cases, repeats):
    directory = DOWNLOADS / name
    manifest_file = directory / "download_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    checkpoint = directory / "net_g_best.pth"
    checkpoint_hash = digest(checkpoint)
    if checkpoint_hash != manifest["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from verified download")
    start = time.perf_counter()
    network = architecture(in_channels=3,out_channels=3,dim=48,kernel_size=3,stride=2,height=3,width=6,
                           num_blocks=[1,2,4],heads=[2,4,8],attention=True,windows=4,sample_rate_trunk=[4,2,2],scale=1)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint_data["params"]
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    network.load_state_dict(state, strict=True)
    del state, checkpoint_data
    network.eval().to(device)
    row.update(checkpointSha256=checkpoint_hash, checkpointBytes=checkpoint.stat().st_size,
               sourceCommit=manifest["source_commit"], strictLoad=True,
               loadMs=(time.perf_counter()-start)*1000, images={})
    with torch.inference_mode():
        for index, (key, (degraded, clean)) in enumerate(cases.items()):
            height, width = degraded.shape[:2]
            padded = np.pad(degraded/255, ((0,SIDE-height),(0,SIDE-width),(0,0)), mode="edge")
            tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2,0,1)[None])).to(device)
            if index == 0:
                network(tensor)[-1].cpu()
            elapsed = []
            for _ in range(repeats if index == 0 else 1):
                start = time.perf_counter()
                # Copying the output back blocks until queued GPU work finishes.
                result = network(tensor)[-1].cpu()
                elapsed.append(1000*(time.perf_counter()-start))
            restored = result[0,:,:height,:width].permute(1,2,0).numpy()
            if not np.isfinite(restored).all():
                raise ValueError(f"Non-finite result on {key}")
            normal = np.floor(np.clip(restored*255,0,255)+0.5)
            boost = np.floor(np.clip(degraded+1.5*(normal-degraded),0,255)+0.5)
            row["images"][key] = {
                "dimensions": [width,height], "samplesMs": elapsed,
                "input": metrics(degraded,clean,degraded), "normal": metrics(normal,clean,degraded),
                "boost1_5": metrics(boost,clean,degraded),
            }
            if index == 0:
                row["tileTimingMs"] = {"input": key, "median": float(np.median(elapsed)),
                    "mean": float(np.mean(elapsed)), "p95": float(np.percentile(elapsed,95)),
                    "warmups": 1, "samples":elapsed}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("directml","cpu"), required=True)
    parser.add_argument("--models", choices=MODEL_NAMES, nargs="+", default=MODEL_NAMES)
    parser.add_argument("--rain-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    if args.backend == "directml":
        import torch_directml
        device = torch_directml.device()
        adapter = torch_directml.device_name(0)
    else:
        device, adapter = torch.device("cpu"), platform.processor()
    architecture = model_class()
    cases = dict(samples(args.rain_only))
    if not cases:
        raise ValueError("No supplemental weather samples found")
    report = {
        "startedUtc":datetime.now(timezone.utc).isoformat(),
        "runtime":{"backend":args.backend,"device":str(device),"adapter":adapter,
                   "cpuThreads":torch.get_num_threads(),"platform":platform.platform(),
                   "torch":str(torch.__version__),"precision":"FP32"},
        "architectureSha256":digest(ARCH),
        "protocol":{"tile":[SIDE,SIDE],"sampleCount":len(cases),"dataset":"COCO val2017 synthetic weather",
                    "timingIncludesOutputReadback":True,"operatorPlacementVerified":False},
        "models":{},
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for name in args.models:
        print("Testing",name,"on",adapter,flush=True)
        row = {}
        report["models"][name] = row
        try:
            run_model(name,row,architecture,device,cases,args.repeats)
            row["status"] = "measured"
            print(name,row["tileTimingMs"],flush=True)
        except Exception as error:
            row.update(status="failed",error=f"{type(error).__name__}: {error}")
            print(name,row["error"],flush=True)
        pending = args.output.with_suffix(".pending")
        pending.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        pending.replace(args.output)

if __name__ == "__main__":
    main()

