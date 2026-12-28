"""Bundle only numerically validated models and a labelled supplemental dataset."""
from pathlib import Path
import hashlib, json, shutil, zipfile

root=Path(__file__).resolve().parent.parent
exports=root/"tools/exports"
destination=root/"app/src/main/assets/models"
destination.mkdir(parents=True,exist_ok=True)
manifest={"schemaVersion":1,"models":{}}
required = ("gridformer", "yolo_detect", "yolo_segment")
variants = ("outdoor_rain", "raindrop", "haze4k", "sots_indoor", "snow100k")
present = tuple(f"gridformer_{variant}" for variant in variants
                if (exports / f"gridformer_{variant}.validation.json").is_file())
for name in (*required, *present):
    model=exports/(name+".tflite")
    validation=exports/(name+".validation.json")
    report=json.loads(validation.read_text())
    sha=hashlib.sha256(model.read_bytes()).hexdigest()
    assert report["host_cpu_validation_passed"] and report["sha256"]==sha, name
    shutil.copy2(model,destination/model.name)
    shutil.copy2(validation,destination/validation.name)
    manifest["models"][name]={"sha256":sha,"bytes":model.stat().st_size}
(destination/"manifest.json").write_text(json.dumps(manifest,indent=2))
sample_dataset = root / "test/datasets/GridRestore-test-15.zip"
shutil.copy2(sample_dataset, destination.parent / "sample-test.zip")
with zipfile.ZipFile(sample_dataset) as archive:
    for source, target in (("images/rain_285.png", "sample-input.png"),
                           ("images/multi_weather_776.png", "sample-reference.png")):
        (destination.parent / target).write_bytes(archive.read(source))
print(json.dumps(manifest,indent=2))
