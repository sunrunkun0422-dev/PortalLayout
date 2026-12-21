"""Prepare the published 2D-3D-S pairs for the upstream PolyLayout loader."""
import hashlib
import json
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data/PortalLayout-2D3DS-v1/official_two"
RUN = ROOT / "experiments/stanford_comparison/run"
SOURCE = ROOT / "experiments/polylayout_gap_diagnosis"
PAIRS = ROOT.parent / "PolyLayout/pixloc/pixlib/datasets/2d3ds/images_test.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


def pairs(area):
    rooms = [r for r in json.loads(PAIRS.read_text()) if r["scene"].split(":")[0] == area]
    data = json.loads((INDEX / (area + ".json")).read_text())
    inputs = {r["uid"]: r for r in data["observations"]}
    assert data["mode"] == "official_two" and len(inputs) == len(rooms) * 2 > 0
    seen = set()
    for room in rooms:
        assert len(room["images"]) == 2
        for name in room["images"]:
            uid = name.split("_")[1]
            rec = inputs[uid]
            assert uid not in seen and area + ":" + rec["room"] == room["scene"]
            assert rec["archive"] == area + "_no_xyz.tar"
            seen.add(uid)
    return rooms, inputs


def prepare(area, workers=3):
    sys.path.insert(0, str(SOURCE))
    from cutter import create_perspective_views
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    rooms, inputs = pairs(area)
    folder = RUN / "views" / area / "persp"
    folder.mkdir(exist_ok=True, parents=True)
    archive = SOURCE / "vendor/line_segments_2d3ds.zip"
    manifest = folder / "inputs.json"
    signature = dict(rooms=rooms, images_sha256=sha(PAIRS.read_bytes()),
                     index_sha256=sha((INDEX / (area + ".json")).read_bytes()),
                     lines_archive_sha256=sha(archive.read_bytes()))
    names = [name for room in rooms for name in room["perspective_images"]]
    if manifest.exists() and any(json.loads(manifest.read_text())[k] != v for k,v in signature.items()):
        raise ValueError("Changed inputs in " + area)

    def cut(name):
        rec = inputs[name.split("_")[1]]
        with (ROOT.parent / "2D-3D-Semantics" / rec["archive"]).open("rb") as stream:
            stream.seek(rec["offset"])
            raw = stream.read(rec["length"])
        assert sha(raw) == rec["sha256"]
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            image = Path(temp) / name
            pose = Path(temp) / "pose.json"
            image.write_bytes(raw)
            pose.write_text(json.dumps({"camera_rt_matrix": rec["camera_rt_matrix"]}))
            create_perspective_views(image, pose, folder)

    lines = folder / "rgb/line_segments.npz"
    if not manifest.exists():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(cut, [n for r in rooms for n in r["images"]]))
        with zipfile.ZipFile(archive) as z:
            entry, = [k for k in z.namelist() if k.endswith(f"{area}/persp/rgb/line_segments.npz")]
            lines.write_bytes(z.read(entry))
    with np.load(lines) as data:
        assert set(names) <= set(data.files)
    assert len(set(names)) == len(rooms)*8
    hashes = {name: sha((folder / "rgb" / name).read_bytes()) for name in names}
    poses = [n.replace("rgb.jpg", "pose.json") for n in names]
    hashes.update({n: sha((folder / "pose" / n).read_bytes()) for n in poses})
    hashes[lines.name] = sha(lines.read_bytes())
    signature["sha256"] = hashes
    if manifest.exists():
        assert json.loads(manifest.read_text()) == signature
    else:
        write(manifest, signature)
    print(area, len(rooms), len(names), "verified", flush=True)
