"""Audit cross-dataset eligibility and frozen frontend exposure from local metadata."""
import argparse
from collections import Counter
import json
import mmap
from pathlib import Path
import re

from experiments.polylayout_four_view.dataset import MANIFEST, PROJECT
from .common import ROOT, digest, manifest, read_room, save_json


SIBLINGS = PROJECT.parent


def _json(path):
    return json.loads(path.read_text())


def _external():
    # Both implementations use the same Stanford benchmark annotations. The
    # raw archives may have extra centers but the labels are still cuboids.
    standard = SIBLINGS / "MultiViewRoomLayout/dataset/2d3ds"
    copy = SIBLINGS / "PolyLayout/pixloc/pixlib/datasets/2d3ds"
    labels = _json(standard / "layouts_test.json")
    images = _json(standard / "images_test.json")
    if (labels != _json(copy / "layouts_test.json") or images != _json(copy / "images_test.json")
            or set(labels) != {r["scene"] for r in images}
            or not all(set(row) == {"R", "s", "t"} for row in labels.values())):
        raise ValueError("Stanford cuboid protocol changed")
    stanford = dict(archives=len(list((SIBLINGS / "2D-3D-Semantics").glob("*_no_xyz.tar"))),
                    benchmark_rooms=len(labels), benchmark_cuboids=len(labels),
                    official_panorama_count_histogram=Counter(len(row["images"]) for row in images),
                    complex_ground_truth_rooms=0,
                    note="Official benchmark selections only. No raw point-cloud labels reconstructed.")

    scenes = list((SIBLINGS / "Structured3D").glob("scene_*"))
    centers, linked = {}, 0
    for scene in scenes:
        annotation = _json(scene / "annotation_3d.json")
        floor_ids = {p["ID"] for p in annotation["planes"] if p["type"] == "floor"}
        for room in (scene / "2D_rendering").iterdir():
            pano = room / "panorama"
            rgb = pano / "full/rgb_rawlight.png"
            if not (rgb.is_file() and (pano / "camera_xyz.txt").is_file()):
                continue
            semantic, = [r for r in annotation["semantics"] if str(r["ID"]) == room.name]
            floor, = floor_ids.intersection(semantic["planeID"])
            xyz = tuple(map(float, (pano / "camera_xyz.txt").read_text().split()))
            centers.setdefault((scene.name, floor), set()).add(xyz)
            derived = SIBLINGS / "st3d_extracted_full" / scene.name / "rgb" / (room.name + "_rgb_rawlight.png")
            linked += int(derived.is_symlink() and derived.resolve() == rgb.resolve())
    structured = dict(scenes=len(scenes), distinct_floor_planes=len(centers), duplicate_links=linked,
                      registered_stations=sum(map(len, centers.values())),
                      four_center_rooms=sum(len(v) >= 4 for v in centers.values()),
                      note="Furniture and lighting variants at one location count once.")

    mp = PROJECT / "data/mp3d"
    labels = {p.stem for p in (mp / "label").glob("*.json")}
    fields = {f for name in labels for f in _json(mp / "label" / (name + ".json"))}
    if not fields <= {"cameraHeight", "layoutHeight", "layoutObj2ds", "layoutPoints",
                      "layoutWalls", "panoId", "cameraCeilingHeight", "userName"}:
        raise ValueError("Inspect new MP3D fields for camera extrinsics")
    mp3d = dict(labeled_rgb=len(labels & {p.stem for p in (mp / "image").glob("*.png")}),
                buildings=len({name.split("_")[0] for name in labels}),
                same_labels_in_sibling=labels == {p.stem for p in (SIBLINGS / "mp3d/label").glob("*.json")},
                fields=sorted(fields), verifiable_four_center_rooms=0,
                note="Per-image layout only. No registered camera extrinsics or complete-room ID.")
    return dict(stanford=stanford, structured3d=structured, mp3d=mp3d)


def _views(root):
    groups = manifest(root)
    index = {r["uid"]: r for r in map(json.loads, (MANIFEST / "room_index.jsonl").read_text().splitlines())}
    samples = {}
    with (MANIFEST / "all_rooms.jsonl").open("rb") as stream:
        for uid in groups["target_train"] + groups["target_val"] + groups["test"]:
            stream.seek(index[uid]["offset"])
            room = json.loads(stream.read(index[uid]["length"]))
            view_ids = read_room(root, uid, ["view_ids"])["view_ids"]
            samples[uid] = {room["house_id"] + "/" + room["panos"][v]["image"] for v in view_ids}
            if room["uid"] != uid or len(samples[uid]) != 4:
                raise ValueError("Mismatched frozen sample " + uid)
    return {group: {uid: samples[uid] for uid in groups[group]}
            for group in ("target_train", "target_val", "target_test", "test")}


def _overlap(groups, seen):
    known = {p.split("/")[0] for p in seen}
    summary = {}
    for group, rooms in groups.items():
        homes = {uid.split("/")[0] for uid in rooms}
        counts = [len(views & seen) for views in rooms.values()]
        summary[group] = dict(homes=len(homes), rooms=len(rooms), views=4 * len(rooms),
                              shared_homes=len(homes & known), shared_views=sum(counts),
                              rooms_any_view=sum(n > 0 for n in counts), rooms_all_views=counts.count(4))
    return summary


def _verify_list(path, expected_digest, metadata):
    """Check every RGB path in the exact pair file against the deduplicated cache."""
    if digest(path) != expected_digest or metadata["manifest"]["sha256"] != expected_digest:
        raise ValueError("Manifest fingerprint mismatch: " + str(path))
    cached = {v["relative_image_path"] for v in metadata["views"]}
    if not (metadata["complete"] and len(cached) == metadata["completed_count"] == metadata["sample_count"]):
        raise ValueError("Incomplete feature cache: " + str(path))
    if path.suffix == ".jsonl":
        with path.open() as stream:
            referenced = {r[side]["image_path"] for r in map(json.loads, stream) for side in ("view_A", "view_B")}
    else:
        # The pretty-printed 1 GB manifest has two plain image paths per pair.
        pattern = re.compile(rb'"image_[ab]"\s*:\s*"([^"]+)"')
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as content:
            referenced = {hit[1].decode() for hit in pattern.finditer(content)}
    if referenced != cached:
        raise ValueError("Training or selection cache differs from image list: " + str(path))
    return cached


def _frontend(root):
    import torch
    groups = _views(root)
    report = PROJECT / "experiments/zind_observable_v1"
    selection = _json(report / "training/selection_summary.json")
    joint = _json(report / "release_manifest.json")["weights"]["best.pt"]
    joint_path = PROJECT / joint["local_path"]
    if digest(joint_path) != joint["sha256"] or _json(root / "data_audit.json")["inputs"]["weights"] != joint["sha256"]:
        raise ValueError("Active frontend differs from the audited model")
    checkpoint = torch.load(str(joint_path), map_location="cpu")
    contract = checkpoint["data_contract"]
    if selection["manifest_sha256"] != contract["manifest_sha256"]:
        raise ValueError("Model and selection summary refer to different manifests")
    opening_path = Path(checkpoint["initialization"]["opening_head"]["path"])
    opening = torch.load(str(opening_path), map_location="cpu")
    warm_path = Path(opening["warm_start"]["path"])
    warm = torch.load(str(warm_path), map_location="cpu")
    sources, exposed = {}, set()
    for split in ("train", "val"):
        for name, model, cache in (
            ("joint", None, Path(contract["feature_caches"][split])),
            ("opening", opening, PROJECT / "checkpoints/Cross_Scene_Matcher/zind_matching_feature_cache" / split),
            ("warm_start", warm, warm_path.parent / "cache" / split),
        ):
            metadata = _json(cache / "metadata.json")
            if model is None:
                path = Path(contract["manifests"][split])
                sha = contract["manifest_sha256"][split]
            else:
                expected = model[split + "_cache_contract"]
                if any(metadata.get(k) != v for k, v in expected.items()):
                    raise ValueError("Cache contract differs for " + name)
                path = Path(expected["manifest"]["path"])
                sha = expected["manifest"]["sha256"]
            seen = _verify_list(path, sha, metadata)
            if split == "train":
                exposed.update(seen)
            sources[name + "_" + split] = dict(manifest_sha256=sha, images=len(seen),
                                                houses=len({p.split("/")[0] for p in seen}),
                                                overlap=_overlap(groups, seen))
    return dict(joint_sha256=joint["sha256"], sources=sources, train_union=_overlap(groups, exposed),
                note="Joint val is an internal monitor on official train houses. Opening and warm-start val "
                     "are model selection. Original Bi-Layout pretraining image and household membership unknown.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = dict(frontend=_frontend(args.root), external=_external())
    save_json(args.root / "transfer_audit.json", result)
    print(json.dumps(result, indent=2))
