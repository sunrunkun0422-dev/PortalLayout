"""Cache four-camera observations and proposals without reading any layout labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from . import dataset, frontend, partition

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_RUN = HERE / "runs" / "study"


def digest(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(part)
    return checksum.hexdigest()


def hashed(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))
    os.replace(f.name, path)


def selection_args(parser):
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--uid", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--garage", action="store_true", help="Use the historical four views of 0528")
    parser.add_argument("--seed", type=int, default=1, help="Sampling seed; PolyLayout seed is always 74")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")


def cases(args, ledger):
    overrides = None
    uids = args.uid
    if args.garage:
        if args.split != "test" or (uids and uids != [dataset.GARAGE]):
            raise ValueError("--garage is the 0528 test regression only")
        overrides = {dataset.GARAGE: dataset.GARAGE_VIEWS}
        uids = [dataset.GARAGE]
    for i, case in enumerate(dataset.iter_cases(args.split, args.seed, uids=uids,
                                               overrides=overrides, ledger=ledger), 1):
        yield case
        if args.limit is not None and i >= args.limit:
            break


def observation_contract(device):
    files = [Path(frontend.__file__), ROOT / "portallayout/models/cross_scene_matcher.py",
             ROOT / "portallayout/models/bi_layout.py",
             ROOT / "portallayout/geometry/candidate_local_portal_geometry.py",
             ROOT / "tools/evaluate_zind_portal_geometry_val.py"]
    return hashed([device, frontend.CHECKPOINT_SHA256, [digest(p) for p in files]])


def view_key(views):
    items = []
    for view in views:
        path = Path(view["image_path"])
        stat = path.stat()
        items.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                      view["center"], view["camera_height_m"], view["rotation"]))
    return hashed(items)


def cached_observation(views, output, contract):
    """The first local run cached both steps. Reuse its frozen RGB outputs only."""
    key = view_key(views)
    previous = {
        "a5aaaec0b75815630bd0b2948157aa48543b1e690c22f6c6e2f05e4283e283a4":
            "2c112e5c9520f6719da4999eccdc3c482384e5ec60a53a3a43435947cb361e94",
        "b763d00a9bd5e0fa260638b0426985b97f6f9ed214333f632155892a83632b1b":
            "71b7f1456c630d26f6c9dece89c0658361c64f4c21dbcb09d7eeebd71e26b683",
    }
    for cache in [contract, previous.get(contract)]:
        if cache is not None:
            path = output / "observations" / cache / (key + ".json")
            if path.is_file():
                raw = json.loads(path.read_text())
                if raw["views_hash"] != key:
                    raise ValueError("Observation/view fingerprint mismatch")
                raw["proposal"] = partition.propose(raw["observations"])
                return raw
    return None


def read_observation(views, output, device, contract):
    existing = cached_observation(views, output, contract)
    if existing is not None:
        return existing
    key = view_key(views)
    started = time.perf_counter()
    public = [{k: v[k] for k in ("image_path", "center", "camera_height_m", "rotation")} for v in views]
    observations = frontend.predict(public, device)
    result = dict(views_hash=key, observations=observations, seconds=time.perf_counter() - started)
    save(output / "observations" / contract / (key + ".json"), result)
    result["proposal"] = partition.propose(observations)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection_args(parser)
    args = parser.parse_args()
    contract = observation_contract(args.device)
    for i, case in enumerate(cases(args, []), 1):
        info = read_observation(case["views"], args.output, args.device, contract)
        print(i, case["uid"], info["proposal"]["reason"], flush=True)


if __name__ == "__main__":
    main()
