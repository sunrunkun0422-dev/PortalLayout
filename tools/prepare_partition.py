"""Cache only public RGB/pose features and frozen fused depths for partition transfer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

if __name__ == "__main__":
    torch.cuda.init()

import numpy as np

from experiments.polylayout_continuation import data, evaluate, visual
from experiments.polylayout_four_view import frontend, observe
from portallayout.continuation import inputs
from portallayout.continuation.inputs import old, dataset, read, save, digest, SEEDS
from portallayout.partition import ROOT
from tools.score_spatial_rooms import infer


def plan():
    groups = inputs.groups()
    with (dataset.MANIFEST.parent / "statistics/rooms.csv").open() as f:
        rows = {row["uid"]: row for row in csv.DictReader(f)}
    source = [u for u in groups["train"] if rows[u]["parts"] == "2" and rows[u]["valid_cuts"] == "1"]
    val = [u for u in groups["val"] if rows[u]["parts"] == "2" and rows[u]["S7"] == "True"]
    assert (len(source), len(val)) == (434, 34)
    floor = read(inputs.ROOT / "floors/index.json")
    views = read(inputs.ROOT / "views.json")
    extra = [u for f in floor["eligible"] for u in floor["rooms"][f]
             if u not in groups["test"] and views[u]["status"] == "ok"]
    return dict(source=source + val, weak=groups["target_train"] + groups["target_val"],
                evaluation=groups["test"], floor=extra)


def checked_inputs():
    audit = read(old.ROOT / "data_audit.json")["inputs"]
    if (frontend.CHECKPOINT_SHA256 != audit["weights"] or
            observe.observation_contract("cuda") != audit["frontend"]):
        raise RuntimeError("Frozen RGB frontend changed")
    for p in (dataset.MANIFEST / "all_rooms.jsonl", dataset.MANIFEST / "room_index.jsonl",
              Path(dataset.__file__), Path(data.__file__)):
        if audit["files"][p.name] != digest(p):
            raise RuntimeError("Data source changed: " + str(p))
    features = {}
    for name in ("visual_source", "visual_evaluation"):
        index = read(old.ROOT / (name + ".json"))
        if (index["contract"]["frontend"] != audit["frontend"]
                or index["contract"]["extractor"] != digest(Path(visual.__file__))):
            raise RuntimeError("Visual context source changed")
        features.update({r["uid"]: r for r in index["rooms"]})
    return features, audit


def prior(uid, views, records):
    if uid not in records:
        return {}, []
    sample = old.read_room(old.ROOT, uid, keys=old.OBSERVATIONS + ("view_ids",))
    ids = sample["view_ids"].tolist()
    selected = [{v["id"]: v for v in views}[pid] for pid in ids]
    key = hashlib.sha256(observe.view_key(selected).encode())
    for k in ("near", "far", "prob"):
        key.update(sample[k].tobytes())
    p = old.ROOT / "visual" / (uid + ".npy")
    if key.hexdigest() != records[uid]["inputs"] or digest(p) != records[uid]["sha256"]:
        raise RuntimeError("Cached 1D context mismatch " + uid)
    sample["features"] = np.load(p, allow_pickle=False)
    return {pid: {k: a[i] for k, a in sample.items() if k != "view_ids"}
            for i, pid in enumerate(ids)}, ids


def extract(views):
    # The frozen public worker consumes four independent panoramas. No labels,
    # proposals, or region IDs enter it. Padding outputs are never exported.
    context = []
    head = frontend._models("cuda")[1]
    hook = head.output.register_forward_pre_hook(
        lambda module, args: context.append(args[0].transpose(1, 2).half()))
    try:
        pack = (views * 4)[:4]
        pred = frontend.predict([{k: v[k] for k in ("image_path", "center", "rotation",
                                                      "camera_height_m")} for v in pack], "cuda")
        batch = data._inputs(pack, pred)
        batch["features"] = torch.cat(context).cpu().numpy()
        if batch["features"].shape != visual.SHAPE or not np.isfinite(batch["features"]).all():
            raise ValueError("Invalid visual context")
        return {v["id"]: {k: a[i] for k, a in batch.items() if k != "view_ids"}
                for i, v in enumerate(views)}
    finally:
        hook.remove()


def stack(obs, ids):
    return dict(view_ids=np.array(ids),
                **{k: np.stack([obs[p][k] for p in ids]) for k in old.OBSERVATIONS + ("features",)})


def prepare(root, stages):
    root.mkdir(parents=True, exist_ok=True)
    records, audit = checked_inputs()
    jobs = plan()
    weights = evaluate.frozen_models(old.ROOT, ["T2_%d" % s for s in SEEDS])
    contract = dict(jobs=jobs, inputs=audit, weights=weights,
                    code={p.name: digest(p) for p in (
                        Path(__file__), Path(inputs.__file__), Path(infer.__code__.co_filename),
                        old.ROOT / "visual_source.json", old.ROOT / "visual_evaluation.json",
                        old.ROOT / "manifest.json", inputs.ROOT / "views.json")})
    lock = root / "contract.json"
    if lock.exists() and read(lock) != contract:
        raise RuntimeError("Incompatible feature contract, use a new output root")
    save(lock, contract)
    models = {s: evaluate.load_model(old.ROOT, "T2_%d" % s, "cuda") for s in SEEDS}
    index = {r["uid"]: r for r in map(json.loads,
                                      (dataset.MANIFEST / "room_index.jsonl").read_text().splitlines())}
    with (dataset.MANIFEST / "all_rooms.jsonl").open("rb") as stream:
        for stage in stages:
            uids = jobs[stage]
            journal = root / (stage + ".json")
            done = read(journal) if journal.exists() else {}
            for start in range(0, len(uids), 12):
                pending, meta = {}, {}
                for uid in uids[start:start + 12]:
                    idx = index[uid]
                    stream.seek(idx["offset"])
                    room = json.loads(stream.read(idx["length"]))
                    assert room["uid"] == uid
                    views = sorted(dataset._views(room), key=lambda v: int(v["id"].split("_")[-1]))
                    ids = [v["id"] for v in views]
                    key = observe.view_key(views)
                    if uid in done:
                        if (done[uid]["key"] != key or any(digest(root / (k + ".npz")) != sha
                                for k, sha in done[uid]["files"].items())):
                            raise RuntimeError("Station cache changed: " + uid)
                        continue
                    obs, fixed = prior(uid, views, records)
                    missing = [v for v in views if v["id"] not in obs]
                    for j in range(0, len(missing), 4):
                        obs.update(extract(missing[j:j + 4]))
                    sample = stack(obs, ids)
                    assert len(ids) >= 2 and np.allclose(sample["centers"], [v["center"] for v in views])
                    previous = inputs.ROOT / "all" / (uid + ".npz")
                    if previous.is_file():
                        with np.load(previous, allow_pickle=False) as prev:
                            if (ids != prev["view_ids"].tolist() or any(not np.allclose(
                                    sample[k], prev[k], atol=tol, rtol=0)
                                    for k, tol in (("near", 1e-4), ("far", 1e-4), ("prob", 1e-5)))):
                                raise ValueError("Frozen observation mismatch: " + uid)
                    pending["all/" + uid] = sample
                    if fixed:
                        pending["four/" + uid] = stack(obs, fixed)
                    meta[uid] = dict(key=key, views=ids, fixed=fixed, files={})
                if not pending:
                    continue
                for seed, model in models.items():
                    for name, d in infer(model, pending, "cuda").items():
                        if not np.isfinite(d).all():
                            raise ValueError("Non-finite fusion " + name)
                        pending[name]["depth_%d" % seed] = d
                for name, sample in pending.items():
                    sample["depth"] = sample["depth_123"]
                    dst = root / (name + ".npz")
                    data._atomic_npz(dst, sample)
                    meta[name.split("/", 1)[1]]["files"][name] = digest(dst)
                done.update(meta)
                save(journal, done)
                print(stage, len(done), "/", len(uids), "rooms", flush=True)
            if set(done) != set(uids):
                raise RuntimeError("Incomplete " + stage)
            print("verified", stage, len(done), sum(len(x["views"]) for x in done.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "cache")
    parser.add_argument("--stages", nargs="+", default=["source", "weak", "evaluation", "floor"])
    args = parser.parse_args()
    prepare(args.root, args.stages)
