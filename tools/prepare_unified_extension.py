"""Prepare a disjoint, partition-only validation extension from public RGB observations."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import inputs
from portallayout.continuation.inputs import SEEDS, digest, old, read, save
from portallayout.models.cross_scene_matcher import resolve_enclosed_extended_depth
from portallayout.partition import ROOT, data, inference, training
from tools.prepare_partition import frontend, observe, visual, evaluate, infer
from tools.prepare_partition import data as legacy_data

OUT = ROOT.parents[2] / "unified_selection_20261216/extension"
PRIOR = ROOT.parents[2] / "innovation_20261216/unified"
PUBLIC = old.OBSERVATIONS + ("view_ids",)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def locked(path, payload):
    if path.exists():
        check(read(path) == payload, "Frozen input changed " + str(path))
    else:
        save(path, payload)


def house(ids):
    return {u.split("/")[0] for u in ids}


def selection():
    groups = read(ROOT / "manifest.json")
    pools = {k: groups[k] for k in ("source_train", "aux_train", "target_train",
                                     "selection", "calibration", "target_val", "test")}
    excluded = set().union(*(house(v) for v in pools.values()))
    val = old.manifest(old.ROOT)["val"]
    ids = [u for u in val if u.split("/")[0] not in excluded]
    check((len(val), len(ids), len(house(ids))) == (210, 133, 88), "Population mismatch")
    check(not house(ids) & excluded, "Residence overlap")
    cache = read(ROOT / "cache/contract.json")
    view_file = inputs.ROOT / "views.json"
    paths = [Path(__file__), ROOT / "manifest.json", ROOT / "cache/contract.json", view_file,
             old.ROOT / "manifest.json", old.ROOT / "visual_source.json",
             Path(infer.__code__.co_filename), Path(inputs.__file__)]
    for p in paths[3:]:
        check(cache["code"][p.name] == digest(p), "Frozen input mismatch " + str(p))
    context = read(old.ROOT / "visual_source.json")
    rgb = cache["inputs"]
    check(rgb["frontend"] == observe.observation_contract("cuda") == context["contract"]["frontend"]
          and rgb["weights"] == frontend.CHECKPOINT_SHA256
          and context["contract"]["extractor"] == digest(Path(visual.__file__)), "RGB contract")
    views = read(view_file)
    check(all(views[u]["status"] == "ok" and len(views[u]["views"]) >= 4 for u in ids),
          "Missing prior public camera records")
    weights = {}
    for seed in SEEDS:
        freeze = ROOT / f"results/{seed}/freeze.json"
        protocol = read(freeze)["protocol"]
        folder = training.path(ROOT, "weak", seed)
        cfg = read(folder / "contract.json")
        check(cfg["arm"] == "weak" and cfg["seed"] == seed and cfg["selection"] == groups["selection"]
              and cfg["manifest"] == digest(ROOT / "manifest.json")
              and cfg["cache"] == digest(ROOT / "cache/contract.json")
              and not house(cfg["train"] + cfg["weak"]) & house(ids), "Weak model contract")
        weak = digest(folder / "best.pt")
        check(weak == protocol["weights"]["weak"], "Weak weights changed")
        for mod in (training, training.network, data, inference):
            path = Path(mod.__file__).resolve()
            check(protocol["source"][str(path)] == digest(path), "Weak source change")
        t2 = old.ROOT / f"models/T2_{seed}"
        name = f"T2_{seed}"
        conf = read(t2 / "contract.json")
        sha = digest(t2 / "best.pt")
        check(sha == cache["weights"][name]["sha256"] and conf["manifest"] == digest(old.ROOT / "manifest.json")
              and conf["selection"] == "source_val_mean_iou" and conf["seed"] == seed
              and conf["arm"] == "T2" and all(digest(old.HERE / key) == value
                                                for key, value in conf["sources"].items()), "T2 model contract")
        weights[str(seed)] = dict(weak=weak, fusion=sha)
        paths += [folder / "contract.json", freeze, t2 / "contract.json", PRIOR / f"predicted_{seed}.json"]
    evidence = dict(source="prior_T2_selection_val", source_n=len(val), ids=ids,
                    residences=sorted(house(ids)), excluded_residences=sorted(excluded),
                    exclusions={k: len(house(ids) & house(v)) for k, v in pools.items()},
                    source_views=sum(len(views[u]["views"]) for u in ids),
                    weights=weights, frontend=rgb["frontend"], frontend_weights=rgb["weights"],
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0),
                    sha256={str(f): digest(f) for f in paths})
    locked(OUT / "selection.json", evidence)
    return ids, groups["selection"][:2], views, {r["uid"]: r["sha256"] for r in context["rooms"]}


class Extract:
    """Reuse frozen pose/range fields. Decode only missing 128-D contexts."""
    def __init__(self):
        self.model, self.head = frontend._models("cuda")
        self.ctx = []
        self.handle = self.head.output.register_forward_pre_hook(
            lambda mod, args: self.ctx.append(args[0].transpose(1, 2).half()))

    @torch.no_grad()
    def rgb(self, uid, pid, obs, i):
        home, level, _ = uid.split("/")
        # Match camera names only. No semantic data or region numbering is parsed.
        files = list((Path("data/ZInD") / home / "panos").glob(level + "_*_" + pid + ".jpg"))
        check(len(files) == 1, "Ambiguous RGB " + uid + "/" + pid)
        arr = visual._decode({"image_path": files[0]})
        result = self.model(torch.from_numpy(arr).unsqueeze(0).cuda(), return_features=True)
        closed, visible = resolve_enclosed_extended_depth(result, "extended_first")
        prob = self.head(result["layout_feature"], closed, visible)["opening_probability"][0].cpu().numpy()
        features = self.ctx.pop()[0].cpu().numpy()
        check(np.isfinite(features).all() and features.shape == (256, 128), "Bad context")
        prob_error = float(np.abs(obs["prob"][i] - prob).max())
        # Check the shape of both distance profiles without loading camera labels.
        ranges = torch.stack((closed[0], visible[0])).abs().clamp_min(1e-3).cpu().numpy()
        cached = np.stack((obs["near"][i], obs["far"][i]))
        scale = np.float32(np.median(cached/ranges))
        range_error = float(np.abs(cached - ranges * scale).max())
        check(prob_error <= 1e-5 and range_error <= 1e-4, f"RGB mismatch {uid} {pid} {prob_error} {range_error}")
        return features, prob_error, range_error

    def sample(self, uid, view, context_sha):
        filename = inputs.ROOT / "all" / (uid + ".npz")
        check(digest(filename) == view["sha256"], "Stale camera cache " + uid)
        with np.load(filename, allow_pickle=False) as loaded:
            obs = {k: loaded[k] for k in PUBLIC}
        ids = obs["view_ids"].tolist()
        check(ids == view["views"] and len(set(ids)) == len(ids), "Camera list mismatch")
        fixed = old.read_room(old.ROOT, uid, keys=PUBLIC)
        filename = old.ROOT / "visual" / (uid + ".npy")
        check(digest(filename) == context_sha, "Context SHA mismatch")
        features = np.load(filename, allow_pickle=False)
        check(features.shape == (4, 256, 128) and features.dtype == np.float16, "Context shape mismatch")
        selected = fixed["view_ids"].tolist()
        order = [ids.index(p) for p in selected]
        for k in old.OBSERVATIONS:
            check(np.allclose(obs[k][order], fixed[k], rtol=0, atol=1e-5), f"Prior observation mismatch {k}")
            obs[k][order] = fixed[k]
        all_features = np.empty((len(ids), 256, 128), np.float16)
        all_features[order] = features
        prob_err, range_err = 0., 0.
        for i, pid in enumerate(ids):
            if i not in order:
                x, ep, er = self.rgb(uid, pid, obs, i)
                all_features[i] = x
                prob_err, range_err = max(prob_err, ep), max(range_err, er)
        obs["features"] = all_features
        return obs, dict(view_ids=ids, source_sha256=view["sha256"], prior_sha256=context_sha,
                         reused=selected, rgb_count=len(ids)-4, max_prob_error=prob_err,
                         max_scaled_range_error_m=range_err)


@torch.no_grad()
def weak(cache, ids, seed):
    model = training.load(training.path(ROOT, "weak", seed), "cpu")
    ds = data.PartitionDataset(cache, ids, None, "all", seed)
    result = {}
    for start in range(0, len(ds), 12):
        batch = data.collate([ds[i] for i in range(start, min(len(ds), start+12))])
        output = inference.predict(model, batch)
        for uid, (pred, _) in zip(batch["uid"], inference.decode(output, batch)):
            result[uid] = pred
    return result


def part(ids, obj, models, views, visual_sha, cache, index):
    arrays, logs = {}, {}
    for uid in ids:
        arrays[uid], logs[uid] = obj.sample(uid, views[uid], visual_sha[uid])
    for seed in SEEDS:
        for uid, dep in infer(models[seed], arrays, "cuda").items():
            check(np.isfinite(dep).all(), "Invalid fused depth")
            arrays[uid][f"depth_{seed}"] = dep
    for uid, obs in arrays.items():
        obs["depth"] = obs["depth_123"]
        path = cache / "all" / (uid+".npz")
        legacy_data._atomic_npz(path, obs)
        index[uid] = dict(logs[uid], cache_sha256=digest(path))


def pilot(ids, obj, models, views, context):
    cache = OUT / "pilot/cache"
    checks = {}
    part(ids, obj, models, views, context, cache, checks)
    for uid in ids:
        with np.load(cache / "all" / (uid+".npz")) as new, np.load(ROOT / "cache/all" / (uid+".npz")) as ref:
            check(sorted(new.files) == sorted(ref.files), "Extra or missing fields")
            diffs = {}
            for k in ref.files:
                check(ref[k].dtype == new[k].dtype and ref[k].shape == new[k].shape, "Dtype or shape mismatch")
                if not k.startswith("depth"):
                    check(np.array_equal(ref[k], new[k]), "Frozen field changed " + k)
                else:
                    diffs[k] = float(np.abs(ref[k]-new[k]).max())
                    check(diffs[k] <= 1e-4, f"Fused depth mismatch {k} {diffs[k]}")
            checks[uid].update(max_depth_error_m=diffs, weak={})
    for seed in SEEDS:
        prior = read(PRIOR / f"predicted_{seed}.json")["predictions"]
        for uid, pred in weak(cache, ids, seed).items():
            ref = prior[uid]
            check(all(pred[k] == ref[k] for k in ["view_ids", "membership"]), "Changed pilot grouping")
            delta = {k:float(np.max(np.abs(np.asarray(pred[k])-ref[k]))) for k in ["endpoints","probabilities"]}
            check(max(delta.values()) < 1e-4, "Pilot weak mismatch")
            checks[uid]["weak"][str(seed)] = delta
    save(OUT / "pilot/check.json", checks)
    print("pilot verified", len(ids), "rooms", flush=True)


def main():
    torch.set_num_threads(1)
    torch.cuda.init()
    start = time.monotonic()
    ids, controls, views, context = selection()
    obj = Extract()
    models = {s:evaluate.load_model(old.ROOT, f"T2_{s}", "cuda") for s in SEEDS}
    pilot(controls, obj, models, views, context)
    progress = OUT / "progress.json"
    index = read(progress) if progress.exists() else {}
    for uid, row in index.items():
        check(uid in ids and row["cache_sha256"] == digest(OUT / "cache/all" / (uid+".npz")), "Restart disagreement")
    todo = [u for u in ids if u not in index]
    for i in range(0, len(todo), 12):
        part(todo[i:i+12], obj, models, views, context, OUT / "cache", index)
        save(progress, index)
        print("cache", len(index), "/", len(ids), "seconds", round(time.monotonic()-start, 1), flush=True)
    obj.handle.remove()
    del obj, models
    torch.cuda.empty_cache()
    check(set(ids) == set(index), "Incomplete cache")
    hashes = {}
    for seed in SEEDS:
        predictions = weak(OUT / "cache", ids, seed)
        check(set(ids) == set(predictions) and all(predictions[u]["view_ids"] == index[u]["view_ids"] for u in ids),
              "Weak prediction alignment")
        dst = OUT / f"predicted_{seed}.json"
        locked(dst, {"predictions":predictions})
        hashes[dst.name] = digest(dst)
        print("weak", seed, len(predictions), flush=True)
    locked(OUT / "manifest.json", dict(uids=ids, inputs={u:{k:index[u][k] for k in ("view_ids","cache_sha256")}
                                                         for u in ids}, predictions=hashes,
                                      selection_sha256=digest(OUT / "selection.json")))
    print("saved", len(ids), "rooms", len(house(ids)), "homes", round(time.monotonic()-start, 1), "seconds")


if __name__ == "__main__":
    main()
