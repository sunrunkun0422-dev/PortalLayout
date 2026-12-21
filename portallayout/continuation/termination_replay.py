"""Historical diagnostic only. Reuse the development run's frozen predictor and metrics."""
from time import monotonic

import numpy as np
from shapely.geometry import Polygon

from portallayout.continuation import termination_study as study

OUT = study.OUT.parent / "retrospective" / "termination"
GROUPS = ("hidden_test", "target_test", "simple_test")


def plan():
    frozen = study.read(study.OUT / "contract.json")
    for k, v in frozen["source_sha256"].items():
        if study.digest(study.PROJECT / k) != v:
            raise ValueError("Changed frozen input " + k)
    manifest = study.read(study.ROOT / "manifest.json")
    registry = study.read(study.ROOT / "cache/evaluation.json")
    jobs = [(g, u, registry[u]["files"]["all/" + u], registry[u]["views"])
            for g in GROUPS for u in manifest[g]]
    if (len(jobs) != 362 or len({u for g, u, sha, ids in jobs}) != 362
            or sorted(u for g, u, sha, ids in jobs) != sorted(manifest["test"])
            or sorted(manifest["test"]) != sorted(registry)
            or list(study.SEEDS) != frozen["seeds"]):
        raise ValueError("Unexpected historical population")
    return jobs


def run_room(job):
    group, uid, sha, ids = job
    path = study.ROOT / "cache" / "all" / (uid + ".npz")
    if study.digest(path) != sha:
        raise ValueError("Cache fingerprint mismatch " + uid)
    with np.load(path, allow_pickle=False) as data:
        if data["view_ids"].tolist() != ids:
            raise ValueError("View order mismatch")
        cache = {k: data[k] for k in data.files if k != "features"}
    # Do not open labels until all three predictions are ready.
    outputs = []
    for seed in study.SEEDS:
        obs = study.reconstruction.observation(cache, seed)
        t0 = monotonic()
        pred = study.termination.predict(obs)
        outputs.append((seed, obs, pred, monotonic() - t0))
    raw = study.records.room(uid)
    if raw["split"] != "test":
        raise ValueError("Unexpected split " + uid)
    truth = Polygon(raw["room_polygon"])
    targets = study.records.data._targets(raw, ids, cache["centers"], cache["rays"], supervised=False)
    labels = study.records.labels(dict(targets, centers=cache["centers"], rays=cache["rays"],
                                      view_ids=ids), raw)["y"]
    rows = []
    for seed, obs, (results, depths, third), seconds in outputs:
        arms = {k: study._measure(obs, targets, labels, truth, v) for k, v in results.items()}
        prefit = {k: study.ray_scores(obs, targets, labels, v) for k, v in depths.items()}
        rows.append(dict(uid=uid, group=group, seed=int(seed), view_ids=ids,
                         proposed_rays=int(np.isfinite(third).sum()), arms=arms,
                         prefit=prefit, seconds=seconds))
    return rows
