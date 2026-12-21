"""Fit a training-only relative geometry ranker and replay archived fixed-budget pools."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.evaluation.innovation_audit import compare
from portallayout.partition import ROOT, budget_ranker as ranker, budget_selection as selection
from portallayout.partition import data, reconstruction, training


PROJECT = ROOT.parents[3]
STUDY = ROOT.parents[2] / "unified_selection_20261216"
OUT = STUDY / "ranker"
ARMS = ("hybrid", "matched")


def training_plan():
    m = read(ROOT / "manifest.json")
    folds = training.folds(m)
    ids = sorted(m["source_train"])
    if len(set(ids)) != 279 or len(ids) != 279:
        raise ValueError("Training population mismatch")
    rule = STUDY / "training/schedule.json"
    schedule = read(rule)
    if schedule["contract"] != digest(STUDY / "training/contract.json"):
        raise ValueError("Invalid schedule")
    files = [rule, ROOT / "manifest.json", OUT / "PROTOCOL.md", Path(ranker.__file__),
             Path(selection.__file__), Path(training.__file__), Path(reconstruction.__file__)]
    preds = {}
    for seed in SEEDS:
        src = ROOT / f"gain/{seed}/all"
        gate = read(src / "contract.json")
        files.append(src / "contract.json")
        for fold in range(5):
            path = src / f"fold{fold}.json"
            weights = training.path(ROOT, "joint", seed, fold)
            files.extend([path, weights / "best.pt", weights / "contract.json"])
            cfg = read(weights / "contract.json")
            held = read(path)
            homes = {u.split("/")[0] for u in held}
            if (cfg["train"] != training.lists(m, "joint", fold)[0] or cfg["weak"]
                    or cfg["seed"] != seed or cfg["fold"] != fold or cfg["arm"] != "joint"
                    or cfg["manifest"] != digest(ROOT / "manifest.json")
                    or digest(weights / "best.pt") != gate["weights"][weights.name]
                    or set(held) != {u for u in ids if folds[u.split("/")[0]] == fold}
                    or homes & {u.split("/")[0] for u in cfg["train"]}):
                raise ValueError(f"OOF provenance mismatch {seed} {fold}")
            for uid in held:
                preds[uid, seed] = held[uid]["prediction"]
    assignments = [(u, SEEDS[j % len(SEEDS)], folds[u.split("/")[0]]) for j, u in enumerate(ids)]
    jobs = [(u, s, f, preds[u, s], schedule["drop"]) for u, s, f in assignments]
    source = Path(__file__).read_bytes().split(b"\n# Evaluation entry")[0]
    spec = dict(assignments=[list(x) for x in assignments], training_code=sha256(source).hexdigest(),
                files={str(p.relative_to(PROJECT)): digest(p) for p in files},
                cache=training.verified_files(ROOT, ids), drop=schedule["drop"])
    return jobs, spec


def generate(job):
    uid, seed, fold, pred, drop = job
    with np.load(ROOT / "cache/all" / (uid + ".npz"), allow_pickle=False) as obs:
        if obs["view_ids"].tolist() != pred["view_ids"]:
            raise ValueError("View mismatch")
        public = reconstruction.observation(obs, seed)
    result = selection.predict(public, seed, pred, drop, single=False)
    return dict(result, uid=uid, seed=seed, fold=fold, view_ids=pred["view_ids"])


def iou(text, truth):
    if text is None:
        return None
    p = wkt.loads(text)
    return p.intersection(truth).area / p.union(truth).area


def train():
    start = monotonic()
    jobs, spec = training_plan()
    contract = OUT / "contract.json"
    if contract.exists() and read(contract) != spec:
        raise RuntimeError("Training inputs changed")
    save(contract, spec)
    print("Verified OOF folds and frozen weights", len(jobs), flush=True)
    chunks = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for start_idx in range(0, len(jobs), 24):
            path = OUT / "training" / f"batch_{start_idx}.json"
            part = jobs[start_idx:start_idx + 24]
            if not path.exists():
                rows = list(pool.map(generate, part))
                save(path, dict(contract=digest(contract), rows=rows))
            record = read(path)
            if (record["contract"] != digest(contract)
                    or [(r["uid"], r["seed"], r["fold"]) for r in record["rows"]]
                    != [j[:3] for j in part]):
                raise ValueError("Checkpoint mismatch")
            chunks.append(path)
            print(start_idx + len(part), "elapsed", round(monotonic() - start, 2), flush=True)
    labels = data.rooms([j[0] for j in jobs])
    pairs = []
    targets = {}
    calls = 0
    for path in chunks:
        for row in read(path)["rows"]:
            uid = row["uid"]
            truth = Polygon(labels[uid]["room_polygon"])
            keys, x = ranker.pool_features(row, "hybrid")
            y = [iou(row["pool"][k]["wkt"], truth) for k in keys]
            targets[uid] = dict(zip(keys, y))
            pairs.append((x, y))
            calls += row["physical_calls"]
    save(OUT / "train_labels.json", targets)
    model = ranker.fit(pairs)
    model.update(contract=digest(contract), physical_calls=calls,
                 targets=digest(OUT / "train_labels.json"), batches={p.name: digest(p) for p in chunks})
    save(OUT / "model.json", model)
    print("Fit", model["rooms"], model["candidates"], "elapsed", round(monotonic() - start, 2))


# Evaluation entry
def rank_one(row, model):
    """Replay two existing budgets without calling a solver or reading labels."""
    choices = {}
    for arm in ARMS:
        control = row["arms"][arm]
        pool = control["eligible"]
        calls = control["local_calls"] + len(set(pool) - {"split"})
        if (calls != control["calls"] or calls != row["budget"] or calls != row["direct_calls"]
                or len(pool) != len(set(pool)) or ("split" in pool) != (control["local_calls"] == 2)):
            raise ValueError("Mismatched pool or fit count")
        original = selection.decide(row["pool"], [k for k in pool if k != "split"],
                                    control["local_calls"], arm == "hybrid", arm == "hybrid")
        if original != control:
            raise ValueError("Original selection drift")
        ranked = ranker.choose(row, arm, model)
        common = dict(eligible=pool, calls=calls, local_calls=control["local_calls"])
        choices[arm] = dict(common, choice=original["choice"])
        choices[arm + "_ranked"] = dict(common, choice=ranked["choice"], scores=ranked["scores"])
    return dict(uid=row["uid"], group=row["group"], seed=row["seed"], view_ids=row["view_ids"],
                budget=row["budget"], arms=choices, new_calls=0)


def stats(rows, ids):
    subset = {(u, s): rows[u, s] for u in ids for s in SEEDS}
    arms, effects = {}, {}
    for arm in ARMS:
        tables = []
        for key in (arm, arm + "_ranked"):
            a = {k: v["arms"][key] for k, v in subset.items()}
            tables.append({k: v["iou"] for k, v in a.items()})
            valid = [u for u in ids if all(a[u, s]["iou"] is not None for s in SEEDS)]
            averages = {m: float(np.mean([a[u, s][m] for u in valid for s in SEEDS]))
                        if valid else None for m in ("iou", "missed_m2", "excess_m2")}
            arms[key] = dict(averages, calls=sum(r["calls"] for r in a.values()),
                             local_calls=sum(r["local_calls"] for r in a.values()),
                             split=sum(r["choice"] == "split" for r in a.values()),
                             valid_rooms=len(valid), missing=sum(r["iou"] is None for r in a.values()))
        delta = compare(*tables, ids)
        delta["changed"] = sum(v["arms"][arm]["choice"] != v["arms"][arm + "_ranked"]["choice"]
                               for v in subset.values())
        delta["per_seed_pp"] = {
            str(s): 100. * float(np.mean([tables[1][u, s] - tables[0][u, s] for u in ids
                                         if all(t[u, s] is not None for t in tables)]))
            for s in SEEDS if any(all(t[u, s] is not None for t in tables) for u in ids)}
        effects[arm + ":" + arm + "_ranked"] = delta
    return dict(rooms=len(ids), n=len(subset), views=sum(len(subset[u, SEEDS[0]]["view_ids"])
                                                       for u in ids), arms=arms, effects=effects)


def evaluate(phase):
    from portallayout.evaluation.innovation_audit import scores

    start = monotonic()
    dst, src = OUT / phase, STUDY / phase
    locked = read(OUT / "contract.json")
    model = read(OUT / "model.json")
    if (model["contract"] != digest(OUT / "contract.json")
            or any(digest(PROJECT / p) != sha for p, sha in locked["files"].items())):
        raise ValueError("Training contract drift")
    contract = read(src / "contract.json")
    hashes = read(src / "complete.json")
    if contract["drop"] != locked["drop"] or contract["seeds"] != list(SEEDS):
        raise ValueError("Changed schedule or seeds")
    groups = contract["groups"]
    record = {u: g for g, ids in groups.items() for u in ids}
    training_homes = {u.split("/")[0] for u, _, _ in locked["assignments"]}
    if (set(record) != set(contract["views"]) or len(record) != sum(map(len, groups.values()))
            or training_homes & {u.split("/")[0] for u in record}
            or len(record) != {"dev": 53, "history": 362, "additional": 133}[phase]):
        raise ValueError("Population mismatch")
    pred, archived = {}, {}
    for seed in SEEDS:
        path = src / f"predicted_{seed}.json"
        if digest(path) != hashes[path.name]:
            raise ValueError("Archive drift")
        datafile = read(path)
        if datafile["contract"] != digest(src / "contract.json"):
            raise ValueError("Wrong contract")
        for idx, row in enumerate(datafile["rows"]):
            uid = row["uid"]
            if (row["seed"] != seed or row["group"] != record[uid] or (uid, seed) in pred
                    or row["view_ids"] != contract["views"][uid]):
                raise ValueError("Duplicate or incorrect input")
            result = rank_one(row, model)
            result.update(source=str(path.relative_to(PROJECT)), row_index=idx)
            pred[uid, seed] = result
            archived[uid, seed] = row
    if len(pred) != len(record) * len(SEEDS):
        raise ValueError("Incomplete phase")
    provenance = dict(phase=phase, inputs=hashes, model=digest(OUT / "model.json"),
                      entry=digest(Path(__file__)), contract=digest(src / "contract.json"))
    save(dst / "predicted.json", dict(provenance=provenance, rows=list(pred.values())))
    # The entire phase has been selected and persisted before reference access.
    labels = data.rooms(sorted(record))
    for (uid, seed), result in pred.items():
        truth = Polygon(labels[uid]["room_polygon"])
        for arm in result["arms"].values():
            winner = arm["choice"]
            if winner is None:
                arm.update(iou=None, missed_m2=None, excess_m2=None, components=None)
            else:
                shape = archived[uid, seed]["pool"][winner]["wkt"]
                arm.update(scores(wkt.loads(shape), truth))
    sets = dict(groups, all=list(record))
    if phase == "history":
        sets["complex"] = groups["hidden_test"] + groups["target_test"]
    summary = {k: stats(pred, ids) for k, ids in sets.items()}
    save(dst / "rows.json", list(pred.values()))
    save(dst / "summary.json", dict(provenance=provenance, groups=summary, new_calls=0,
                                    predicted=digest(dst / "predicted.json"),
                                    rows=digest(dst / "rows.json")))
    for k, v in summary.items():
        print(k, {a: r["delta_pp"] for a, r in v["effects"].items()})
    print("Scored", phase, len(pred), "elapsed", round(monotonic() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "dev", "history", "additional"))
    args = parser.parse_args()
    if args.phase == "train":
        train()
    else:
        evaluate(args.phase)
