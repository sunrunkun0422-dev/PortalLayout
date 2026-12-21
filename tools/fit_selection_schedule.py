"""Lock a training-only replacement schedule for the equal-call selection experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from portallayout.continuation import verify
from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.partition import ROOT, inference, selection_schedule as policy

DEST = ROOT.parents[2] / "unified_selection_20261216"


def job(task):
    uid, seed = task
    obs = inference.observation(ROOT, "all", uid, seed)
    return dict(uid=uid, seed=seed, costs=policy.training_costs(obs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    workers = parser.parse_args().workers
    m = read(ROOT / "manifest.json")
    uids = sorted(m["source_train"])
    homes = {u.split("/")[0] for u in uids}
    if (len(uids), len(homes)) != (279, 237) or homes.intersection(
            u.split("/")[0] for g in ["selection", "calibration", "target_val", "test"] for u in m[g]):
        raise ValueError("Invalid training cohort")
    index = read(ROOT / "cache/source.json")
    caches = {u: digest(ROOT / "cache/all" / (u + ".npz")) for u in uids}
    if any(index[u]["files"]["all/" + u] != sha for u, sha in caches.items()):
        raise ValueError("Training cache drift")
    files = [DEST / "PROTOCOL.md", ROOT / "manifest.json", ROOT / "cache/contract.json",
             *map(Path, [__file__, policy.__file__, verify.__file__, verify.geometry.__file__,
                         verify.radial.__file__, policy.backend.__file__])]
    spec = dict(files={str(f.relative_to(ROOT.parents[3])): digest(f) for f in files},
                caches=caches, seeds=list(SEEDS))
    out = DEST / "training"
    specfile = out / "contract.json"
    if specfile.exists() and read(specfile) != spec:
        raise ValueError("Training contract changed")
    save(specfile, spec)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for seed in SEEDS:
            file = out / f"costs_{seed}.json"
            if not file.exists():
                batch = []
                for row in pool.map(job, [(u, seed) for u in uids]):
                    batch.append(row)
                    if len(batch) % 50 == 0:
                        print(seed, len(batch), flush=True)
                save(file, batch)
            rows += read(file)
    fit = policy.schedule(rows)
    save(out / "schedule.json", dict(fit, contract=digest(specfile),
                                     inputs={s: digest(out / f"costs_{s}.json") for s in SEEDS}))
    print(fit["drop"], fit["homes"], fit["triggered"], flush=True)


if __name__ == "__main__":
    main()
