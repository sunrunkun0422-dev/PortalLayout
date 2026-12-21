"""Retrospective replay. Use archived weak outputs only; never evaluate a new threshold."""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.partition import ROOT
from tools.run_unified_choice import DEST, predict_one


REPLAY = DEST.parent / "retrospective" / "unified"
GROUPS = ("hidden_test", "target_test", "simple_test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    start = time.monotonic()
    base = read(DEST / "contract.json")
    if any(digest(ROOT.parents[3] / p) != sha for p, sha in base["files"].items()):
        raise RuntimeError("Development procedure changed")
    m = read(ROOT / "manifest.json")
    groups = {g: m[g] for g in GROUPS}
    ids = [u for us in groups.values() for u in us]
    if (len(ids) != 362 or len(set(ids)) != 362 or set(ids) != set(m["test"])
            or {u[:4] for u in ids} & {u[:4] for u in base["caches"]}):
        raise ValueError("Unexpected historical population or home overlap")
    cache = read(ROOT / "cache/evaluation.json")
    sources = [ROOT / f"results/{seed}/all.json" for seed in SEEDS]
    files = [*sources, DEST / "contract.json", Path(__file__), REPLAY / "PROTOCOL.md"]
    records = {u: cache[u]["files"]["all/" + u] for u in ids}
    if any(digest(ROOT / "cache/all" / (u + ".npz")) != h for u, h in records.items()):
        raise ValueError("Frozen observation mismatch")
    contract = dict(groups=groups, caches=records, seeds=list(SEEDS), mode="all",
                    files={str(p.relative_to(ROOT.parents[3])): digest(p) for p in files},
                    development=base["files"])
    dst = REPLAY / "contract.json"
    if dst.exists() and read(dst) != contract:
        raise ValueError("Historical input or method mismatch")
    save(dst, contract)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for seed, path in zip(SEEDS, sources):
            out = REPLAY / ("predicted_%d.json" % seed)
            if out.exists():
                continue
            archived = read(path)
            gate = read(ROOT / f"gain/{seed}/all/gate.json")
            if archived["gate"] != gate or set(archived["rows"]) != set(ids):
                raise ValueError("Frozen weak inference archive mismatch")
            pred = {u: archived["rows"][u]["predictions"]["weak"] for u in ids}
            del archived
            jobs = [(uid, group, seed, pred[uid], gate)
                    for group, uids in groups.items() for uid in uids]
            rows = []
            for row in pool.imap(predict_one, jobs):
                rows.append(row)
                if len(rows) % 60 == 0:
                    print(seed, len(rows), "elapsed", round(time.monotonic() - start, 2), flush=True)
            save(out, dict(rows=rows, predictions=pred))
    print("Finished historical replay in", round(time.monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
