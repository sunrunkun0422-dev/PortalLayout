"""CPU-only, frozen endpoint study. Run from the repository root with python -m."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

from portallayout.continuation import termination_study as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=study.OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = study.plan()
    sources = [Path(__file__), Path(study.__file__), Path(study.termination.__file__),
               Path(study.verify.__file__), Path(study.reconstruction.__file__),
               Path(study.verify.geometry.__file__), Path(study.records.__file__),
               Path(study.records.data.__file__), study.ROOT / "manifest.json",
               study.OUT / "PROTOCOL.md"]
    contract = dict(jobs=[list(x) for x in jobs], seeds=list(study.SEEDS),
                    source_sha256={str(p.relative_to(study.PROJECT)): study.digest(p) for p in sources})
    spec = out / "contract.json"
    if spec.exists() and study.read(spec) != contract:
        raise ValueError("Input or code changed. Supply an empty --out path.")
    study.save(spec, contract)
    def path(job):
        return out / "rooms" / (job[1] + ".json")
    pending = [j for j in jobs if not path(j).exists()]
    t0 = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (j, rows) in enumerate(zip(pending, pool.map(study.run_room, pending)), 1):
            study.save(path(j), rows)
            print(i, len(pending), j[0], j[1], f"{monotonic() - t0:.1f}s", flush=True)
    with (out / "rows.jsonl").open("w") as f:
        for job in jobs:
            rows = study.read(path(job))
            if [r["seed"] for r in rows] != list(study.SEEDS) or any(
                r["uid"] != job[1] or r["view_ids"] != job[3] for r in rows
            ):
                raise ValueError("Incomplete room predictions")
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
