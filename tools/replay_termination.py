"""Replay the frozen room study on historical data with no selection."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

from portallayout.continuation import termination_replay as replay
from portallayout.continuation import termination_study as study


def main():
    jobs = replay.plan()
    out = replay.OUT
    out.mkdir(parents=True, exist_ok=True)
    pointers = [study.OUT / "contract.json", study.ROOT / "cache/evaluation.json",
                Path(__file__), Path(replay.__file__)]
    frozen = study.read(study.OUT / "contract.json")
    contract = dict(jobs=[list(x) for x in jobs], seeds=list(study.SEEDS), retrospective=True,
                    source_sha256=frozen["source_sha256"],
                    replay_sha256={str(p.relative_to(study.PROJECT)): study.digest(p) for p in pointers})
    spec = out / "contract.json"
    if spec.exists() and study.read(spec) != contract:
        raise ValueError("Input or code changed")
    study.save(spec, contract)
    def path(job):
        return out / "rooms" / (job[1] + ".json")
    pending = [j for j in jobs if not path(j).exists()]
    t0 = monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, (j, rows) in enumerate(zip(pending, pool.map(replay.run_room, pending)), 1):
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
