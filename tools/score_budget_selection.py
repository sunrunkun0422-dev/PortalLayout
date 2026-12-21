"""Score the locked budget-selection predictions on a complete phase."""
import argparse
from pathlib import Path

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.evaluation import budget_selection as scoring
from portallayout.evaluation.innovation_audit import require
from portallayout.partition import data
from tools.run_budget_selection import DEST, GROUPS, PRIOR, PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=GROUPS)
    phase = parser.parse_args().phase
    root = DEST / phase
    contract = root / "contract.json"
    spec = read(contract)
    for rel, h in spec["files"].items():
        require(digest(PROJECT / rel) == h, "Drift " + rel)
    hashes = read(root / "complete.json")
    rows = []
    for seed in SEEDS:
        path = root / f"predicted_{seed}.json"
        require(digest(path) == hashes[path.name], "Incomplete predictions")
        batch = read(path)
        require(batch["contract"] == digest(contract), "Wrong contract")
        for r in batch["rows"]:
            require(r["view_ids"] == spec["views"][r["uid"]] and r["seed"] == seed,
                    "Wrong views or seed")
            rows.append(r)
    previous = []
    if phase != "additional":
        prior = PRIOR if phase == "dev" else PRIOR / "retrospective"
        old = prior / "unified/rows.json"
        require(digest(old) == read(prior / "audit.json")["checks"]["unified"]["rows_sha256"],
                "Original rows changed")
        previous = read(old)
    labels = data.rooms(sorted(spec["views"]))
    scored, summary = scoring.summarize(rows, spec["groups"], SEEDS, labels, previous)
    save(root / "scored.json", scored)
    save(root / "summary.json", dict(summary, outputs=hashes, contract=digest(contract),
                                      scores=digest(root / "scored.json"),
                                      scorer=digest(Path(scoring.__file__)), entry=digest(Path(__file__))))
    for g, stats in summary["groups"].items():
        print(g, stats["rooms"], stats["paired_decisions"], stats["n"],
              {k: round(v["iou"]*100, 4) for k,v in stats["arms"].items()})
    print("Identical historical controls", summary["prior_comparisons"])


if __name__ == "__main__":
    main()
