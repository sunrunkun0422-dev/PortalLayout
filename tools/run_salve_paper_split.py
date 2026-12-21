"""Run original SALVe floor scoring and reconstruction on a frozen manifest."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from prepare_salve_paper_candidates import write_json


TOOLS = Path(__file__).resolve().parent
EXPERIMENT = Path("experiments/salve_paper_comparison_20261209")
DEPTH_CHECKPOINT = Path("../salve/third_party/HoHoNet/ckpt/mp3d_depth_HOHO_depth_dct_efficienthc_TransEn1_hardnet/ep60.pth")
VERIFIER = Path("outputs/salve_paper_comparison_20261209/weights/9fcbb628bd5efffbdcc4ce55a9eb380d.pth")


def run(args):
    counts = json.loads((args.candidates / "candidate_counts.json").read_text())
    manifest = args.candidates / "manifest.json"
    floors = json.loads(manifest.read_text())
    inventory = {(r["house"], r["floor"]): r for r in counts}
    if len(inventory) != len(floors) or set(inventory) != {(r["house"], r["floor"]) for r in floors}:
        raise ValueError("Candidate inventory does not cover the frozen manifest")
    missing = [str(p) for p in (args.hohonet_checkpoint, args.verifier) if not p.is_file()]
    states = []
    report = args.output / "run_status.json"
    def save():
        write_json(report, dict(expected=len(floors), recorded=len(states), missing_assets=missing,
                                counts=dict(Counter(x["status"] for x in states)), floors=states))
    for floor_row in floors:
        house, floor = floor_row["house"], floor_row["floor"]
        stem = f"{house}_{floor}"
        row = dict(house=house, floor=floor)
        count = inventory[(house, floor)]
        if count["status"] != "ok":
            row.update(status="candidate_generation_failed", reason=count.get("error"))
        elif missing:
            row.update(status="blocked_missing_weights")
        else:
            scores = args.output / "scores" / (stem + ".npz")
            command = [sys.executable, str(TOOLS / "score_salve_paper_floor.py"),
                       "--candidates", str(args.candidates), "--house", house, "--floor", floor,
                       "--salve", str(args.salve), "--raw", str(args.raw), "--verifier", str(args.verifier),
                       "--hohonet-checkpoint", str(args.hohonet_checkpoint), "--output", str(scores)]
            result = subprocess.run(command, check=False)
            if result.returncode:
                row.update(status="scoring_failed", returncode=result.returncode)
            else:
                command = [sys.executable, str(TOOLS / "run_salve_paper_backend.py"),
                           "--building", house, "--floor", floor, "--manifest", str(manifest),
                           "--candidates", str(args.candidates / "candidates" / (stem + ".npz")),
                           "--scores", str(scores), "--output", str(args.output / "floors"),
                           "--raw-root", str(args.raw), "--salve-root", str(args.salve),
                           "--predictions-root", str(args.predictions)]
                result = subprocess.run(command, check=False)
                output = args.output / "floors" / (stem + ".json")
                row["status"] = json.loads(output.read_text())["status"] if output.is_file() else "backend_failed"
                row["returncode"] = result.returncode
        states.append(row)
        if not missing:
            save()
    save()
    return 0 if all(r["status"] in ("ok", "no_edges", "no_candidates") for r in states) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, default=EXPERIMENT / "candidate_test")
    p.add_argument("--output", type=Path, default=EXPERIMENT / "original")
    p.add_argument("--hohonet-checkpoint", type=Path, default=DEPTH_CHECKPOINT)
    p.add_argument("--verifier", type=Path, default=VERIFIER)
    p.add_argument("--salve", type=Path, default=Path("../salve"))
    p.add_argument("--raw", type=Path, default=Path("../zind/data"))
    p.add_argument("--predictions", type=Path, default=Path("../salve/data/ZInD_HorizonNet_predictions"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    sys.exit(main())
