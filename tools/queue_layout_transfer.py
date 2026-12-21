"""Continue layout experiments with a single writer per lane and frozen-room scoring."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from portallayout.continuation import inputs
from portallayout.evaluation import wall_report

SPLITS = ["selection", "train", "calibration", "stanford"]
PRIMARY = ("Z2","Z3","Z4","Z5","Z6")
PREVIEW = ("Z0","Z1",*PRIMARY)
CONTROLS = ("narrow","shift")
DINO = ("Z2","Z3","Z5","Z6")


def call(tool, *args):
    cmd = [sys.executable, "-Bu", "-m", "tools."+tool, *map(str,args)]
    print("Running", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def render(args, pilot=False):
    with (args.root/"report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wall_report.write(args.root/("preview" if pilot else "scores"),
                          args.out/("pilot" if pilot else "full"),pilot)


def preview(args):
    root, cache = args.root/"pilot", args.root/"cache"
    call("run_layout_transfer", "--root",root,"--cache",cache,"--arms",*PREVIEW,
         "--seeds",123,"--epochs",3,"--limit",128,"--workers",3)
    call("evaluate_layout_transfer", "--root",root,"--cache",cache,"--out",args.root/"preview",
         "--arms",*PREVIEW,"--seeds",123,"--limit",103,"--workers",3)
    render(args,True)


def evaluate(args, folder, arm, seed, dino=False):
    cache = args.root/("dino_cache" if dino else "cache")
    scores = args.root/"scores"
    dest = scores/"dino" if dino else scores
    call("evaluate_layout_transfer","--root",args.root/folder,"--cache",cache,"--out",dest,
         "--arms",arm,"--seeds",seed,"--workers",3)
    render(args)


def baselines(args):
    # The two independent training units publish an atomic completion record per seed.
    todo = [(folder,arm,seed) for seed in inputs.SEEDS for folder,arm in (("control","Z0"),("grid","Z1"))]
    while todo:
        for folder,arm,seed in todo[:]:
            if (args.root/folder/f"{arm}_{seed}/complete.json").exists():
                evaluate(args,folder,arm,seed)
                todo.remove((folder,arm,seed))
        if todo:
            for folder in {t[0] for t in todo}:
                if not active(folder) and any(not (args.root/f/f"{a}_{s}/complete.json").exists()
                                              for f,a,s in todo if f==folder):
                    raise RuntimeError("Resume incomplete training service for "+folder)
            time.sleep(20)


def active(lane):
    return subprocess.call(["systemctl","--user","is-active","--quiet",
                            f"portal-transfer-{lane}-v1.service"]) == 0


def experiment(args, arm, seed, dino=False):
    folder = "dino" if dino else "visual"
    cache = args.root/("dino_cache" if dino else "cache")
    call("run_layout_transfer","--root",args.root/folder,"--cache",cache,"--arms",arm,
         "--seeds",seed,"--workers",4)
    evaluate(args,folder,arm,seed,dino)


def visual(args):
    cache = args.root/"cache"
    while active("wide"):
        time.sleep(20)
    # Existing cache entries are reused. Partial indices are safe to resume.
    call("prepare_wall_features","--out",cache,"--split",*SPLITS,"--mode","wide")
    for i,seed in enumerate(inputs.SEEDS):
        for arm in PRIMARY:
            experiment(args,arm,seed)
        for arm in CONTROLS:
            if not i:
                call("prepare_wall_features","--out",cache,"--split",*SPLITS,"--mode",arm)
            experiment(args,arm,seed)
    call("prepare_wall_dino","--out",args.root/"dino_cache","--split",*SPLITS)
    for seed in inputs.SEEDS:
        for arm in DINO:
            experiment(args,arm,seed,True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    lanes = {"preview":preview, "baselines":baselines, "visual":visual}
    parser.add_argument("--lane", choices=list(lanes), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.root/(args.lane+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status = args.root/(args.lane+"_queue.json")
        inputs.save(status,dict(stage="running", lane=args.lane))
        try:
            lanes[args.lane](args)
        except Exception as error:
            inputs.save(status,dict(stage="failed", lane=args.lane, error=str(error)))
            raise
        inputs.save(status,dict(stage="finished", lane=args.lane))
