"""Resume the fixed floor study. Each child owns its own input and checkpoint checks."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT = PROJECT / "experiments/floor_relations/20261221"
BENCHMARK = ("test", "strict", "stanford", "stanford_two")
CONTROLS = ("wo", "none", "mlp", "detached", "entropy")
EXPECTED = dict(
    fresh=291, selection=98, calibration=96, train=1610, test=248, strict=70, stanford=7, stanford_two=7
)


def stages(root):
    """Order fixed in advance. Opening review does not block the WO study."""

    def prepare(role):
        folds = ("--folds", str(root / "folds")) if role == "train" else ()
        return role, ("prepare_floor_relations", "--role", role, *folds)

    yield prepare("selection")
    yield "fixed", ("evaluate_floor_relations", "select")
    for role in ("calibration", *BENCHMARK):
        yield prepare(role)
    yield "baselines", (
        "score_relation_baselines",
        "--roles",
        *BENCHMARK,
        "--out",
        str(root / "report/baselines"),
    )
    yield prepare("fresh")
    yield "feasibility", ("train_floor_relations", "--profile", "fresh", "--seeds", "123")
    yield "folds", ("train_relation_folds",)
    yield prepare("train")
    yield "fit", ("train_floor_relations", "--profile", "oof")
    yield "predict", (
        "evaluate_floor_relations",
        "predict",
        "--roles",
        "calibration",
        *BENCHMARK,
        "--singles",
    )
    yield "report", ("evaluate_floor_relations", "score", "--roles", *BENCHMARK, "--oracle")
    yield "controls", ("train_floor_relations", "--variants", *CONTROLS)
    for role in ("selection", "fresh", "train"):
        yield "poly-" + role, ("prepare_relation_poly", "--role", role)
    yield "adapt", ("train_floor_relations", "--variants", "poly")
    yield "predict-controls", (
        "evaluate_floor_relations",
        "predict",
        "--label",
        "controls",
        "--controls-only",
        "--variants",
        "full",
        *CONTROLS,
        "poly",
        "--roles",
        *BENCHMARK,
    )
    yield "report-controls", (
        "evaluate_floor_relations",
        "score",
        "--label",
        "controls",
        "--roles",
        *BENCHMARK,
    )


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sources():
    files = [*PROJECT.glob("portallayout/*/*relation*.py"), *PROJECT.glob("tools/*relation*.py")]
    return {
        str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)
    }


def complete(root, name):
    if name == "folds":
        status = read(root / "folds/status.json")
        return (
            status.get("stage") == "finished"
            and status.get("count") == 15
            and status.get("epochs") == 60
            and status.get("limit") is None
            and len(list((root / "folds").glob("f*_Z3_*/complete.json"))) == 15
        )
    if name in EXPECTED:
        status = read(root / ("status_" + name + ".json"))
        pattern = "stanford/*/*.pkl.gz" if name.startswith("stanford") else "zind/*/*/*.pkl.gz"
        return (
            status.get("complete")
            and status["count"] == EXPECTED[name]
            and sum(1 for _ in (root / "observations" / name).glob(pattern)) == EXPECTED[name]
        )
    if name.startswith("poly-"):
        role = name.split("-")[1]
        status = read(root / "poly" / role / "progress.json")
        return status.get("complete") and status["count"] == EXPECTED[role]
    return None


def producer_lock(root, name):
    if name in EXPECTED:
        return root / ("prepare-" + name + ".lock")
    if name == "folds":
        return root / "folds/training.lock"
    if name.startswith("poly-"):
        return root / "poly" / name.split("-")[1] / "prepare.lock"


def wait(root, name, update):
    path = producer_lock(root, name)
    if not path or not path.exists():
        return
    with path.open("rb") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                update("waiting", name)
                time.sleep(30)


MIB = 2**20
# Upper budgets per stage, in addition to the reserved free space. Floor
# packets measured 19 KiB/view, 35,747 training views are recomputable.
BUDGET = dict(
    fresh=256,
    selection=80,
    calibration=80,
    test=192,
    train=1024,
    folds=96,
    baselines=128,
    fit=64,
    predict=192,
    report=384,
    controls=224,
    **{"predict-controls": 112, "report-controls": 224},
)


def check_space(root, name, scratch):
    transient = name == "train" and scratch is not None
    budget = 8 if transient else BUDGET.get(name, 64)
    if shutil.disk_usage(root).free < (640 + budget) * MIB:
        raise RuntimeError(f"Insufficient space for {name}: need {640+budget} MiB including reserve")
    if transient and shutil.disk_usage(scratch.parent).free < (1536 + BUDGET["train"]) * MIB:
        raise RuntimeError("Temporary volume needs 2560 MiB including reserve")


def bind_training_cache(root, scratch):
    # Only the regenerable packet subtree goes to scratch. Never redirect
    # existing files, checkpoints, observations from another role or reports.
    link = root / "observations/train/zind"
    link.parent.mkdir(exist_ok=True, parents=True)
    if link.is_symlink():
        if Path(os.readlink(link)) != scratch:
            raise ValueError("The cache destination has changed")
    elif link.exists() or scratch.exists():
        raise FileExistsError("A fresh cache requires two unused paths")
    scratch.mkdir(mode=0o700, exist_ok=True)
    st = scratch.lstat()
    if scratch.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("Expected private, owner-only training scratch")
    if not link.is_symlink():
        link.symlink_to(scratch, target_is_directory=True)


def wait_for_producers(root, update):
    # Never compete with an existing service or relaunch one that failed.
    for name in ("selection", "fresh", "poly-selection", "folds"):
        wait(root, name, update)
    for name in ("selection", "fresh", "folds"):
        if not complete(root, name):
            raise RuntimeError("Incomplete external job: " + name)


def run(root, scratch=None, after_existing=False):
    root.mkdir(exist_ok=True, parents=True)
    commands = dict(stages(root))
    contract = dict(
        stages={k: list(v) for k, v in commands.items()},
        expected=EXPECTED,
        root=str(root),
        scratch=str(scratch) if scratch else None,
        after_existing=after_existing,
        python=sys.executable,
        files=sources(),
    )
    identity = root / "pipeline_contract.json"
    if identity.exists() and read(identity) != contract:
        raise ValueError("Changed pipeline contract. Use a separate root for a changed study.")
    save(identity, contract)
    path = root / "pipeline.json"
    done = read(path).get("done", [])
    if done != list(commands)[: len(done)]:
        raise ValueError("Invalid completed stage order")

    def update(state, name, **extra):
        status = dict(
            state=state,
            stage=name,
            done=done,
            pid=os.getpid(),
            free_mib=shutil.disk_usage(root).free // 2**20,
            time=datetime.datetime.now().astimezone().isoformat(),
            **extra,
        )
        save(path, status)
        if state != "waiting":
            print(status, flush=True)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if after_existing:
        try:
            wait_for_producers(root, update)
        except Exception as exc:
            update("failed", "prerequisites", error=str(exc))
            raise
    for name, args in commands.items():
        # After a reboot only regenerate missing training packets. Completed
        # fits still use the exact original signature and checkpoint bytes.
        restoring = (
            name == "train"
            and name in done
            and scratch is not None
            and len(done) < len(commands)
            and not complete(root, name)
        )
        if name in done and not restoring:
            continue
        try:
            wait(root, name, update)
            if sources() != contract["files"]:
                raise ValueError("Source changed after launch")
            if not complete(root, name):
                check_space(root, name, scratch)
                if name == "train" and scratch is not None:
                    bind_training_cache(root, scratch)
                command = [
                    sys.executable,
                    "-Bu",
                    "-m",
                    "tools." + args[0],
                    *args[1:],
                    "--root",
                    str(root),
                ]
                logfile = root / (name + ".log")
                with logfile.open("a") as log:
                    print(command, file=log, flush=True)
                    with subprocess.Popen(
                        command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT
                    ) as job:
                        update("running", name, command=command, log=str(logfile), child=job.pid)
                        if job.wait():
                            raise RuntimeError(f"Exit {job.returncode}. See {logfile}")
                if producer_lock(root, name) and not complete(root, name):
                    raise ValueError("Incomplete or mismatched coverage: " + name)
            if not restoring:
                done.append(name)
            update("completed", name)
        except Exception as exc:
            update("failed", name, error=str(exc))
            raise
    update("finished", "report-controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument(
        "--after-existing",
        action="store_true",
        help="Require completed external selection, fresh and fold jobs before starting any step",
    )
    parser.add_argument(
        "--scratch", type=Path, help="New private location for regenerable train packets only"
    )
    parser.add_argument("--plan", action="store_true", help="Print the commands without starting jobs")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.plan:
        for name, command in stages(root):
            print(name, *command, "--root", root)
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, args.scratch.absolute() if args.scratch else None, args.after_existing)


if __name__ == "__main__":
    main()
