"""Case-level atomic checkpoints shared between the two inference environments."""
import fcntl
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from portallayout.evaluation.benchmark_cases import (
    ARCHIVE, PROJECT, SEEDS, case_key, check, prepare, read, save, sha, signature,
)

PORTAL = Path(os.environ.get("PORTAL_PYTHON", sys.executable))
POLY = PROJECT.parent / "PolyLayout/.venv/bin/python"


def contract(engine, device):
    import torch
    gpu = torch.cuda.get_device_name() if device == "cuda" else None
    files = [Path(__file__), Path(__file__).with_name("benchmark_cases.py"),
             Path(__file__).with_name("benchmark_" + engine + ".py")]
    if engine == "portal":
        spec = read(ARCHIVE / "run/portal/contract.json")
        files += [PROJECT / rel for rel in spec["sources"]]
        files += [ARCHIVE / "run/portal" / ("predictions_" + seed + ".json") for seed in SEEDS]
        files += [PROJECT / ("experiments/polylayout_continuation/" + n + ".py")
                  for n in ("common", "train", "model", "topology")]
        files += [PROJECT / "portallayout/continuation/inputs.py",
                  PROJECT / "experiments/polylayout_four_view/observe.py",
                  PROJECT / "portallayout/models/bi_layout.py",
                  PROJECT / "portallayout/geometry/candidate_local_portal_geometry.py"]
        files += [PROJECT / "experiments/spatial_continuation/runs/frozen" / (n + ".json")
                  for n in ("inputs", "views")]
        for name, expected in spec["sources"].items():
            check(sha(PROJECT / name) == expected, "Frozen source changed " + name)
        for name, model in spec["models"].items():
            path = PROJECT / "experiments/polylayout_continuation/runs/first/models" / name / "best.pt"
            check(sha(path) == model["sha256"], "Checkpoint changed " + name)
        for name, expected in read(ARCHIVE / "summary.json")["hashes"].items():
            if "predictions_" in name:
                check(sha(PROJECT / name) == expected, "Archived predictions changed " + name)
    else:
        spec = read(PROJECT / "experiments/polylayout_0528_all55/contract.json")
        files += [Path(__file__).with_name(n + ".py") for n in
                  ("polylayout_floor", "polylayout_joint", "stanford_views", "stanford_full")]
        files += [PROJECT / "experiments/polylayout_four_view/polylayout_backend.py"]
        files += [PROJECT / "experiments" / name for name in ("polylayout_gap_diagnosis/cutter.py",
                  "polylayout_zind/zind.py", "polylayout_zind/infer.py")]
        files += sorted((ARCHIVE / "run/poly_stream").glob("*/inference.json"))
        from experiments.polylayout_four_view import polylayout_backend as backend
        check(backend._contract(device) == spec["contract"] or device != "cuda", "PolyLayout changed")
    return dict(engine=engine, device=device, gpu=gpu, torch=str(torch.__version__),
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
                model=spec, files={str(p.relative_to(PROJECT)): sha(p) for p in files})


def portal_pairs(case):
    results = {}
    for seed in SEEDS:
        records = read(ARCHIVE / "run/portal" / ("predictions_" + seed + ".json"))
        pair = {"B": {}, "C": {}}
        for row in records:
            key = row["scene"]
            if key in case["rooms"]:
                check(row["ids"] == [v["uid"] for v in case["rooms"][key]], "Changed pair " + key)
                pair["B"][key] = row["base"]
                pair["C"][key] = row["adaptive"]
        check(set(pair["C"]) == set(case["rooms"]), "Incomplete archived predictions")
        results[seed] = pair
    return results


def engines(case):
    return ("portal", "stock", "joint") if case["draw"] else ("portal", "joint")


def checkpoint(root, case, kind):
    return root / "predictions" / case_key(case) / (kind + ".json")


def checked_result(path, case, expected):
    row = read(path)
    check(row["case"] == signature(case) and row["contract"] == expected and
          row["checksum"] == signature(row["predictions"]), "Invalid checkpoint " + str(path))
    return row


def select_cases(cases, opts):
    selected = [c for c in cases if opts.dataset in ("both", c["dataset"]) and
                (not opts.group or c["group"] in opts.group) and
                opts.budget in ("both", c["budget"]) and
                (opts.draw is None or c["draw"] == opts.draw)]
    check(selected, "Empty case selection")
    if opts.group:
        check(set(opts.group) == {c["group"] for c in selected}, "Unknown group or incompatible budget")
    return selected


def predict(opts):
    import torch
    root = opts.root
    cases, _ = prepare(root)
    cases = select_cases(cases, opts)
    engine = opts.stage
    conf = contract(engine, opts.device)
    stamp = root / (engine + "_contract.json")
    if stamp.exists():
        check(read(stamp) == conf, "Inference contract changed. Use a separate root: " + str(stamp))
    else:
        save(stamp, conf)
    digest = signature(conf)
    if engine == "portal":
        from portallayout.evaluation import benchmark_portal as model
    else:
        from portallayout.evaluation import benchmark_poly as model
    tasks = [(case, k) for case in cases for k in engines(case) if
             (k == "portal") == (engine == "portal") and
             (engine == "portal" or opts.method in ("both", k))]
    check(tasks, "No compatible inference jobs")
    failed = []
    for i, (case, kind) in enumerate(tasks, 1):
        path = checkpoint(root, case, kind)
        if path.exists():
            checked_result(path, case, digest)
            continue
        check(shutil.disk_usage(root).free > 2 * 1024**3, "Low disk space, resume on the same root")
        name = case_key(case) + "/" + kind
        progress = dict(task=name, pid=os.getpid(), index=i, total=len(tasks),
                        time=datetime.now().astimezone().isoformat(), failures=failed)
        save(root / (engine + "_status.json"), progress)
        print("[%d/%d]" % (i, len(tasks)), name, flush=True)
        archived = case["dataset"] == "stanford" and case["draw"] == 1 and kind != "joint"
        if opts.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        try:
            if kind == "portal":
                out = portal_pairs(case) if archived else model.run(case, root, opts.device, opts.workers)
                check(set(out) == set(SEEDS), "Missing seed")
                for seed in SEEDS:
                    for branch in ("B", "C"):
                        check(set(out[seed][branch]) == {r for r, v in case["rooms"].items() if v},
                              "Missing PortalLayout room")
            else:
                multi = {r for r, v in case["rooms"].items() if len(v) >= 2}
                out = model.run(case, root, opts.device, stock=kind == "stock") if multi else {}
                check(set(out) == multi, "Missing PolyLayout room")
            if opts.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            peak = torch.cuda.max_memory_allocated() if opts.device == "cuda" else None
            save(path, dict(case=signature(case), contract=digest, kind=kind, predictions=out,
                            checksum=signature(out), archived=archived,
                            seconds=None if archived else elapsed, peak_bytes=None if archived else peak))
            print("  saved %.2fs" % elapsed, flush=True)
        except Exception as exc:
            message = traceback.format_exc()
            print(message, flush=True)
            failed.append(name)
            save(path.with_suffix(".error.json"), dict(error=message, **progress))
            if opts.device == "cuda":
                torch.cuda.empty_cache()
            if opts.fail_fast or len(failed) >= 3 and not any(
                    checkpoint(root, c, k).exists() for c, k in tasks[:i]):
                raise RuntimeError("Check failed inference job " + name) from exc
    save(root / (engine + "_status.json"), dict(task=None, index=len(tasks), total=len(tasks),
                                                 failures=failed, finished=datetime.now().isoformat()))
    if failed:
        raise RuntimeError("Incomplete inference jobs: %d, see %s_status.json" % (len(failed), engine))


def run_locked(opts):
    opts.root.mkdir(parents=True, exist_ok=True)
    with (opts.root / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predict(opts)
