"""Frozen PolyLayout joint backend for the source-side relation experiment.

The PortalLayout interpreter supplies only known-pose inference JSON. The
sibling PolyLayout interpreter keeps its own dependencies and never imports the
PortalLayout training frontend. Checkpoints retain multi-view rooms only.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from portallayout.evaluation import benchmark_cases as bc, benchmark_runner as runner


ROLES = ("fresh", "train", "selection")


def _folder(root, role):
    if role not in ROLES:
        raise ValueError("Unexpected source role " + role)
    return Path(root) / "poly" / role


def _path(folder, case):
    return folder / "predictions" / (bc.case_key(case) + ".json")


def _multi(case):
    return {key for key, views in case["rooms"].items() if len(views) >= 2}


def load(root, role, case):
    """Load checked joint predictions. The caller adds its common single-view rooms."""
    folder = _folder(root, role)
    contract = bc.read(folder / "contract.json")
    bc.check(contract["role"] == role, "PolyLayout role mismatch")
    row = runner.checked_result(_path(folder, case), case, bc.signature(contract))
    bc.check(set(row["predictions"]) == _multi(case), "Incomplete PolyLayout room set")
    return row["predictions"]


def prepare(root, role, limit=None):
    """Run from bi_layout. A limited prefix is resumable under the same contract."""
    from portallayout.continuation import relation_inputs as source
    root = Path(root).resolve()
    folder = _folder(root, role)
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive limit")
    with source.lock(folder, "prepare") as lock, TemporaryDirectory(prefix="poly_inputs_") as tmp:
        cases = Path(tmp) / "cases.jsonl"
        with cases.open("w", encoding="utf-8") as stream:
            for case in source.cases(role, limit):
                stream.write(json.dumps(case, allow_nan=False) + "\n")
        env = dict(os.environ, MPLCONFIGDIR=tmp, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([str(runner.POLY), "-Bu", "-m", "portallayout.engine.relation_poly",
                        str(root), role, str(cases)], check=True, cwd=bc.PROJECT, env=env,
                       pass_fds=(lock.fileno(),))


def _contract(role):
    from portallayout.evaluation import benchmark_poly as backend, benchmark_recovery as recovery
    frozen = runner.contract("poly", "cuda")
    previous = bc.read(bc.DEFAULT_ROOT / "poly_contract.json")
    bc.check(frozen["model"] == previous["model"] and frozen["files"] == previous["files"],
             "The released variable-view benchmark adapter or model changed")
    # Hash the working files too. The sibling checkout may contain local research extensions.
    upstream = backend.backend.POLY / "pixloc/pixlib"
    code = {str(p.relative_to(upstream)): bc.sha(p) for subdir in ("models", "geometry")
            for p in sorted((upstream / subdir).glob("*.py"))}
    paths = [Path(__file__), Path(recovery.__file__), bc.PROJECT / "tools/prepare_relation_poly.py",
             bc.PROJECT / "portallayout/continuation/relation_inputs.py",
             bc.PROJECT / "experiments/layout_transfer/round1_20261220/rooms.json"]
    paths += [bc.ZIND / "index" / (name + ".csv") for name in ("rooms", "floors", "observations")]
    return dict(role=role, joint=frozen, source={str(p.relative_to(bc.PROJECT)): bc.sha(p)
                                               for p in paths}, upstream=code,
                seed=backend.floor.SEED, first_pass="joint", retry="bounded_edges_on_cuda_oom")


def _predict(case, cache):
    """Keep the published pass as the first attempt, including every view and room."""
    import torch
    from portallayout.evaluation import benchmark_poly as backend, benchmark_recovery as recovery
    if not _multi(case):
        return {}, None
    try:
        return backend.run(case, cache, "cuda", stock=False), None
    except torch.OutOfMemoryError:
        pass
    # Release the failed frame and preserve the same optimization and view set.
    torch.cuda.empty_cache()
    from pixloc.pixlib.models.base_optimizer import BaseOptimizer
    checks = recovery.verify_equations(torch, BaseOptimizer, "cuda")
    with recovery.bounded_edges(torch, BaseOptimizer) as stats:
        predictions = backend.run(case, cache, "cuda", stock=False)
    return predictions, dict(reason="cuda_oom", checks=checks, statistics=stats)


def _process(root, role, cases, contract):
    import torch
    folder = _folder(root, role)
    stamp = folder / "contract.json"
    if stamp.exists():
        bc.check(bc.read(stamp) == contract, "PolyLayout contract changed. Use a fresh output root.")
    else:
        bc.save(stamp, contract)
    digest = bc.signature(contract)
    manifest = {}
    with cases.open(encoding="utf-8") as f:
        for line in f:
            case = json.loads(line)
            key = bc.case_key(case)
            bc.check(case["dataset"] == "zind" and case["draw"] == 0 and key not in manifest,
                     "Expected distinct full-view ZInD floors")
            manifest[key] = bc.signature(case)
    bc.check(manifest, "Empty role " + role)
    listing = folder / "manifest.json"
    previous = bc.read(listing) if listing.exists() else {}
    common = min(len(previous), len(manifest))
    bc.check(list(previous.items())[:common] == list(manifest.items())[:common],
             "Changed PolyLayout case order or observations")
    if len(previous) < len(manifest):
        bc.save(listing, manifest)
    start = time.monotonic()
    status = folder / "progress.json"
    progress = dict(role=role, pid=os.getpid(), total=len(manifest), count=0, new=0,
                    reused=0, rooms=0, views=0, seconds=0., complete=False, contract=digest)
    with TemporaryDirectory(prefix="poly_cache_") as tmp, cases.open(encoding="utf-8") as stream:
        for line in stream:
            case = json.loads(line)
            path = _path(folder, case)
            progress["current"] = bc.case_key(case)
            bc.save(status, progress)
            try:
                if path.exists():
                    load(root, role, case)
                    progress["reused"] += 1
                else:
                    begin = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    predictions, recovery = _predict(case, Path(tmp))
                    bc.check(set(predictions) == _multi(case), "Inconsistent multi-view predictions")
                    xy = {r: dict(status=v["status"], xy=v["xy"]) for r, v in predictions.items()}
                    bc.save(path, dict(case=bc.signature(case), contract=digest, predictions=xy,
                                       checksum=bc.signature(xy), seconds=time.monotonic()-begin,
                                       peak_mib=torch.cuda.max_memory_allocated()/2**20, recovery=recovery))
                    progress["new"] += 1
            except Exception as exc:
                progress["error"] = str(exc)
                bc.save(status, progress)
                raise
            progress["count"] += 1
            progress["rooms"] += len(_multi(case))
            progress["views"] += sum(len(v) for v in case["rooms"].values() if len(v) >= 2)
            progress.update(seconds=round(time.monotonic()-start, 2), last=progress.pop("current"))
            bc.save(status, progress)
            print(progress, flush=True)
    progress["complete"] = True
    bc.save(status, progress)


if __name__ == "__main__":
    directory, role_name, filename = sys.argv[1:]
    _process(Path(directory), role_name, Path(filename), _contract(role_name))
