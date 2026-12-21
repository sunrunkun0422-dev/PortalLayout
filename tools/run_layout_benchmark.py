"""Paired known-pose benchmarks. Invoke from the project root with python -m."""
import argparse
import fcntl
import os
import subprocess
from pathlib import Path

from portallayout.evaluation.benchmark_cases import DEFAULT_ROOT, PROJECT, prepare, save
from portallayout.evaluation.benchmark_runner import POLY, PORTAL, run_locked, select_cases


def pipeline(args):
    """Serialize GPU jobs, resume a partial run, and publish after each cohort."""
    cases, manifest = prepare(args.root)
    subset = select_cases(cases, args)
    groups = {c["group"] for c in subset}
    strict = [g for g in manifest["strict"] if g in groups]
    others = sorted(g for g in groups if "/" in g and g not in strict)
    areas = sorted(g for g in groups if g.startswith("area_"))
    errors = []
    status = args.root / "pipeline.json"
    with (args.root / "pipeline.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(status, dict(stage="waiting_for_gpu", pid=os.getpid()))
        with (args.root / "gpu.lock").open("a") as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX)

        def invoke(stage, selected=None, method=None, budget=None, draw=None):
            exe = PORTAL if stage == "portal" else POLY
            options = ["--root", str(args.root), "--workers", str(args.workers), "--device", args.device]
            if stage != "score":
                options += ["--method", method or args.method, "--budget", budget or args.budget]
                draw = args.draw if draw is None else draw
                if draw is not None:
                    options += ["--draw", str(draw)]
                for group in selected:
                    options.extend(["--group", group])
                if args.fail_fast:
                    options.append("--fail-fast")
            record = dict(stage=stage, groups=selected, options=options, previous_errors=list(errors))
            save(status, record)
            print("Starting", stage, (selected or [])[:3], "groups", len(selected or []), flush=True)
            code = subprocess.call([str(exe), "-Bu", "-m", "tools.run_layout_benchmark",
                                    stage, *options], cwd=PROJECT)
            if code:
                errors.append(dict(stage=stage, groups=selected, exit=code))
                if args.fail_fast:
                    raise SystemExit("Failed stage " + stage)

        invoke("portal", sorted(groups))
        dual = args.budget != "all" and args.draw in (None, 1)
        if areas and dual and args.method != "joint":
            invoke("poly", areas, method="stock", budget="two")
        invoke("score")
        if "0528/floor_01" in strict and dual:
            invoke("poly", ["0528/floor_01"], budget="two", draw=1)
        # Keep the paired areas intact. Large ZInD batches share model startup
        # and line caches, then release GPU memory before refreshing the report.
        cohorts = [strict, areas] + [others[i:i+36] for i in range(0, len(others), 36)]
        for cohort in cohorts:
            if cohort:
                invoke("poly", cohort)
                invoke("score")
        save(status, dict(stage="incomplete" if errors else "finished", errors=errors))
    if errors:
        raise SystemExit("Incomplete stages, see " + str(status))


def poly_batches(cases, limit=8):
    """Bound host allocator growth. Never split a solver group or its draws."""
    sizes = {}
    for case in cases:
        n = sum(len(v) for v in case["rooms"].values() if len(v) >= 2)
        key = case["group"]
        sizes[key] = max(sizes.get(key, 0), n)
    batch = []
    for key, n in sizes.items():
        if batch and (len(batch) == limit or n >= 60):
            yield batch
            batch = []
        if n >= 60:
            yield [key]
        else:
            batch.append(key)
    if batch:
        yield batch


def run_poly(args):
    # Releasing the entire process also releases CPU allocations held by the
    # upstream extractor. Keep fixed per-group seeds and the same checkpoint root.
    cases, _ = prepare(args.root)
    batches = list(poly_batches(select_cases(cases, args)))
    if len(batches) == 1:
        return run_locked(args)
    failures = []
    for batch in batches:
        command = [str(POLY), "-Bu", "-m", "tools.run_layout_benchmark", "poly",
                   "--root", str(args.root), "--device", args.device, "--workers", str(args.workers),
                   "--budget", args.budget, "--method", args.method]
        if args.draw is not None:
            command.extend(["--draw", str(args.draw)])
        if args.fail_fast:
            command.append("--fail-fast")
        for group in batch:
            command.extend(["--group", group])
        print("PolyLayout worker groups", batch, flush=True)
        if subprocess.call(command, cwd=PROJECT):
            failures.append(batch)
            if args.fail_fast:
                break
    if failures:
        raise SystemExit("Incomplete PolyLayout workers: " + str(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "portal", "poly", "score", "all"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", choices=["both", "zind", "stanford"], default="both")
    parser.add_argument("--budget", choices=["two", "all", "both"], default="both")
    parser.add_argument("--method", choices=["stock", "joint", "both"], default="both",
                        help="PolyLayout implementation. Portal always produces B and C together.")
    parser.add_argument("--group", action="append", help="Repeat for multiple house/floor or area keys")
    parser.add_argument("--draw", type=int, choices=range(6), help="0 for all views, 1 to 5 for capped input")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage == "prepare":
        print(prepare(args.root)[1]["totals"])
        return
    if args.stage in ("poly", "all") and args.method == "stock":
        if args.budget == "all" or args.draw == 0:
            parser.error("The stock baseline requires two-view inputs")
        args.budget = "two"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1" if args.stage != "poly" else "2"
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.stage == "all":
        pipeline(args)
    elif args.stage == "score":
        from portallayout.evaluation.benchmark_report import report
        report(args.root)
    elif args.stage == "poly":
        run_poly(args)
    else:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)  # PyTorch 1.12
        run_locked(args)


if __name__ == "__main__":
    main()
