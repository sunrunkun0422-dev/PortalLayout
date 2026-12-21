"""Wait for the main pipeline, then recover only missing edge OOM checkpoints."""
import argparse
import fcntl
import os
from pathlib import Path
import traceback

from portallayout.evaluation.benchmark_cases import DEFAULT_ROOT, check, prepare, read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    root = parser.parse_args().root.resolve()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    status = root / "recovery_status.json"
    with (root / "pipeline.lock").open("a") as guard:
        print("Waiting for main pipeline", flush=True)
        fcntl.flock(guard, fcntl.LOCK_EX)
        try:
            with (root / "gpu.lock").open("a") as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX)
                save(status, dict(stage="recover", pid=os.getpid()))
                from portallayout.evaluation.benchmark_recovery import recover
                recover(root, prepare(root)[0])
            from portallayout.evaluation.benchmark_report import report
            save(status, dict(stage="score", pid=os.getpid()))
            report(root)
            out = root.parent / "report" if root.name == "run" else root / "report"
            result = read(out / "summary.json")["progress"]
            check(result["done"] == result["total"] and result["complete_cases"] == result["cases"]
                  and result["replay_checks"] == result["replay_planned"]
                  and not result["replay_mismatch"] and not result["replay_missing"],
                  "Remaining failures or missing checks, see report")
            final = dict(stage="finished_after_recovery", progress=result)
            save(status, final)
            pipeline = root / "pipeline.json"
            if pipeline.exists() and read(pipeline)["stage"] == "incomplete":
                save(pipeline, dict(**final, first_pass=read(pipeline)))
        except Exception:
            save(status, dict(stage="failed", error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
