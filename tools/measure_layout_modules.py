"""Run the paired two/four-view module study on the 103 source selection rooms."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from portallayout.continuation import inputs, module_study as study
from portallayout.evaluation import benchmark_portal as portal
from tools.score_spatial_rooms import infer


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, workers):
    import torch
    old = inputs.old
    uids = inputs.groups()["selection"]
    names = [f"{arm}_{seed}" for seed in inputs.SEEDS for arm in ("T1", "T2")]
    models = portal.evaluate.frozen_models(old.ROOT, names)
    samples = {u: old.read_room(old.ROOT, u, visual=True) for u in uids}
    out.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), Path(study.__file__), Path(study.verify.__file__),
             Path(inputs.__file__), Path(portal.__file__), Path(infer.__code__.co_filename)]
    inputs.save(out / "run.json", dict(
        split="selection", inputs={u: samples[u]["view_ids"].tolist() for u in uids},
        models=models, phases=study.SAMPLING, device="cpu", torch=str(torch.__version__),
        code={p.name: inputs.digest(p) for p in files},
        manifest=inputs.digest(old.ROOT/"manifest.json"),
        visual=inputs.digest(old.ROOT/"visual_source.json")))
    save_table(out/"sweep.csv", [r for n in (2, 4) for u, s in samples.items()
                                 for r in study.evaluate_sweep(u, s, n)])
    print("Column sweep complete", flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool, torch.no_grad():
        for n in (2, 4):
            obs = {u: {k: v[:n] for k, v in inputs.public(s).items()} for u, s in samples.items()}
            for seed in inputs.SEEDS:
                single, fused = [infer(portal.evaluate.load_model(old.ROOT, f"{a}_{seed}", "cpu"),
                                       obs, "cpu") for a in ("T1", "T2")]
                jobs = ((u, seed, obs[u], single[u], fused[u], samples[u]["polygon"]) for u in uids)
                rows.extend(pool.map(study.evaluate_fits, jobs, chunksize=2))
                print(n, seed, len(rows), flush=True)
    save_table(out/"fits.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.workers)
