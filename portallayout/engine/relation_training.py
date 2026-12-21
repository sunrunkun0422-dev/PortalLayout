"""Training and selection with independent house roles and restartable epochs."""

from pathlib import Path
import hashlib
import time

import numpy as np
import torch

from portallayout.continuation import relation_inputs as data, inputs
from portallayout.engine import relation_data as io
from portallayout.evaluation import floor_relations as metrics
from portallayout.geometry.floor_relations import refine
from portallayout.losses import floor_relations as loss
from portallayout.models.floor_relations import FloorRelations

VARIANTS = ("full", "wo", "none", "mlp", "detached", "entropy", "poly")
SCHEDULE = (30, 20, 30)


def active(variant):
    return {"none": "", "wo": "WO"}.get(variant, "WPO")


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def folder_for(root, seed, variant, profile):
    run = "visual_" + data.signature(source())[:12]
    return root / "models" / run / profile / (variant + "_" + str(seed))


def source():
    dirs = [
        "engine/relation_training",
        "engine/relation_data",
        "models/floor_relations",
        "losses/floor_relations",
        "geometry/floor_relations",
        "datasets/floor_relations",
        "datasets/floor_relation_labels",
        "datasets/relation_visual",
        "evaluation/floor_relations",
        "datasets/opening_pair_supervision",
    ]
    return {s: inputs.digest(data.PROJECT / "portallayout" / (s + ".py")) for s in dirs}


def restrict(g, variant):
    if variant != "wo":
        return g
    # No portal messages, graph edges or portal auxiliary loss during WO retraining.
    return {k: v[:0] if k.startswith("portal") or k in ("origins", "rays") else v for k, v in g.items()}


def geometry_loss(model, ex, device, variant, stage):
    g = restrict(io.move(ex["g"], device), variant)
    y = io.move(ex["y"], device)
    if variant == "wo":
        y["portal_prob"] = y["portal_prob"][:0]
    p = model(g)
    terms = loss.supervised(g, p, y, stage)
    if stage == 3:
        r = refine(g, p, active=active(variant), detach=variant == "detached")
        terms["layout"] = loss.geometry(
            g, r["xy"], *(io.move(ex[k], device) for k in ("reference", "inner", "static"))
        )
    return terms


def epoch(model, opt, train, seed, iteration, device, variant, stage):
    model.train()
    order = np.random.default_rng([seed, iteration]).permutation(len(train))
    logs = {}
    for offset in range(0, len(order), 8):
        ids = order[offset : offset + 8]
        opt.zero_grad(set_to_none=True)
        for i in ids:
            terms = geometry_loss(model, train[i], device, variant, stage)
            total = sum(terms.values())
            if not torch.isfinite(total):
                raise FloatingPointError((train[i]["group"], terms))
            (total / len(ids)).backward()
            for key, value in terms.items():
                logs[key] = logs.get(key, 0.0) + value.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return {key: float(value / len(order)) for key, value in logs.items()}


@torch.no_grad()
def validate(model, val, device, variant):
    model.eval()
    rows = []
    for ex in val:
        g = restrict(io.move(ex["g"], device), variant)
        p = model(g)
        # Select the primary geometry branch independently of opening calibration.
        result = refine(g, p, active=active(variant).replace("P", ""))
        output = io.reconstruct(ex["base"], g, result["xy"])
        row = metrics.score(output, ex["truth"], ex["multi"])
        baseline = ex["baseline"]
        rows.append((row, baseline))

    def delta(k):
        values = [x[k] - y[k] for x, y in rows if None not in (x[k], y[k])]
        return float(np.mean(values)) if values and len(values) == len(rows) else None

    inners = [x["inner_m"] for x, y in rows if x["inner_m"] is not None]
    gain, miss = delta("iou2d"), delta("missing_m2")
    coverage = all(
        x["valid"] >= y["valid"] and x["failed"] <= y["failed"] and x["inner_valid"] >= y["inner_valid"]
        for x, y in rows
    )
    eligible = bool(
        inners and coverage and gain is not None and gain > -0.001 and miss is not None and miss <= 0.05
    )
    return dict(
        inner_m=float(np.mean(inners)) if inners else None,
        inner_n=len(inners),
        n=len(rows),
        delta_iou=gain,
        delta_missing_m2=miss,
        coverage_ok=coverage,
        eligible=eligible,
    )


def snapshot(examples):
    # Include both predicted graphs and offline supervision in the resume signature.
    digest = hashlib.sha256()
    for ex in examples:
        digest.update(data.signature([ex["group"], ex["truth"], ex["base"]]).encode())
        for rec in (ex["g"], ex["y"]):
            for name, v in sorted(rec.items()):
                if torch.is_tensor(v):
                    digest.update(name.encode())
                    digest.update(v.numpy().tobytes())
    return digest.hexdigest()


def fit(root, seed, variant, device, profile="oof", limit=None):
    if (profile == "smoke") != (limit is not None):
        raise ValueError("Use a separate smoke profile for abbreviated runs")
    folder = folder_for(root, seed, variant, profile)
    roles = ("fresh",) if profile in ("smoke", "fresh") else ("fresh", "train")
    backend = "poly" if variant == "poly" else "portal"
    if "train" in roles and backend != "poly":
        folded = inputs.read(root / "observations/train/contract.json")["folds"]
        if folded != (profile == "oof"):
            raise ValueError("Folded and in-sample baselines must use distinct roots")
    with data.lock(folder, "train"):
        schedule = (1, 1, 1) if limit else SCHEDULE
        print("Loading", folder, roles, flush=True)
        train = [
            x
            for x in io.samples(root, roles, seed, backend, limit, variant == "entropy")
            if len(x["g"]["keys"]) >= 2
        ]
        val = list(
            io.samples(
                root,
                ("selection",),
                seed,
                backend,
                min(limit, 4) if limit else None,
                variant == "entropy",
            )
        )
        if not train or not val:
            raise ValueError("No usable training or selection floors")
        if {e["group"].split("/")[0] for e in train} & {e["group"].split("/")[0] for e in val}:
            raise ValueError("Housing leakage")
        for x in val:
            x["baseline"] = metrics.score(x["base"], x["truth"], x["multi"])
        spec = dict(
            seed=seed,
            variant=variant,
            device=device,
            torch=str(torch.__version__),
            profile=profile,
            schedule=list(schedule),
            limit=limit,
            source=source(),
            observations={
                r: inputs.digest(root / "observations" / r / "contract.json")
                for r in (*roles, "selection")
            },
            train=snapshot(train),
            selection=snapshot(val),
            n_train=len(train),
            n_val=len(val),
        )
        sig = data.frozen(folder / "contract.json", spec)
        last = folder / "last.pt"
        if (folder / "complete.json").is_file():
            return load(root, seed, variant, profile, "cpu")[1]
        torch.manual_seed(seed)
        model = FloorRelations(variant != "mlp").to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=1.0e-4)
        history, best, best_epoch = [], None, 0
        if last.exists():
            resume = torch.load(last, map_location="cpu")
            if resume["sig"] != sig:
                raise ValueError("Resume identity changed")
            model.load_state_dict(resume["model"])
            opt.load_state_dict(resume["opt"])
            history, best, best_epoch = resume["history"], resume["best"], resume["best_epoch"]
            torch.set_rng_state(resume["rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(resume["gpu_rng"])
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for ep in range(len(history) + 1, sum(schedule) + 1):
            t0 = time.monotonic()
            stage = int(np.searchsorted(np.cumsum(schedule), ep)) + 1
            opt.param_groups[0]["lr"] = 5.0e-5 if stage == 3 else 3.0e-4
            losses = epoch(model, opt, train, seed, ep, device, variant, stage)
            selection = validate(model, val, device, variant)
            if stage == 3 and selection["eligible"] and (best is None or selection["inner_m"] < best):
                best, best_epoch = selection["inner_m"], ep
                checkpoint(folder / "best.pt", dict(model=model.state_dict(), epoch=ep, sig=sig))
            row = dict(
                epoch=ep,
                stage=stage,
                losses=losses,
                selection=selection,
                best=best,
                best_epoch=best_epoch,
                seconds=time.monotonic() - t0,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
            )
            history.append(row)
            checkpoint(
                last,
                dict(
                    sig=sig,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    history=history,
                    rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                    best=best,
                    best_epoch=best_epoch,
                ),
            )
            inputs.save(folder / "history.json", history)
            inputs.save(folder / "status.json", row)
            print(folder.name, row, flush=True)
        status = dict(
            sig=sig,
            epochs=len(history),
            best_epoch=best_epoch,
            eligible=best is not None,
            state="selected" if best is not None else "selection_infeasible",
            sha256=inputs.digest(folder / ("best.pt" if best is not None else "last.pt")),
        )
        inputs.save(folder / "complete.json", status)
        return status


def load(root, seed, variant, profile, device):
    folder = folder_for(root, seed, variant, profile)
    spec = inputs.read(folder / "contract.json")
    done = inputs.read(folder / "complete.json")
    path = folder / ("best.pt" if done["eligible"] else "last.pt")
    if (
        spec["source"] != source()
        or done["sig"] != data.signature(spec)
        or done["sha256"] != inputs.digest(path)
        or (spec["variant"], spec["seed"], spec["profile"]) != (variant, seed, profile)
    ):
        raise ValueError("Model fingerprint mismatch: " + str(folder))
    state = torch.load(path, map_location="cpu")
    if state["sig"] != done["sig"]:
        raise ValueError("Wrong checkpoint")
    model = FloorRelations(variant != "mlp")
    model.load_state_dict(state["model"])
    return model.to(device).eval(), done
