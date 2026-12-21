"""Prediction only. Truth joins and Oracle diagnostics live in a separate evaluator."""

from pathlib import Path
from time import monotonic

import numpy as np
import torch

from portallayout.continuation import inputs, relation_inputs as data
from portallayout.engine import relation_data as io, relation_training as train
from portallayout.evaluation.relation_controls import shuffle
from portallayout.geometry.floor_relations import refine
from portallayout.geometry.relation_local import local5
from portallayout.models.floor_relations import constraints

DESIGN = ("", "W", "P", "O", "WP", "WO", "PO", "WPO")
COMPARISONS = [
    ("C5", "M2"),
    ("C7", "C5"),
    ("C5", "FixedWO"),
    ("C7", "FixedWPO"),
    ("M2", "M0"),
    ("M2", "M1"),
    ("M2", "P0"),
    ("C5", "P0"),
    ("C7", "P0"),
    ("P2", "P0"),
    ("P3", "P2"),
    ("P2", "P1"),
    ("P3", "P1-open"),
    ("P-adapt", "P3"),
    ("C7", "Relations"),
    ("C7", "Weights"),
    ("C7", "Equal"),
    ("C7", "Half"),
    ("C7", "ShuffleW"),
    ("C7", "ShuffleP"),
    ("C7", "Release"),
    ("C7", "MLP"),
    ("C7", "Detached"),
    ("C7", "Entropy"),
    ("C5", "RetrainWO"),
    ("C0", "Retrain0"),
    ("Singles", "C5"),
    ("P-singles", "P2"),
    ("C5", "Local5"),
]


def load_models(root, seeds, profile, device, variants):
    return {s: {v: train.load(root, s, v, profile, device) for v in variants} for s in seeds}


def edges(g, p, tags):
    xy = g["xy"]
    wall = (xy + xy[g["next"]]) / 2.0
    room = xy.new_zeros((len(g["keys"]), 2)).index_add(0, g["room"], xy)
    room = room / torch.bincount(g["room"], minlength=len(room)).clamp_min(1)[:, None]
    # Show the predicted centre on the current host wall.
    a = xy[g["portals"]]
    d = xy[g["next"][g["portals"]]] - a
    normal = d.flip(1) * xy.new_tensor([1.0, -1.0])
    den = (normal[:, None] * g["rays"]).sum(-1)
    t = ((a - g["origins"]) * normal).sum(-1)[:, None] / torch.where(
        den.abs() > 1e-8, den, torch.ones_like(den)
    )
    portal = g["origins"] + (g["rays"] * t[..., None]).mean(1)
    out = []
    for flag, kind, loc, key in (
        ("W", "wall", wall, "wall_prob"),
        ("P", "portal", portal, "portal_prob"),
        ("O", "room", room, "conflict"),
    ):
        if flag in tags:
            for (a, b), w in zip(loc[g[kind + "_pairs"]].tolist(), p[key].tolist()):
                if w > 0:
                    out.append(dict(a=a, b=b, prob=w, kind=flag))
    return out


def predict_arms(g, p, seed, backend, thickness):
    if backend == "poly":
        yield "P1", "WO", constraints(g, p, "fixed", thickness), None
        yield "P1-open", "WPO", constraints(g, p, "fixed", thickness), None
        yield "P2", "WO", p, None
        yield "P3", "WPO", p, None
        return
    for i, tags in enumerate(DESIGN):
        yield "C" + str(i), tags, p, None
    yield "FixedWO", "WO", constraints(g, p, "fixed", thickness), None
    for arm, mode in (
        ("FixedWPO", "fixed"),
        ("Relations", "relations"),
        ("Weights", "weights"),
        ("Equal", "equal"),
        ("Half", "half"),
    ):
        yield arm, "WPO", constraints(g, p, mode, thickness), None
    for flag, kind in [("W", "wall"), ("P", "portal")]:
        _, changed, n = shuffle(g, p, kind, seed)
        yield "Shuffle" + flag, "WPO", changed, n
    yield "Release", "WPO", p, None


def _arrays(p):
    return {
        k: p[k].cpu().numpy()
        for k in (
            "wall_prob",
            "conflict",
            "portal_prob",
            "thickness",
            "wall_sigma",
            "reliability",
            "share",
        )
    }


@torch.no_grad()
def run_case(
    packet, root, role, seed, models, device, backends, fixed, singles=False, controls_only=False
):
    """Retain the exact frozen result if there are no effective updates."""
    from portallayout.evaluation import relation_review as review

    case = packet["case"]
    model, meta = models["full"]
    out, diagnostic, audit = {}, {}, []
    for backend in backends:
        base = io.base(packet, seed, backend, root, role)
        poly = backend == "poly"
        out["P0" if poly else "M2"] = dict(predictions=base)
        if not poly and not controls_only:
            out["Local5"] = dict(predictions=local5(base, packet["views"]))
            for name, tag in [("M0", "A4"), ("M1", "A7")]:
                out[name] = dict(predictions=packet["predictions"]["Z3_%d/%s" % (seed, tag)])
        g = io.move(io.graph(packet, base), device)
        p = model(g)
        diagnostic[backend] = _arrays(p)
        if not poly and not controls_only and role in ("calibration", "test"):
            audit.extend(dict(r, seed=seed) for r in review.candidates(case, g, p))

        def run(name, tags, graph, values, metadata, changed=None):
            started = monotonic()
            result = refine(graph, values, active=tags, release_angle=name == "Release")
            out[name] = dict(
                predictions=io.reconstruct(base, graph, result["xy"]),
                edges=edges(graph, values, tags),
                tags=tags,
                rejected=result["rejected"],
                camera_misses=result["camera_misses"],
                shuffle_changed=changed,
                seconds=monotonic() - started,
                selected=metadata["eligible"],
            )

        for arm, tags, values, changed in predict_arms(g, p, seed, backend, fixed["thickness"]):
            if controls_only and arm not in ("C0", "C5", "C7", "P3"):
                continue
            selection = (
                dict(eligible=fixed["feasible"])
                if arm in ("FixedWO", "FixedWPO", "P1", "P1-open")
                else meta
            )
            run(arm, tags, g, values, selection, changed)
        if singles:
            augmented = io.move(io.graph(packet, base, singles=True), device)
            run("P-singles" if poly else "Singles", "WO", augmented, model(augmented), meta)
        for variant, (net, metadata) in models.items():
            if variant == "full" or (variant == "poly") != poly:
                continue
            graph = (
                io.move(io.graph(packet, base, seed), device)
                if variant == "entropy"
                else train.restrict(g, variant)
            )
            arm = dict(
                wo="RetrainWO",
                none="Retrain0",
                poly="P-adapt",
                mlp="MLP",
                detached="Detached",
                entropy="Entropy",
            )[variant]
            run(arm, train.active(variant), graph, net(graph), metadata)
    return dict(arms=out, diagnostic=diagnostic, review=audit)


def output_folder(root, profile, label):
    return root / "predictions" / profile / label


def path_for(folder, role, case):
    return folder / role / (data.bc.case_key(case) + ".pkl.gz")


def infer(
    root,
    profile,
    label,
    role,
    device,
    seeds,
    variants,
    backends,
    limit=None,
    singles=False,
    controls_only=False,
):
    from portallayout.evaluation import relation_review, relation_controls

    folder = output_folder(root, profile, label)
    models = load_models(root, seeds, profile, device, variants)
    if profile == "smoke":
        fixed = dict(thickness=0.12, feasible=False, status="preview")
    else:
        fixed = inputs.read(root / "fixed.json")
        checksum = fixed.pop("checksum")
        if (
            checksum != data.signature(fixed)
            or fixed["smoke"]
            or list(seeds) != fixed["contract"]["seeds"]
            or fixed["contract"]["observations"]
            != inputs.digest(root / "observations/selection/contract.json")
        ):
            raise ValueError("Missing or inconsistent selection lock")
        fixed = dict(
            thickness=fixed["thickness"],
            feasible=fixed["feasible"],
            status=fixed["status"],
            checksum=checksum,
        )
    # The blind audit uses only the PortalLayout stream. Historical PolyLayout
    # benchmark checkpoints do not include the calibration split.
    active_backends = [b for b in backends if role != "calibration" or b == "portal"]
    if not active_backends:
        raise ValueError("Calibration requires the portal backend")
    trial = dict(
        profile=profile,
        fixed=fixed,
        models={str(s): {k: v[1] for k, v in a.items()} for s, a in models.items()},
        seeds=list(seeds),
        backends=list(backends),
        device=device,
        singles=singles,
        controls_only=controls_only,
        code={
            p.name: inputs.digest(p)
            for p in map(Path, (__file__, relation_review.__file__, relation_controls.__file__))
        },
    )
    uid = data.frozen(folder / "contract.json", trial)
    sig = data.frozen(
        folder / role / "contract.json",
        dict(
            experiment=uid,
            role=role,
            backends=active_backends,
            limit=limit,
            observations=inputs.digest(root / "observations" / role / "contract.json"),
        ),
    )
    start = monotonic()
    audit = []
    n = 0
    for packet in io.observations(root, role, limit):
        case = packet["case"]
        path = path_for(folder, role, case)
        if not path.exists():
            rows = {
                s: run_case(
                    packet,
                    root,
                    role,
                    s,
                    models[s],
                    device,
                    active_backends,
                    fixed,
                    singles,
                    controls_only,
                )
                for s in seeds
            }
            data.pack(path, dict(case=case, rows=rows, sig=sig))
        saved = data.unpack(path)
        if saved["case"] != case or saved["sig"] != sig:
            raise ValueError("Changed prediction checkpoint " + str(path))
        # Pool all three frozen seeds and deduplicate by predicted location
        # across seeds before drawing the blinded household sample.
        for seed in seeds:
            audit.extend(saved["rows"][seed]["review"])
        n += 1
        state = dict(
            role=role,
            groups=n,
            seconds=monotonic() - start,
            last=data.bc.case_key(case),
            complete=False,
        )
        inputs.save(folder / role / "progress.json", state)
        if n % 10 == 0:
            print(state, flush=True)
    if not n:
        raise ValueError("No cases for " + role)
    if not controls_only and role in ("calibration", "test") and "portal" in backends:
        relation_review.export(audit, folder / "blind" / role, role)
    inputs.save(folder / role / "progress.json", dict(state, complete=True))
