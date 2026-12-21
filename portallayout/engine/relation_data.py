"""Join persisted predictions with offline targets only in training or scoring."""

from functools import lru_cache

import numpy as np
import torch

from portallayout.continuation import relation_inputs as data
from portallayout.datasets.floor_relations import build_graph


def move(record, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in record.items()}


_source = lru_cache(maxsize=1)(data.source_contract)


def observations(root, role, limit=None):
    contract = data.inputs.read(root / "observations" / role / "contract.json")
    if contract["code"] != _source():
        raise ValueError("Frozen observation producers changed: " + role)
    sig = data.signature(contract)
    for case in data.cases(role, limit):
        packet = data.unpack(data.path_for(root, role, case))
        if packet["sig"] != sig or packet["case"] != case:
            raise ValueError("Changed input manifest or observation cache: " + case["group"])
        yield packet


def base(packet, seed, backend="portal", root=None, role=None):
    preds = packet["predictions"]["Z3_%s/hard" % seed]
    if backend == "portal":
        return preds
    case = packet["case"]
    single = {k: v for k, v in preds.items() if v["single"]}
    if role in ("fresh", "train", "selection"):
        from portallayout.engine.relation_poly import load

        poly = load(root, role, case)
    else:
        from portallayout.evaluation.round2_benchmark import _original

        arm = "stock" if case["draw"] else "joint"
        poly = next(
            rows for model, branch, _, rows, _ in _original(case) if model == "Poly" and arm == branch
        )
    return {
        k: (
            single[k]
            if k in single
            else dict(
                status=poly[k]["status"],
                xy=poly[k].get("xy"),
                floor_m=poly[k].get("floor_m"),
                height_m=poly[k].get("height_m"),
                single=False,
            )
        )
        for k, v in case["rooms"].items()
        if v
    }


def graph(packet, preds, entropy_seed=None, singles=False):
    views = packet["views"]
    if entropy_seed is not None:
        name = "Z3_%s" % entropy_seed
        views = {
            k: (
                [dict(v, entropy=packet["entropy"][k][name][i]) for i, v in enumerate(vs)]
                if k in packet["entropy"]
                else vs
            )
            for k, vs in views.items()
        }
    from portallayout.datasets.relation_visual import augment

    return augment(build_graph(preds, views, include_singles=singles), views)


def targets(packet, g):
    from portallayout.datasets.floor_relation_labels import labels
    from portallayout.evaluation.benchmark_geometry import truth

    case = packet["case"]
    gt = truth(case)
    label_dir = None
    if case["dataset"] == "zind":
        record = data.inventory()[case["group"]]
        subset = "train_20261021" if record["split"] == "train" else "val_test_20261216"
        label_dir = data.PROJECT / "data/ZInD-FloorSet-v1" / subset / "labels" / record["uid"]
    return gt, labels(g, gt, label_dir)


def reconstruct(preds, g, xy):
    result = dict(preds)
    index = g["room"].detach().cpu().numpy()
    points = xy.detach().cpu().numpy()
    unchanged = g["xy"].detach().cpu().numpy()
    for i, k in enumerate(g["keys"]):
        sel = index == i
        if not np.array_equal(points[sel], unchanged[sel]):
            result[k] = dict(preds[k], xy=points[sel].tolist())
    return result


def samples(root, roles, seed, backend, limit, entropy=False):
    from portallayout.evaluation.floor_relations import inner_reference

    for role in roles:
        for packet in observations(root, role, limit):
            case = packet["case"]
            preds = base(packet, seed, backend, root, role)
            g = graph(packet, preds, seed if entropy else None)
            truth, y = targets(packet, g)
            multi = {k for k, p in preds.items() if not p["single"]}
            reference = inner_reference(truth, multi)

            def as_tensor(p):
                return torch.tensor(np.asarray(p), dtype=torch.float32)

            rings = {k: as_tensor(v["xy"]) for k, v in truth.items()}
            inner = {k: as_tensor(p) for k, p in reference.items()}
            static = {
                k: as_tensor(v["xy"]) for k, v in preds.items() if v["single"] and v["status"] == "ok"
            }
            yield dict(
                g=g,
                y=y,
                reference=rings,
                inner=inner,
                static=static,
                truth=truth,
                base=preds,
                multi=multi,
                group=case["group"],
            )
