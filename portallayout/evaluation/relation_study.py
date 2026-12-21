"""Join frozen predictions to offline truth, emit balanced records and separate oracles."""

import csv
from pathlib import Path

import torch

from portallayout.continuation import inputs, relation_inputs as data
from portallayout.engine import relation_data as io, relation_inference as inference
from portallayout.evaluation import floor_relations as metrics, floor_relation_report as report
from portallayout.evaluation import (
    relation_review,
    relation_controls as controls,
    relation_diagnostics as stats,
)
from portallayout.evaluation import relation_entry
from portallayout.geometry.floor_relations import refine


def oracle_rows(base, g, p, y, gt):
    for kind, tags in (("portal", "WPO"), ("wall", "WO")):
        if kind == "portal" and not (y["portal_prob"] >= 0).any():
            continue
        graph, values = controls.oracle(g, p, y, gt, kind)
        result = refine(graph, values, active=tags)
        yield "GT-" + kind, io.reconstruct(base, graph, result["xy"])
    yield "GT-position", io.reconstruct(base, g, controls.oracle_positions(g, gt))


def _row(key, arm, preds, gt, multi, eligible, gate, edges=()):
    return dict(
        key,
        arm=arm,
        predictions=preds,
        truth=gt,
        metrics=metrics.score(preds, gt, multi),
        eligible=eligible,
        portal_gate=gate,
        edges=edges,
    )


@torch.no_grad()
def evaluate(root, profile, label, roles, out, oracles=False):
    folder = inference.output_folder(root, profile, label)
    config = inputs.read(folder / "contract.json")
    approved = relation_review.gate(folder / "blind/calibration")
    audit = relation_review.gate(folder / "blind/test")
    records, diagnostics, upper, steps, entries = [], [], [], [], []
    eligible_by_role = {}
    for role in roles:
        contract = inputs.read(folder / role / "contract.json")
        if (
            contract["experiment"] != data.signature(config)
            or contract["observations"] != inputs.digest(root / "observations" / role / "contract.json")
            or not inputs.read(folder / role / "progress.json")["complete"]
        ):
            raise ValueError("Incomplete experiment " + role)
        formal = (
            role in ("test", "strict", "stanford", "stanford_two")
            and profile == "oof"
            and not config["controls_only"]
            and contract["limit"] is None
            and tuple(config["seeds"]) == data.SEEDS
        )
        eligible_by_role[role] = {}
        # Reviewing already frozen proposals does not change the predictions.
        gate = approved["enabled"] and formal and role == "test"
        for packet in io.observations(root, role, contract["limit"]):
            case = packet["case"]
            trial = data.unpack(inference.path_for(folder, role, case))
            if (
                trial["sig"] != data.signature(contract)
                or trial["case"] != case
                or sorted(trial["rows"]) != sorted(config["seeds"])
            ):
                raise ValueError("Changed model set or input " + case["group"])
            multi = {r for r, views in case["rooms"].items() if len(views) >= 2}
            if case["dataset"] == "zind":
                record = data.inventory()[case["group"]]
                subset = "train_20261021" if record["split"] == "train" else "val_test_20261216"
                label_dir = data.PROJECT / "data/ZInD-FloorSet-v1" / subset / "labels" / record["uid"]
            for seed, run in trial["rows"].items():
                key = dict(dataset=case["dataset"], group=case["group"], draw=case["draw"], seed=seed)
                for backend, arrays in run["diagnostic"].items():
                    initial = "M2" if backend == "portal" else "P0"
                    base = run["arms"][initial]["predictions"]
                    g = io.graph(packet, base)
                    gt, y = io.targets(packet, g)
                    p = {k: torch.from_numpy(v) for k, v in arrays.items()}
                    diagnostics.append(dict(key, arm=backend, **stats.diagnostics(g, p, y)))
                    if case["dataset"] == "zind":
                        entries.append(
                            dict(key, arm=backend, **relation_entry.counts(g, p, case, label_dir))
                        )
                    if oracles and backend == "portal":
                        upper.append(_row(key, initial, base, gt, multi, False, False))
                        for arm, output in oracle_rows(base, g, p, y, gt):
                            upper.append(_row(key, arm, output, gt, multi, False, False))
                for arm, res in run["arms"].items():
                    valid_model = res.get("selected", res.get("eligible", True))
                    reviewed = gate and arm in ("C2", "C4", "C6", "C7")
                    eligible = formal and valid_model and ("P" not in res.get("tags", "") or reviewed)
                    eligible_by_role[role][arm] = eligible and eligible_by_role[role].get(arm, True)
                    records.append(
                        _row(
                            key,
                            arm,
                            res["predictions"],
                            gt,
                            multi,
                            eligible,
                            reviewed,
                            res.get("edges", ()),
                        )
                    )
                    steps.append(
                        dict(
                            key,
                            arm=arm,
                            **{
                                k: res.get(k)
                                for k in ("seconds", "rejected", "shuffle_changed", "camera_misses")
                            },
                        )
                    )
    out.mkdir(exist_ok=True, parents=True)
    names = {r["arm"] for r in records}
    contrasts = [c for c in inference.COMPARISONS if set(c) <= names]
    if not records or not contrasts:
        raise ValueError("No paired records")
    report.export(records, out, contrasts)
    if set("C" + str(i) for i in range(8)) <= names:
        stats.factorial(records, out)
    stats.export_diagnostics(diagnostics, out)
    if entries:
        relation_entry.export(entries, out)
    with (out / "solver.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(steps[0]))
        writer.writeheader()
        writer.writerows(steps)
    if upper:
        oracle_names = {r["arm"] for r in upper}
        report.export(
            upper,
            out / "oracle",
            [(a, "M2") for a in ("GT-wall", "GT-portal", "GT-position") if a in oracle_names],
        )
    info = dict(
        profile=profile,
        roles=list(roles),
        rows=len(records),
        arms=sorted(names),
        calibration=approved,
        audit=audit,
        config=config,
        oracle_rows=len(upper),
        eligible_arms={
            role: sorted(a for a, ok in flags.items() if ok) for role, flags in eligible_by_role.items()
        },
        candidate_labels="geometry_proxy",
        previous_frontend_validation_exposure=True,
        historical_test_diagnostics=True,
    )
    inputs.save(out / "run.json", info)
    print(out, len(records), "rows", approved["status"], flush=True)
    return info
