"""Read-only prediction replay for fixed Z3 and PolyLayout layout baselines.

The main comparison uses original PolyLayout for the two-image budget and
the variable-view adapter for all views. The additional two-image replay
holds the ordered images fixed and only changes the PolyLayout adapter.
No inference, relation labels, model selection or calibration is performed.
"""

import argparse
from pathlib import Path

from portallayout.continuation import inputs, relation_inputs as data
from portallayout.engine import relation_data as io
from portallayout.evaluation import benchmark_geometry, floor_relation_report as report
from portallayout.evaluation import floor_relations as metrics, round2_benchmark


ROLES = ("test", "strict", "stanford", "stanford_two")
CONTRASTS = (("M2", "M0"), ("M2", "M1"), ("M1", "M0"), ("M2", "P0"), ("M0", "P0"), ("M1", "P0"))
TWO = (("M2", "P0-joint"), ("P0-joint", "P0"))


def _poly(packet, root, role, seed):
    """Return independent frozen systems, never substitute a different budget."""
    case = packet["case"]
    if role == "selection":
        path = root / "poly" / role / "predictions" / (data.bc.case_key(case) + ".json")
        if not path.exists():
            return {}
    result = {"P0": io.base(packet, seed, "poly", root, role)}
    if case["draw"]:
        joint = next(
            pred
            for model, branch, _, pred, _ in round2_benchmark._original(case)
            if model == "Poly" and branch == "joint"
        )
        result["P0-joint"] = joint
    return result


def _packet_rows(packet, root, role, seeds):
    case = packet["case"]
    observed = {room for room, views in case["rooms"].items() if views}
    if case["draw"] and not all(len(v) == 2 for v in case["rooms"].values()):
        raise ValueError("Not a complete two-view case")
    shared = io.base(packet, seeds[0])
    singles = {k: p for k, p in shared.items() if p["single"]}
    multi = observed - set(singles)
    arms = {}
    for seed in seeds:
        arms[seed] = dict(
            M0=packet["predictions"][f"Z3_{seed}/A4"],
            M1=packet["predictions"][f"Z3_{seed}/A7"],
            M2=io.base(packet, seed),
        )
    poly = _poly(packet, root, role, seeds[0])
    for preds in [*poly.values(), *(p for branches in arms.values() for p in branches.values())]:
        if set(preds) != observed or any(preds[k] != p for k, p in singles.items()):
            raise ValueError("Mismatched room coverage or unshared single-view predictions")

    # Annotations are opened only after all predictions have been fixed.
    gt = benchmark_geometry.truth(case)
    key = dict(dataset=case["dataset"], group=case["group"], draw=case["draw"], truth=gt)
    fixed = {arm: metrics.score(pred, gt, multi) for arm, pred in poly.items()}
    for seed, branches in arms.items():
        for arm, pred in branches.items():
            yield dict(
                key, seed=seed, arm=arm, predictions=pred, metrics=metrics.score(pred, gt, multi)
            )
        # Repeat each fixed comparator only to align the paired seed cells.
        # The exporter averages across seeds within draws, then within floors.
        for arm, pred in poly.items():
            yield dict(key, seed=seed, arm=arm, predictions=pred, metrics=fixed[arm])


def run(root, roles, out, limit=None):
    if not roles or len(roles) != len(set(roles)) or ("selection" in roles and len(roles) != 1):
        raise ValueError("Keep selection and benchmark reports separate and avoid duplicate roles")
    if limit is not None and limit < 1:
        raise ValueError("Expected positive --limit")
    root, out = Path(root), Path(out)
    records, joint, sources = [], [], {}
    for role in roles:
        path = root / "observations" / role / "contract.json"
        contract = inputs.read(path)
        seeds = tuple(contract["seeds"])
        if contract["role"] != role or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Invalid observation role or seed list")
        if limit is None and seeds != data.SEEDS:
            raise ValueError("A complete comparison requires all three frozen seeds")
        sources[role] = dict(
            contract=inputs.digest(path), seeds=list(seeds), cases=0, poly_cases=0, unavailable_poly=[]
        )
        for packet in io.observations(root, role, limit):
            rows = list(_packet_rows(packet, root, role, seeds))
            case = packet["case"]
            sources[role]["cases"] += 1
            if any(r["arm"] == "P0" for r in rows):
                sources[role]["poly_cases"] += 1
            else:
                sources[role]["unavailable_poly"].append(case["group"])
            records.extend(r for r in rows if r["arm"] != "P0-joint")
            if case["draw"]:
                joint.extend(r for r in rows if r["arm"] in ("M2", "P0", "P0-joint"))
        if not sources[role]["cases"]:
            raise ValueError("Empty replay role " + role)
    present = {r["arm"] for r in records}
    contrasts = [c for c in CONTRASTS if set(c) <= present]
    pairs = report.export(records, out, contrasts)
    if joint:
        report.export(joint, out / "two_joint", TWO)
    provenance = dict(
        roles=sources,
        limit=limit,
        preview=limit is not None,
        selection_only="selection" in roles,
        arms=dict(
            M0="Z3/A4",
            M1="Z3/A7",
            M2="Z3/hard",
            P0="stock on two views, variable-view joint on all views",
        ),
        additional_two_view="two_joint/index.html" if joint else None,
        fixed_poly_repeated_for_pairing=True,
        paired_unit={"zind": "floor", "stanford": "room"},
        scorer=inputs.digest(Path(__file__)),
        metrics=inputs.digest(Path(metrics.__file__)),
        reporting=inputs.digest(Path(report.__file__)),
    )
    if "selection" not in roles:
        provenance["poly_contract"] = inputs.digest(data.bc.DEFAULT_ROOT / "poly_contract.json")
    elif "P0" in present:
        provenance["poly_contract"] = inputs.digest(root / "poly/selection/contract.json")
    inputs.save(out / "baseline_protocol.json", provenance)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data.DEFAULT)
    parser.add_argument("--roles", nargs="+", choices=(*ROLES, "selection"), default=list(ROLES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Preview the first N cached cases of each role")
    args = parser.parse_args()
    rows = run(args.root, args.roles, args.out, args.limit)
    for row in rows:
        if row["metric"] in ("inner_m", "iou2d") and row["treatment"] == "M2":
            print(
                row["dataset"],
                row["budget"],
                row["control"],
                row["metric"],
                row["valid"],
                "/",
                row["n"],
                "delta",
                row["delta"],
                flush=True,
            )
    print("Protocol", args.out / "baseline_protocol.json")


if __name__ == "__main__":
    main()
