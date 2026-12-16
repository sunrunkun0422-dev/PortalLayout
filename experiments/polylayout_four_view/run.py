"""Four-view room study. Run with python -m experiments.polylayout_four_view.run."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from shapely.geometry import mapping

from . import dataset, evaluation, gate, polylayout_backend, radial, review
from . import observation_client, observe, partition
from .observe import (DEFAULT_RUN, HERE, cases, digest, hashed, observation_contract,
                      save, selection_args, view_key)


def canonical(groups):
    return tuple(sorted(tuple(sorted(g)) for g in groups))


def pose_partition(views):
    centers = np.asarray([v["center"] for v in views])
    choices = [((0, i), tuple(j for j in range(1, 4) if j != i)) for i in range(1, 4)]
    return min(choices, key=lambda groups: sum(np.linalg.norm(centers[a]-centers[b]) for a,b in groups))


def combine(components):
    failed = [p for p in components if p["status"] != "ok"]
    return dict(status=failed[0]["status"] if failed else "ok", parts=components,
                polygons=[ring for p in components for ring in p.get("polygons", [])],
                seconds=sum(p.get("seconds", 0) for p in components))


def prepare_baselines(args):
    """Cache frozen geometric solves; no metrics or decisions are computed."""
    for i, case in enumerate(cases(args, []), 1):
        groups = {tuple(range(4)), *pose_partition(case["views"])}
        choices = {canonical(c["groups"]) for c in case["truth"]["cut_candidates"] if c["two_per_side"]}
        if len(choices) == 1:
            groups.update(next(iter(choices)))
        jobs = {"-".join(map(str,g)):g for g in sorted(groups)}
        pred = polylayout_backend.estimate_groups(case["views"], jobs, args.output/"poly_cache",args.device)
        print(i, case["uid"], {k:p["status"] for k,p in pred.items()}, flush=True)


def contracts(device, seed):
    visual = observation_contract(device)
    files = [Path(__file__), Path(dataset.__file__), Path(evaluation.__file__), Path(gate.__file__), Path(radial.__file__),
             Path(observation_client.__file__), Path(observe.__file__), Path(partition.__file__),
             HERE / "wall_support.py",
             Path(polylayout_backend.__file__), Path(review.__file__)]
    phase = dataset.MANIFEST
    geometry_files = [phase / name for name in ("room_index.jsonl", "all_rooms.jsonl")]
    poly, base = polylayout_backend.POLY, polylayout_backend.BASE
    dependencies = [base / "vendor/deeplsd_md.tar", base / "zind.py", base / "infer.py",
                    poly / "outputs/training/polylayout_scannetpp_fine_tuned/checkpoint_best.tar",
                    poly / "outputs/torch/hub/checkpoints/dinov2_vits14_pretrain.pth",
                    poly / "pixloc/pixlib/configs/eval_polylayout_2d3ds.yaml"]
    description = dict(device=device, selection_seed=seed, model_seed=74, frontend_contract=visual,
                       implementations={p.name: digest(p) for p in files},
                       upstream={str(p.relative_to(HERE.parents[2])):digest(p) for p in dependencies},
                       upstream_revisions={p.name:subprocess.check_output(["git","-C",str(p),"rev-parse","HEAD"],
                                                                          text=True).strip()
                                           for p in (poly, poly.parent/"MultiViewRoomLayout",
                                                     base/"vendor/DeepLSD",polylayout_backend.GAP/"vendor/OmniCV-Lib")},
                       phase0={p.name: digest(p) for p in geometry_files},
                       coordinate_frame="unmirrored ZInD metric XY; gravity-aligned floor z=0",
                       ordinary_noninferiority_margin_iou=0.01)
    return visual, hashed(description), description


def run_case(case, args, visual, contract, protocol):
    started = time.perf_counter()
    views, truth = case["views"], case["truth"]
    observations = None
    proposal = dict(groups=None, segment=None, features={}, reason="frontend_failed")
    errors, overlays = {}, {}
    frontend_seconds = 0.
    try:
        visual_result = observation_client.observe(views, args.output, args.device, visual)
        observations = visual_result["observations"]
        frontend_seconds = visual_result["seconds"]
        proposal = visual_result["proposal"]
    except (OSError, RuntimeError, ValueError) as exc:
        errors["frontend"] = repr(exc)

    groups_c = proposal["groups"]
    groups_b = pose_partition(views)
    groups = {}
    def register(indices):
        ordered = tuple(sorted(indices))
        key = "-".join(map(str, ordered))
        groups[key] = ordered
        return key

    training_only = args.gate_only
    if not training_only or groups_c:
        register(range(4))
    b_keys = [] if training_only else [register(g) for g in groups_b]
    c_keys = [register(g) for g in groups_c] if groups_c else []
    cache = args.output / "poly_cache"
    polygons = polylayout_backend.estimate_groups(views, groups, cache, args.device) if groups else {}
    whole = polygons.get("0-1-2-3", {"status": "not_requested"})
    estimates = {}
    if whole["status"] != "not_requested":
        estimates["A"] = whole
    if b_keys:
        estimates["B"] = combine([polygons[key] for key in b_keys])
    reason = proposal["reason"]
    evidence = {}
    if groups_c:
        estimates["C_raw"] = combine([polygons[key] for key in c_keys])
        evidence, reason = gate.features(proposal, observations, whole, estimates["C_raw"])
    elif not training_only:
        estimates["C_raw"] = whole

    # All automatic layouts are fixed before any oracle camera assignment is consulted.
    if not training_only:
        if observations is not None:
            estimates["E_whole"] = radial.estimate(observations)
            if groups_c:
                for shared, arm in ((False, "E_independent"), (True, "E_shared")):
                    estimates[arm] = radial.estimate(observations, groups_c, proposal["segment"],
                                                     shared_axis=shared)
            else:
                for arm in ("E_independent", "E_shared"):
                    estimates[arm] = estimates["E_whole"]
        else:
            for arm in ("E_whole", "E_independent", "E_shared"):
                estimates[arm] = {"status": "frontend_failed"}

    cuts = [c for c in truth["cut_candidates"] if c["two_per_side"]]
    oracle_groupings = {canonical(c["groups"]) for c in cuts}
    if len(oracle_groupings) == 1 and not training_only:
        oracle = next(iter(oracle_groupings))
        keys = [register(g) for g in oracle]
        new = {key: groups[key] for key in keys if key not in polygons}
        if new:
            polygons.update(polylayout_backend.estimate_groups(views, new, cache, args.device))
        estimates["D"] = combine([polygons[key] for key in keys])
        # Additional diagnostics with identical groups/segment to isolate radial fitting at low route recall.
        if len(cuts) == 1 and observations is not None:
            for shared, arm in ((False, "E_oracle_independent"), (True, "E_oracle_shared")):
                estimates[arm] = radial.estimate(observations, oracle, cuts[0]["segment"], shared_axis=shared)
    metrics = {arm: evaluation.evaluate(p, truth) for arm, p in estimates.items()}
    for arm in ("A", "C_raw", "B", "D", "E_whole", "E_independent", "E_shared"):
        if arm in estimates:
            overlays[arm] = {k: estimates[arm][k] for k in
                             ("status", "polygons", "floor_m", "ceiling_m", "diagnostics") if k in estimates[arm]}
    delta = None
    if reason == "eligible":
        a, c = [metrics[arm].get("iou2d") for arm in ("A", "C_raw")]
        if a is not None and c is not None:
            delta = float(c-a)
    diagnostics = review.diagnostics(observations, truth, proposal) if observations is not None else {}
    opening = evaluation.evaluate_opening(proposal, truth)
    # Latencies here count forward/fit time; the end-to-end case clock also includes shared preparation.
    times = {arm: p.get("seconds", 0) for arm, p in estimates.items()}
    return dict(uid=case["uid"], house=case["house"], split=case["split"],
                protocol=protocol, seed=args.seed, contract=contract, ordinary=case["subgroup"]["simple"],
                subgroup=case["subgroup"], view_ids=case["view_ids"], pool_size=case["pool_size"], source=case["selection"],
                views_hash=view_key(views), centers=[v["center"] for v in views], truth_status=truth["cut_status"],
                grouping_correct=(canonical(groups_c) in oracle_groupings) if groups_c and cuts else None,
                oracle_available=len(oracle_groupings) == 1, proposal=proposal, gate_reason=reason,
                gate_features=evidence, delta=delta, frontend_seconds=frontend_seconds, backend_seconds=times,
                group_b=groups_b, solutions=overlays, metrics=metrics, errors=errors, opening=opening,
                frontend_diagnostics=diagnostics, mode="gate_only" if training_only else "all_arms",
                case_seconds=time.perf_counter()-started)


def infer(args, visual, contract, folder):
    protocol = "garage" if args.garage else "natural"
    ledger = []
    processed = Counter()
    for case in cases(args, ledger):
        path = folder / protocol / args.split / (case["uid"] + ".json")
        old = json.loads(path.read_text()) if path.is_file() else {}
        reusable = (old.get("views_hash") == view_key(case["views"]) and "failure" not in old
                    and not old.get("errors") and (old["mode"] == "all_arms" or args.gate_only)
                    and not any(x.get("score_status") in ("input_failed", "inference_failed", "frontend_failed", "backend_failed")
                                for x in old.get("metrics", {}).values()))
        if reusable:
            rec = old
            processed["reused"] += 1
        else:
            try:
                rec = run_case(case, args, visual, contract, protocol)
            except (RuntimeError, ValueError, OSError, ArithmeticError) as exc:
                rec = dict(uid=case["uid"], house=case["house"], split=args.split, protocol=protocol,
                           contract=contract, failure=repr(exc), ordinary=case["subgroup"]["simple"],
                           subgroup=case["subgroup"], gate_reason="inference_failed", metrics={},
                           oracle_available=None, views_hash=view_key(case["views"]), view_ids=case["view_ids"])
            save(path, rec)
            processed["evaluated"] += 1
        processed[rec["gate_reason"]] += 1
        print(args.split, case["uid"], rec["gate_reason"], rec.get("failure", ""), flush=True)
        save(folder / "status" / f"{protocol}-{args.split}.json",
             dict(last_room=case["uid"], split=args.split, processed=dict(processed), complete=False))
    label = hashed([protocol, args.uid, args.limit, args.gate_only])[:12]
    save(folder / "coverage" / f"{args.split}-{label}.json",
         dict(selection=dict(uid=args.uid, limit=args.limit, protocol=protocol, gate_only=args.gate_only),
              complete_split=args.uid is None and not args.garage and args.limit is None,
              counts=processed, rooms=ledger))
    save(folder / "status" / f"{protocol}-{args.split}.json",
         dict(split=args.split, counts=processed, complete=True, complete_split=args.uid is None and
              not args.garage and args.limit is None))
    return processed


def records(folder, split, protocol="natural"):
    return [json.loads(p.read_text()) for p in sorted((folder / protocol / split).glob("*/*/*.json"))]


def complete_coverage(folder, split, data, full_arms):
    expected = None
    for p in sorted((folder / "coverage").glob(f"{split}-*.json")):
        ledger = json.loads(p.read_text())
        if (ledger["complete_split"] and ledger["selection"]["protocol"]=="natural"
                and (not full_arms or not ledger["selection"]["gate_only"])):
            expected = {r["uid"] for r in ledger["rooms"] if r["status"]=="included"}
            break
    valid = set()
    for r in data:
        if r.get("failure") or r.get("errors"):
            continue
        if full_arms and (r.get("mode")!="all_arms" or r["metrics"].get("A",{}).get("iou2d") is None):
            continue
        if r.get("proposal",{}).get("groups") and any(r.get("metrics",{}).get(arm,{}).get("iou2d") is None
                                                     for arm in ("A","C_raw")):
            continue
        valid.add(r["uid"])
    return dict(planned=len(expected) if expected is not None else None, recorded=len(data),
                usable=len(valid), complete=bool(expected and expected==valid=={r["uid"] for r in data}))


def calibrate(folder):
    training, validation = records(folder, "train"), records(folder, "val")
    model = gate.fit(training, validation)
    model["coverage"] = {s:complete_coverage(folder,s,rows,False) for s,rows in
                         (("train",training),("val",validation))}
    model["data_digest"] = hashed([(r["uid"], r.get("views_hash"), r.get("delta"), r.get("gate_reason"))
                                   for r in training + validation])
    save(folder / "gate.json", model)
    return model


def report(folder, split, protocol, model):
    data = records(folder, split, protocol)
    rows, choices, footprints = [], [], []
    for r in data:
        accepted, score, decision = gate.decide(r, model)
        metrics = dict(r["metrics"])
        if "A" in metrics:
            metrics["C"] = metrics["C_raw"] if accepted else metrics["A"]
        if "failure" in r:
            metrics.update({arm: dict(score_status="inference_failed") for arm in
                            ("A", "B", "C_raw", "C", "E_whole", "E_independent", "E_shared")})
        times = dict(r.get("backend_seconds", {}))
        visual_time = r.get("frontend_seconds", 0.)
        if "A" in times:
            # C first runs A, then both candidate sides only if proposed.
            times["C"] = times["A"] + visual_time + (times.get("C_raw", 0.) if
                                                      r.get("proposal", {}).get("groups") else 0.)
        for arm, m in metrics.items():
            row = dict(m, uid=r["uid"], house=r["house"], subgroup=r["subgroup"], arm=arm,
                       runtime_s=times.get(arm))
            if arm in ("C", "C_raw"):
                row.update(r.get("opening", {}))
                row.update(accepted=accepted if arm == "C" else bool(r.get("proposal", {}).get("groups")),
                           reason=decision if arm == "C" else r.get("proposal", {}).get("reason", "failed"))
            rows.append(row)
        choices.append(dict(uid=r["uid"], view_ids=r.get("view_ids"), accepted=accepted,
                            predicted_gain=score, reason=decision, group=r.get("proposal", {}).get("groups")))
        arm = "C_raw" if accepted else "A"
        solution = r.get("solutions", {}).get(arm)
        if solution is not None or "failure" in r:
            geometry = gate._union(solution) if solution else None
            footprints.append(dict(type="Feature", id=r["uid"], geometry=mapping(geometry) if geometry else None,
                properties=dict(arm=arm, decision=decision, predicted_gain=score, view_ids=r["view_ids"],
                                status=solution["status"] if solution else "inference_failed")))
    summary = evaluation.aggregate(rows, baseline="A", candidate="C")
    summary.update(protocol=protocol, split=split, cases=len(data), full_arm_cases=sum(
        r.get("mode") == "all_arms" for r in data), gate_status=(model or {}).get("status", "unavailable"),
        gate_policy=(model or {}).get("policy"), route_reasons=Counter(c["reason"] for c in choices),
        oracle_available=sum(r.get("oracle_available") is True for r in data),
        auto_group_proposed=sum(bool(r.get("proposal", {}).get("groups")) for r in data),
        proposed_with_known_group=sum(r.get("grouping_correct") is not None for r in data),
        correct_group=sum(r.get("grouping_correct") is True for r in data),
        failures={r["uid"]: r.get("failure",r.get("errors")) for r in data if r.get("failure") or r.get("errors")})
    diag = Counter()
    for r in data:
        diag.update({k:v for k,v in r.get("frontend_diagnostics",{}).items() if isinstance(v, (float,int))})
    summary["frontend_counts"] = diag
    by_key = {(r["uid"], r["arm"]):r for r in rows}
    comparisons = {}
    for a,b in (("A","D"), ("B","C"), ("E_whole","E_independent"),
                ("E_independent","E_shared"), ("E_oracle_independent","E_oracle_shared")):
        for scope in ("all","primary_unseen","eligible_opening"):
            pairs = []
            for row in rows:
                other = by_key.get((row["uid"],a))
                if (row["arm"] == b and other and (scope=="all" or row["subgroup"].get(scope))
                        and row.get("iou2d") is not None and other.get("iou2d") is not None):
                    pairs.append((row["house"],row["iou2d"]-other["iou2d"]))
            comparisons[f"{scope}/{b}-{a}"] = evaluation._paired(pairs,1,2000)
    summary["controlled_iou2d_contrasts"] = comparisons
    def interval(stratum):
        return summary["strata"].get(stratum,{}).get("paired",{}).get("C",{}).get("iou2d",{}).get("ci95")
    primary, ordinary = interval("primary_unseen"), interval("simple")
    coverage = complete_coverage(folder, split, data, True) if protocol=="natural" else {"complete":False}
    all_covered = coverage["complete"] and all((model or {}).get("coverage",{}).get(s,{}).get("complete")
                                               for s in ("train","val"))
    summary["formal_gate"] = dict(coverage=coverage, complete_full_split=all_covered, margin=0.01,
        passed=bool(split=="test" and protocol=="natural" and all_covered and primary and ordinary and
                    (model or {}).get("status")=="fitted" and primary[0]>0 and ordinary[0]>=-.01))
    dest = folder / "reports" / protocol / split
    save(dest / "summary.json", summary)
    save(dest / "rows.json", rows)
    save(dest / "choices.json", choices)
    save(dest / "selected.geojson", dict(type="FeatureCollection", features=footprints))
    lines = [f"# 四机位布局评估 · {split} · {protocol}", "",
             f"共记录 {len(data)} 间，完成全分支运行 {summary['full_arm_cases']} 间。"
             f"自动提议 {summary['auto_group_proposed']} 间，最终采用 {sum(c['accepted'] for c in choices)} 间。"
             f"门控状态为 `{summary['gate_status']}`。", "",
             "| 分支 | 可评房间 | 平面 IoU | 3D IoU（分母） | 外墙召回 | 最差子区覆盖 |",
             "|---|---:|---:|---:|---:|---:|"]
    def percent(x):
        return "缺失" if x is None else f"{100*x:.2f}%"
    for arm, stats in summary["strata"]["all"]["arms"].items():
        m = stats["metrics"]
        lines.append(f"| {arm} | {m['iou2d']['n']} | {percent(m['iou2d']['mean'])} | "
                     f"{percent(m['iou3d']['mean'])}（{m['iou3d']['n']}） | "
                     f"{percent(m['wall_recall']['mean'])} | {percent(m['worst_region_coverage']['mean'])} |")
    lines += ["","A 为整房，B 为机位距离分组，C_raw 为有提议即采用，C 为收益门控后交付。"
              "D 使用真实机位归属。E_whole、E_independent、E_shared 分别采用 1D 整房、分区独立方向、"
              "分区可共享方向。E_oracle 系列另外提供标注分区和唯一开口。","",
              "正式门槛通过：" + ("是" if summary["formal_gate"]["passed"] else "否") + "。"
              "逐子组住宅配对置信区间、失败和实际分母见 [结构化报告](summary.json)。"
              "米制坐标系的逐房交付轮廓见 [GeoJSON](selected.geojson)。"]
    (dest / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inference = sub.add_parser("infer")
    selection_args(inference)
    inference.add_argument("--gate-only", action="store_true",
                           help="Only run PolyLayout for proposed splits, to collect gain training labels")
    selection_args(sub.add_parser("prepare-baselines", help="Warm frozen A/B/D geometry without evaluation"))
    for command in ("fit", "report", "study"):
        p = sub.add_parser(command)
        p.add_argument("--output", type=Path, default=DEFAULT_RUN)
        p.add_argument("--device", default="cuda", choices=("cuda","cpu"))
        p.add_argument("--seed", default=1, type=int)
        if command == "report":
            p.add_argument("--split", required=True, choices=("train","val","test"))
            p.add_argument("--garage", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare-baselines":
        prepare_baselines(args)
        return
    visual, contract, desc = contracts(args.device, args.seed)
    folder = args.output / "records" / contract
    save(folder / "contract.json", desc)
    print("Output:", folder, flush=True)
    if args.command == "infer":
        infer(args, visual, contract, folder)
    elif args.command == "fit":
        print(calibrate(folder))
    elif args.command == "report":
        path = folder / "gate.json"
        report(folder, args.split, "garage" if args.garage else "natural",
               json.loads(path.read_text()) if path.is_file() else None)
    else:
        args.uid, args.limit, args.garage = None, None, False
        for split in ("train","val","test"):
            args.split = split
            args.gate_only = split != "test"
            infer(args, visual, contract, folder)
            if split == "val":
                calibrate(folder)
        report(folder, "test", "natural", json.loads((folder / "gate.json").read_text()))


if __name__ == "__main__":
    main()
