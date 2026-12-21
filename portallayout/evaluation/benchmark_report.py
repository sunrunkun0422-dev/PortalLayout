"""Read-only evaluation of atomic predictions. No test label is passed to inference."""
from collections import defaultdict
from datetime import datetime
import fcntl
import zipfile
from pathlib import Path

from portallayout.evaluation.benchmark_cases import (
    ARCHIVE, PROJECT, SEEDS, case_key, check, prepare, read, save, sha, signature,
)
from portallayout.evaluation.benchmark_geometry import floor_metrics, room_metrics, truth
from portallayout.evaluation.benchmark_runner import checkpoint, engines, checked_result
from portallayout.evaluation.benchmark_recovery import check_recovery
from portallayout.evaluation.benchmark_statistics import aggregate, mean, stability, METRICS


def denominator(panels, manifest):
    for panel in panels:
        counts = panel["counts"]
        g = panel["group"]
        meta = dict(dataset=panel["dataset"], group=g, strict=g in manifest["strict"],
                    legacy=g in manifest["legacy"], covered=min(counts.values()) >= 1,
                    room_count=len(counts), multi_count=sum(n > 1 for n in counts.values()),
                    expandable=max(counts.values()) > 2)
        if panel["dataset"] == "zind":
            yield dict(**meta, room="")
        for room, ref in panel["gt"].items():
            yield dict(**meta, room=room, available=counts[room], **room_metrics(None, ref))


def draw_audit(cases):
    """A draw is an ordered list. Report changes of order separately from new cameras."""
    full = {c["group"]: c["rooms"] for c in cases if not c["draw"]}
    for c in cases:
        if not c["draw"]:
            continue
        for room, part in c["rooms"].items():
            def keys(views):
                return [v.get("uid", v.get("observation_id")) for v in views]
            target = keys(full[c["group"]][room])
            selected = keys(part)
            check(set(selected) <= set(target), "Non-nested paired input")
            yield dict(dataset=c["dataset"], group=c["group"], room=room, draw=c["draw"],
                       selected=" ".join(selected), added=len(target) - len(selected),
                       reordered=selected != [i for i in target if i in selected])


def average(rows):
    """Never average a partial set of seeds. Keep the per-seed failure record."""
    output = {k: v for k, v in rows[0].items() if k not in ("seed", "reason")}
    for k in METRICS:
        if k in output:
            output[k] = mean((r[k] for r in rows), complete=True)
    if any(r["status"] != "ok" for r in rows):
        output["status"] = "|".join(sorted({r["status"] for r in rows}))
    return output


def predictions(case, results):
    paired = bool(case["draw"])
    if "portal" in results:
        for branch in ("B", "C"):
            yield branch + ("1" if paired else "2"), {
                s: results["portal"][s][branch] for s in SEEDS}
    for engine, arm in (("stock", "A1"), ("joint", "A2" if paired else "A3")):
        if engine not in results:
            continue
        mixed = dict(results[engine])
        for room, vs in case["rooms"].items():
            if len(vs) == 1:
                check("portal" in results, "Matching single-view frontend unavailable")
                shared = results["portal"]["123"]["B"][room]
                check(all(results["portal"][s][b][room] == shared for s in SEEDS for b in ("B", "C")),
                      "Single-view fallback differs across arms")
                mixed[room] = shared
        yield arm, {"poly": mixed}


def evaluate(case, meta, arm, seeds, panel):
    rows = defaultdict(list)
    raw = []
    gt = panel["gt"]
    views = case["rooms"]
    draw = case["draw"]
    key = dict(**meta, arm=arm, draw=draw)
    for seed, preds in seeds.items():
        dest = panel["draws"].setdefault(str(draw or 1), {}).setdefault(arm, {}).setdefault(seed, {})
        valid = []
        for room, ref in gt.items():
            pred = preds.get(room, {})
            score = room_metrics(pred, ref)
            state = "no_view" if not views[room] else pred.get("status", "missing")
            if state == "ok" and score["iou2d"] is None:
                state = "invalid_geometry"
            if score["iou2d"] is not None:
                valid.append(score["iou2d"])
            dest[room] = dict(pred, status=state, iou2d=score["iou2d"])
            row = dict(**key, room=room, seed=seed, status=state, reason=pred.get("reason"),
                       available=panel["counts"][room], inputs=len(views[room]),
                       shared_single=len(views[room]) == 1, has_height=ref.get("height_m") is not None,
                       **score)
            rows[room].append(row)
            raw.append(row)
        if case["dataset"] == "zind":
            state = "ok" if len(valid) == sum(bool(v) for v in views.values()) else "partial"
            row = dict(**key, room="", seed=seed, status=state, predicted=len(valid),
                       available=sum(panel["counts"].values()), inputs=sum(map(len, views.values())),
                       room_iou=mean(valid), **floor_metrics(preds, gt))
            rows[""].append(row)
            raw.append(row)
    averaged = {room: average(items) for room, items in rows.items()}
    if "" in averaged:
        # Restrict the room mean to the same successful rooms across all seeds.
        # Each floor union above still uses all valid geometry for that seed.
        active = [row["iou2d"] for room, row in averaged.items() if room and row["iou2d"] is not None]
        averaged[""].update(predicted=len(active), room_iou=mean(active))
    return list(averaged.values()), raw


def collect(root, cases, manifest):
    stamps = {}
    for engine in ("portal", "poly"):
        path = root / (engine + "_contract.json")
        if path.exists():
            stamps[engine] = signature(read(path))
    panels = {}
    jobs, rows, detail, failures = [], [], [], []
    gt_digests = {}
    complete = []
    for case in cases:
        if case["draw"]:
            continue
        g = case["group"]
        gt = truth(case)
        gt_digests[g] = signature(gt)
        counts = {r: len(vs) for r, vs in case["rooms"].items()}
        panels[g] = dict(dataset=case["dataset"], group=g, gt=gt, counts=counts, draws={"1": {}})
    for case in cases:
        group = case["group"]
        panel = panels[group]
        counts = panel["counts"].values()
        meta = dict(dataset=case["dataset"], group=group, strict=group in manifest["strict"],
                    covered=min(counts) >= 1, room_count=len(panel["counts"]),
                    multi_count=sum(n > 1 for n in counts), expandable=max(counts) > 2,
                    legacy=group in manifest["legacy"])
        results = {}
        for kind in engines(case):
            path = checkpoint(root, case, kind)
            engine = "portal" if kind == "portal" else "poly"
            job = dict(case=case_key(case), kind=kind, status="pending", sha256=signature(case),
                       seconds=None, peak_bytes=None, archived=None)
            if path.exists() and engine in stamps:
                saved = checked_result(path, case, stamps[engine])
                archived = case["dataset"] == "stanford" and case["draw"] == 1 and kind != "joint"
                check(saved["kind"] == kind and saved["archived"] == archived,
                      "Prediction variant or origin mismatch " + str(path))
                raw = saved["predictions"]
                if kind == "portal":
                    expected = {r for r, vs in case["rooms"].items() if vs}
                    check(set(raw) == set(SEEDS) and all(set(raw[seed][arm]) == expected
                          for seed in SEEDS for arm in ("B", "C")), "Incomplete results " + str(path))
                else:
                    check(set(raw) == {r for r, vs in case["rooms"].items() if len(vs) >= 2},
                          "Incorrect eligible room mask " + str(path))
                    job["solver_rooms"] = len(raw)
                    job["shared_only"] = not raw
                job.update(status="ok", archived=saved["archived"], seconds=saved["seconds"],
                           peak_bytes=saved["peak_bytes"], predictions_sha256=saved["checksum"])
                if "recovery" in saved:
                    info = check_recovery(saved, path)
                    job.update(recovery=info["strategy"], recovery_sha256=saved["recovery_sha256"],
                               **info["sources"], **info["statistics"])
                results[kind] = saved["predictions"]
            elif path.with_suffix(".error.json").exists():
                job.update(status="failed", traceback=str(path.with_suffix(".error.json")))
                failures.append(job)
            jobs.append(job)
        if any(n == 1 for n in counts) and "portal" not in results:
            # No silently reduced denominator if only the multi-view solver finished.
            continue
        if len(results) == len(engines(case)):
            complete.append(case_key(case))
        for arm, predictions_by_seed in predictions(case, results):
            avg, values = evaluate(case, meta, arm, predictions_by_seed, panel)
            rows.extend(avg)
            detail.extend(values)
    progress = dict(total=len(jobs), done=sum(j["status"] == "ok" for j in jobs),
                    failures=len(failures), cases=len(cases), complete_cases=len(complete),
                    recovered=[j for j in jobs if "recovery" in j],
                    contracts=stamps, gt_sha256=signature(gt_digests))
    return rows, detail, jobs, list(panels.values()), progress


def replay(rows, detailed):
    tests = []
    def compare(name, actual, reference, tolerance):
        diff = None if actual is None else actual - reference
        tests.append(dict(name=name, actual=actual, reference=reference, tolerance=tolerance,
                          difference=diff, passed=diff is not None and abs(diff) <= tolerance))
    for r in rows:
        if r["group"] == "0528/floor_01" and not r["room"] and r["draw"] <= 1:
            ref = {"A1": (.7678, .7027), "A3": (.9001, .7324),
                   "B2": (.8894, .8367), "C2": (.9286, .8514)}.get(r["arm"])
            if ref:
                for i, key in enumerate(("iou2d", "room_iou")):
                    compare("0528/" + r["arm"] + "/" + key, r[key], ref[i], .000051)
    old = read(ARCHIVE / "summary.json")["groups"][0]
    for arm, prefix in (("A1", "poly"), ("B1", "base"), ("C1", "portal")):
        selected = [r for r in rows if r["dataset"] == "stanford" and r["arm"] == arm]
        if len(selected) == 160:
            for key in ("iou2d", "iou3d"):
                compare("Stanford/" + arm + "/" + key, mean((r[key] for r in selected), True),
                        old[prefix + "_" + key], 1e-6)
    legacy = [r for r in detailed if r["legacy"] and r["arm"] == "C2" and not r["room"]]
    if len(legacy) == 196 * len(SEEDS):
        archive = PROJECT / "experiments/partition_transfer/runs/main/results"
        old_floors = {s: read(archive / s / "floors.json")["rows"] for s in SEEDS}
        compare("legacy196/mean", mean((r["iou2d"] for r in legacy), True), .8897, .000051)
        for r in legacy:
            compare("legacy196/" + r["group"] + "/" + r["seed"], r["iou2d"],
                    old_floors[r["seed"]][r["group"]]["whole"]["floor_iou"], 1e-5)
    return tests


def bundle(out):
    """Publish the report, charts and tables, without RGB, logs, model files or caches."""
    files = [out / name for name in ("结果.md", "index.html", "summary.json",
             "zind_views.svg", "stanford_views.svg", "floors.csv", "rooms.csv", "seeds.csv",
             "jobs.csv", "summary.csv", "differences.csv", "draws.csv", "counterexamples.csv",
             "replay.csv", "input_audit.csv")]
    files.extend(sorted((out / "plans").glob("*.svg")))
    tmp = out / "layout_benchmark.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for file in files:
            z.write(file, str(file.relative_to(out)))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and len(z.namelist()) == len(files), "Report archive check failed")
    tmp.replace(out / "layout_benchmark.zip")


def report(root):
    from portallayout.evaluation.benchmark_tables import table, write_report
    from portallayout.evaluation.benchmark_visual import render
    out = root.parent / "report" if root.name == "run" else root / "report"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cases, manifest = prepare(root)
        rows, detail, jobs, panels, state = collect(root, cases, manifest)
        floors = [r for r in rows if not r["room"]]
        rooms = [r for r in rows if r["room"]]
        summary, differences = aggregate(rows, denominator(panels, manifest))
        table(out / 'input_audit.csv', list(draw_audit(cases)))
        draws = stability(floors)
        checks = replay(rows, detail)
        state.update(time=datetime.now().astimezone().isoformat(), manifest=signature(manifest),
                     replay_planned=603, replay_checks=len(checks),
                     replay_missing=sum(r["actual"] is None for r in checks),
                     replay_mismatch=sum(r["actual"] is not None and not r["passed"] for r in checks),
                     scoring_sources={p.name: sha(p) for p in Path(__file__).parent.glob("benchmark_*.py")})
        for name, content in (("floors", floors), ("rooms", rooms), ("seeds", detail), ("jobs", jobs),
                              ("summary", summary), ("differences", differences), ("draws", draws),
                              ("replay", checks)):
            table(out / (name + ".csv"), content)
        write_report(out, state, summary, differences, draws, floors, rooms)
        render(out, panels)
        save(out / "summary.json", dict(progress=state, summary=summary, differences=differences, draws=draws))
        bundle(out)
        print("Report", out, state["done"], "/", state["total"], "failed", state["failures"],
              "replay discrepancies", state["replay_mismatch"], flush=True)
