"""Prediction-blind validation review and four-view geometric proxy diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw
from scipy.optimize import linear_sum_assignment

from portallayout.opening_benchmark.circular import CircularInterval, circular_iou
from . import dataset, frontend, observe

DEFAULT = Path(__file__).resolve().parent / "runs/study/review"
LABELS = ("unknown", "opening_visible", "open_door_visible", "closed_door",
          "occluded", "no_opening", "uncertain")
FIELDS = ("id", "visibility", "see_beyond", "note")


def project(segment, center, rays):
    """Project the finite floor segment into continuous ERP azimuth coordinates."""
    rays = np.asarray(rays, dtype=float)
    offsets = np.asarray(segment, dtype=float) - np.asarray(center)
    if offsets.shape != (2, 2) or not np.isfinite(offsets).all() or np.linalg.norm(offsets, axis=1).min() < 1e-8:
        return None
    # Native ZInD uses (-sin(lon),cos(lon)) then a CCW rotation. Consecutive
    # column centers increase world heading by 2*pi/N regardless of camera yaw.
    theta0 = np.arctan2(rays[0, 1], rays[0, 0])
    a, b = ((np.arctan2(offsets[:, 1], offsets[:, 0]) - theta0) / (2*np.pi) + .5/len(rays)) % 1
    span = (b-a) % 1
    if min(span, 1-span) < 1e-9 or abs(span-.5) < 1e-9:
        return None
    return CircularInterval(a, b) if span < .5 else CircularInterval(b, a)


def _raw(obs):
    return [CircularInterval.from_tokens(a, b, len(obs["rays"])) for a, b in obs["raw_intervals"]]


def _assign(weights, threshold):
    if not weights or not weights[0]:
        return set()
    matrix = np.array(weights)
    allowed = matrix >= threshold
    gt, pred = linear_sum_assignment(-allowed.astype(float) * (1 + matrix/(1 + min(matrix.shape))))
    return {g for g, p in zip(gt, pred) if allowed[g, p]}


def _endpoint_error(a, b):
    a, b = np.array(a), np.array(b)
    return min(float(np.linalg.norm(a-choice, axis=1).max()) for choice in (b, b[::-1]))


def diagnostics(observations, truth, proposal=None):
    """Counts use paired raw annotation segments, irrespective of RGB visibility."""
    refs = truth["openings"]
    out = dict(proxy_opening_segments=len(refs), proxy_view_projections=0, unprojectable=0,
               rgb_visibility_unknown=0, raw_views_missing=0, raw_intervals=0, located_candidates=0,
               proxy_raw_evaluable=0, proxy_raw_hit_iou50=0, proxy_located_hit_025m=0,
               selected_two_by_two_cuts=0, both_sides_raw_iou50=0, both_sides_located_025m=0,
               correct_proposed_groups=0, correct_proposed_segment_and_groups=0)
    raw_support = [set() for _ in refs]
    located_support = [set() for _ in refs]
    for view_index, obs in enumerate(observations):
        refs2d = [project(seg, obs["center"], obs["rays"]) for seg in refs]
        projected = [i for i, item in enumerate(refs2d) if item is not None]
        out["proxy_view_projections"] += len(projected)
        out["unprojectable"] += len(refs) - len(projected)
        out["rgb_visibility_unknown"] += len(projected)
        if "raw_intervals" in obs:
            candidates = _raw(obs)
            out["raw_intervals"] += len(candidates)
            out["proxy_raw_evaluable"] += len(projected)
            hits = _assign([[circular_iou(refs2d[i], p) for p in candidates] for i in projected], .5)
            out["proxy_raw_hit_iou50"] += len(hits)
            for g in hits:
                raw_support[projected[g]].add(view_index)
        else:
            out["raw_views_missing"] += 1
        endpoints = [x["endpoints"] for x in obs["openings"]]
        out["located_candidates"] += len(endpoints)
        # 1/(1+d) preserves closeness as a bounded one-to-one assignment score.
        hits = _assign([[1/(1+_endpoint_error(refs[i], seg)) for seg in endpoints] for i in projected], 1/1.25)
        out["proxy_located_hit_025m"] += len(hits)
        for g in hits:
            located_support[projected[g]].add(view_index)
    for cut in truth["cut_candidates"]:
        if not cut["two_per_side"]:
            continue
        out["selected_two_by_two_cuts"] += 1
        index = cut["edge_id"]
        groups = [set(g) for g in cut["groups"]]
        out["both_sides_raw_iou50"] += int(all(g & raw_support[index] for g in groups))
        out["both_sides_located_025m"] += int(all(g & located_support[index] for g in groups))
        if proposal and proposal.get("groups"):
            proposed = [set(g) for g in proposal["groups"]]
            correct = groups == proposed or groups == proposed[::-1]
            out["correct_proposed_groups"] += int(correct)
            out["correct_proposed_segment_and_groups"] += int(
                correct and _endpoint_error(cut["segment"], proposal["segment"]) <= .25)
    return out


def _rank(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def _control(case):
    """A known-no-2+2 control with an actual annotated door in a selected view."""
    parts = dataset._annotation(case["house"])["merger"][case["floor"]][case["uid"].split("/")[-1]]
    selected = {v["id"]: (i, v) for i, v in enumerate(case["views"])}
    options = []
    for region in parts.values():
        for pid, record in region.items():
            if pid not in selected:
                continue
            i, view = selected[pid]
            entries = (record.get("layout_raw") or {}).get("doors") or []
            matrix = frontend.zind_transform_matrix(view["transform"])[:2] * view["scale_meters_per_coordinate"]
            for j in range(0, len(entries)-2, 3):
                native = np.asarray(entries[j:j+2], dtype=float)
                if native.shape == (2, 2) and np.isfinite(native).all() and np.linalg.norm(native[1]-native[0]) > 1e-5:
                    xy = native @ matrix[:, :2].T + matrix[:, 2]
                    options.append((_rank(case["uid"], i, j), i, xy.tolist()))
    if not options:
        return None
    _, i, segment = min(options)
    other = min((k for k in range(4) if k != i), key=lambda k: _rank(case["uid"], k))
    return segment, [i, other]


def _sample(count, seed):
    categories = {"opening_proxy": [], "ordinary_door_control": []}
    for case in dataset.iter_cases("val", seed):
        truth = case["truth"]
        if truth["cut_status"] == "proxy_positive":
            cut = min((x for x in truth["cut_candidates"] if x["two_per_side"]),
                      key=lambda x: _rank(seed, case["uid"], x["edge_id"]))
            item = cut["segment"], [min(g, key=lambda i: _rank(seed, case["uid"], i)) for g in cut["groups"]]
            kind = "opening_proxy"
        elif truth["cut_status"] == "known_no_2plus2":
            item = _control(case)
            kind = "ordinary_door_control"
        else:
            continue
        if item:
            segment, chosen = item
            if all(project(segment, case["views"][i]["center"], frontend.world_rays(256, case["views"][i]["rotation"]))
                   is not None for i in chosen):
                categories[kind].append((_rank(seed, case["house"]), _rank(seed, case["uid"]),
                                         case, segment, chosen))
    used, picked = set(), []
    for kind, rows in categories.items():
        added = 0
        for _, _, case, segment, chosen in sorted(rows, key=lambda item: item[:2]):
            if case["house"] in used:
                continue
            picked.append((kind, case, segment, chosen))
            used.add(case["house"])
            added += 1
            if added == count:
                break
        if added != count:
            raise ValueError("Insufficient disjoint validation houses for " + kind)
    return picked


def _render(source, interval, output):
    with Image.open(source) as image:
        rgb = image.convert("RGB").resize((1280, 640), getattr(Image, "Resampling", Image).LANCZOS)
    w, h = rgb.size
    mid = (interval.start + interval.width/2) % 1
    shift = round((.5-mid)*w)
    rgb = ImageChops.offset(rgb, shift, 0)
    mark = ImageDraw.Draw(rgb)
    left, right = sorted(((round(x*w)+shift) % w for x in (interval.start, interval.end)))
    for y, direction in [(8, 1), (h-9, -1)]:
        mark.line([(left, y), (right, y)], fill="black", width=7)
        mark.line([(left, y), (right, y)], fill="yellow", width=3)
        for x in (left, right):
            mark.line([(x, y), (x, y+35*direction)], fill="black", width=7)
            mark.line([(x, y), (x, y+35*direction)], fill="yellow", width=3)
    rgb.save(output, quality=88)


def generate(output, count, seed, device):
    if count <= 0:
        raise ValueError("positive house count required")
    reviewer = output / "reviewer"
    images = reviewer / "images"
    images.mkdir(parents=True, exist_ok=True)
    contract = observe.observation_contract(device)
    selection = _sample(count, seed)
    items, renders = [], []
    for category, case, segment, chosen in selection:
        pred = observe.read_observation(case["views"], output.parent, device, contract)["observations"]
        for i in chosen:
            view, obs = case["views"][i], pred[i]
            uid = _rank("four-view-rgb-review-v1", seed, case["uid"], i)[:16]
            target = project(segment, obs["center"], obs["rays"])
            if target is None:
                raise ValueError("sampled interval has degenerate ERP projection")
            renders.append((view["image_path"], target, images / (uid + ".jpg")))
            values = [circular_iou(target, cand) for cand in _raw(obs)]
            items.append(dict(id=uid, house=case["house"], room=case["uid"], station=view["id"],
                              source=category, segment=segment, target=target.as_dict(),
                              best_raw_iou=max(values, default=0.), raw_intervals=obs["raw_intervals"]))
    items.sort(key=lambda x: x["id"])
    packet = dict(split="val", seed=seed, houses_per_group=count, contract=contract, entries=items)
    key = output/"coordinator.json"
    if key.is_file() and json.loads(key.read_text()) != packet:
        raise ValueError("Review packet contract changed; select a new output directory")
    for source, target, destination in renders:
        _render(source, target, destination)
    observe.save(key, packet)
    answers = reviewer/"answers.csv"
    if not answers.exists():
        with answers.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for row in items:
                writer.writerow(dict(id=row["id"], visibility="unknown", see_beyond="unknown", note=""))
    instructions = ("查看每幅全景上下黄色短线标定的水平范围。判断该方位是否可见可通行的开口或打开的门。"
                    "在 answers.csv 填写 visibility，通口可见填 opening_visible，打开的门可见填 open_door_visible，"
                    "闭门填 closed_door，目标被遮挡填 occluded，明确无开口填 no_opening，"
                    "已查看但无法判断填 uncertain。未查看保留 unknown。see_beyond 单独填 yes、no 或 unknown。")
    gallery = "".join('<figure><figcaption>' + r["id"] + '</figcaption><img width="100%" loading="lazy" src="images/' +
                      r["id"] + '.jpg"></figure>' for r in items)
    (reviewer/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>验证集全景盲审</title>'
                                      '<h1>全景开口复核</h1><p>' + instructions + '</p>' + gallery, encoding="utf-8")
    return status(output)


def import_answers(output, answers, reviewer):
    if not reviewer.strip():
        raise ValueError("reviewer identifier required")
    ids = {x["id"] for x in json.loads((output/"coordinator.json").read_text())["entries"]}
    imported = output/"reviewed.json"
    previous = json.loads(imported.read_text()) if imported.exists() else {}
    seen = set()
    with answers.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            label, beyond = row["visibility"], row["see_beyond"]
            if key not in ids or key in seen or label not in LABELS or beyond not in ("yes", "no", "unknown"):
                raise ValueError("Invalid, duplicate, or foreign review record " + key)
            seen.add(key)
            if label != "unknown":
                previous[key] = dict(visibility=label, see_beyond=beyond, reviewer=reviewer, note=row.get("note", ""))
    observe.save(imported, previous)
    return status(output)


def status(output):
    packet = json.loads((output/"coordinator.json").read_text())
    imported = output/"reviewed.json"
    answers = json.loads(imported.read_text()) if imported.is_file() else {}
    def score(rows):
        labels = [answers.get(r["id"], {}).get("visibility", "unknown") for r in rows]
        visible = [r for r, label in zip(rows, labels) if label in ("opening_visible", "open_door_visible")]
        hits = sum(r["best_raw_iou"] >= .50 for r in visible)
        beyond = [answers.get(r["id"], {}).get("see_beyond", "unknown") for r in rows]
        return dict(views=len(rows), houses=len({r["house"] for r in rows}),
                    decisions={k: labels.count(k) for k in LABELS}, confirmed_visible=len(visible),
                    see_beyond={k: beyond.count(k) for k in ("yes", "no", "unknown")},
                    raw_hits_iou50=hits, reviewed_visible_recall=hits/len(visible) if visible else None)
    result = dict(status="partial_review" if answers else "awaiting_review", split=packet["split"],
                  threshold=.50, all=score(packet["entries"]), by_source={
                      k: score([r for r in packet["entries"] if r["source"] == k])
                      for k in sorted({r["source"] for r in packet["entries"]})})
    if len(answers) == len(packet["entries"]):
        result["status"] = "review_complete"
    observe.save(output/"status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create, read, show = [sub.add_parser(k) for k in ("generate", "import", "status")]
    for cmd in (create, read, show):
        cmd.add_argument("--output", default=DEFAULT, type=Path)
    create.add_argument("--per-group", type=int, default=6)
    create.add_argument("--seed", type=int, default=1)
    create.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    read.add_argument("--answers", required=True, type=Path)
    read.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    if args.command == "generate":
        result = generate(args.output, args.per_group, args.seed, args.device)
    elif args.command == "import":
        result = import_answers(args.output, args.answers, args.reviewer)
    else:
        result = status(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
