"""House-clustered paired results, averaging the three trained seeds within each room."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.polylayout_four_view.evaluation import _paired
from .common import ARMS, ROOT, SEEDS, digest, manifest, save_json
from .evaluate import CONTROLS, MAIN, EXTRA, STRESS, frozen_models


METRICS = ("iou2d", "iou3d", "wall_recall", "weak_wall_recall", "boundary_f1",
           "missing_area_ratio", "worst_region_coverage", "depth_mae_m", "solve_s")
SUBSETS = ("val", "target_train", "target_val", "target_test", "hidden_test", "simple_test",
           "primary_unseen", "test")
LABELS = {"val": "源验证集", "target_train": "扩展留出", "target_val": "无开口记录验证房",
          "target_test": "无开口记录测试房", "hidden_test": "有开口记录的复杂测试房",
          "simple_test": "普通测试房", "primary_unseen": "历史主分析组", "test": "全部测试房"}
DEFAULT_CONTRASTS = (("T2", "T1"), ("T3", "T2"), ("T4", "T3"), ("T4", "T1"), ("T4", "T2"),
                     ("T2", "B0"), ("T4", "B0"), ("B5", "B0"), ("T2", "B4"),
                     ("T4", "B4"), ("T4_123", "shift_123"), ("T4_123_visual", "T4_123"))


def valid(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def room_average(runs):
    """Never count seeds as additional rooms. Preserve a missing metric if a run lacks it."""
    result = {}
    for uid, first in runs[0].items():
        rows = [run[uid] for run in runs]
        if any(row["view_ids"] != first["view_ids"] for row in rows):
            raise ValueError("Different view sets across seeds")
        ok = all(row["score_status"] == "ok" for row in rows)
        out = dict(score_status="ok" if ok else "incomplete", view_ids=first["view_ids"])
        for key in METRICS:
            values = [r.get(key) for r in rows]
            out[key] = float(np.mean(values)) if all(map(valid, values)) else None
        result[uid] = out
    return result


def arm_stats(run, uids):
    states = Counter(run[uid]["score_status"] for uid in uids)
    metrics = {}
    for key in METRICS:
        values = [run[uid].get(key) for uid in uids if valid(run[uid].get(key))]
        metrics[key] = dict(n=len(values), mean=float(np.mean(values)) if values else None)
    return dict(score_states=dict(states), metrics=metrics)


def paired_delta(candidate, reference, uids, key):
    paired = []
    for uid in uids:
        left, right = candidate[uid].get(key), reference[uid].get(key)
        if valid(left) and valid(right):
            paired.append((uid.split("/")[0], float(left) - float(right)))
    return _paired(paired, 123, 5000)


def collect(root, include_extra, include_references):
    groups = manifest(root)
    full = groups["val"] + groups["target_train"] + groups["target_val"] + groups["test"]
    models = MAIN + (EXTRA if include_extra else ())
    frozen = frozen_models(root, models)
    runs, times = {}, {}
    stress = [f"{arm}_{c}" for arm in ("B3", "T4_123") for c in STRESS] if include_extra else []
    names = list(CONTROLS if include_references else CONTROLS[1:5]) + list(models) + stress
    expected_views = {}
    data_hash = digest(root / "data_audit.json")
    reference_hash = hashlib.sha256(data_hash.encode())
    if include_references:
        for uid in full[len(groups["val"]):]:
            reference_hash.update(digest(root / "references" / (uid + ".json")).encode())
    for name in names:
        record = json.loads((root / "scores" / (name + ".json")).read_text())
        contract = record["contract"]
        method = contract["method"]
        condition = contract["condition"]
        if name != method + ("_" + condition if condition else ""):
            raise ValueError("Wrong method or perturbation: " + name)
        if contract["evaluation"] != digest(Path(__file__).with_name("evaluate.py")):
            raise ValueError("Evaluation implementation changed: " + name)
        if contract["geometry"] != digest(Path(__file__).with_name("geometry.py")):
            raise ValueError("Geometry implementation changed: " + name)
        if method in frozen and contract["model"] != frozen[method]["sha256"]:
            raise ValueError("Model changed since evaluation: " + name)
        expected_hash = reference_hash.hexdigest() if method in ("B0", "B5") else data_hash
        if contract["dataset"] != expected_hash:
            raise ValueError("Dataset changed since evaluation: " + name)
        rows = record["rows"]
        want = full[len(groups["val"]):] if name in ("B0", "B5") else full
        if [r["uid"] for r in rows] != want:
            raise ValueError("Partial or duplicate predictions: " + name)
        for row in rows:
            supplied = row["view_ids"]
            original = expected_views.setdefault(row["uid"], supplied)
            count = int(condition[-1]) if condition.startswith("views") else 4
            if len(supplied) != count or supplied != original[:count]:
                raise ValueError("Mismatched camera selection")
        runs[name] = {row["uid"]: row for row in rows}
        times[name] = {k: record[k] for k in ("wall_s", "network_s")}
    for arm in ARMS:
        runs[arm] = room_average([runs[f"{arm}_{seed}"] for seed in SEEDS])
    groups["primary_unseen"] = [u for u in groups["test"] if runs["B3"][u]["primary_unseen"]]
    return groups, runs, frozen, times


def make_report(root, include_extra=True, include_references=True):
    groups, runs, frozen, times = collect(root, include_extra, include_references)
    fixed = {}
    for arm in ("B1", "B2", "B3", "B4"):
        stats = arm_stats(runs[arm], groups["val"])["metrics"]["iou2d"]
        if stats["n"] != len(groups["val"]):
            raise ValueError("Reference selection missing a source room")
        fixed[arm] = stats["mean"]
    winner = max(fixed, key=fixed.get)
    contrasts = list(DEFAULT_CONTRASTS) + [(arm, winner) for arm in ARMS]
    summary = dict(model_selection="mean source validation IoU; target data excluded",
                   baseline=winner, source_fixed_iou=fixed, bootstrap_houses=5000,
                   seed_aggregation="paired room means", training=frozen, timing_s=times,
                   data=json.loads((root / "data_audit.json").read_text()), strata={})
    for subset in SUBSETS:
        uids = groups[subset]
        arms = {name: arm_stats(run, uids) for name, run in runs.items() if all(uid in run for uid in uids)}
        comparisons = {}
        for candidate, reference in contrasts:
            if candidate not in arms or reference not in arms:
                continue
            comparisons[candidate + "-" + reference] = {
                key: paired_delta(runs[candidate], runs[reference], uids, key)
                for key in ("iou2d", "weak_wall_recall", "wall_recall", "boundary_f1",
                            "missing_area_ratio", "iou3d", "worst_region_coverage")}
        if include_extra:
            for condition in STRESS:
                for arm in ("B3", "T4_123"):
                    test = arm + "_" + condition
                    comparisons[test + "-" + arm] = dict(iou2d=paired_delta(runs[test], runs[arm], uids, "iou2d"))
        summary["strata"][subset] = dict(rooms=len(uids), houses=len({u.split("/")[0] for u in uids}),
                                          arms=arms, paired=comparisons)
        if "B5" in arms:
            proposals = [json.loads((root / "references" / (uid + ".json")).read_text())["proposal"]
                         for uid in uids]
            summary["strata"][subset]["split_proposals"] = sum(bool(p["groups"]) for p in proposals)
    def effect(group, metric="iou2d", comparison=None):
        return summary["strata"][group]["paired"][comparison or "T4-" + winner][metric]
    criteria = {
        "opening_increment_positive": (effect("target_test", comparison="T3-T2"), 0.),
        "complex_positive": (effect("hidden_test"), 0.),
        "transfer_two_points": (effect("target_test"), .02),
        "weak_five_points": (effect("target_test", "weak_wall_recall"), .05),
        "simple_within_margin": (effect("simple_test"), -.01)}
    gates = {}
    for name, (stats, margin) in criteria.items():
        value = stats["delta"]
        passed = None if value is None else (value > 0 if margin == 0 else value >= margin)
        gates[name] = dict(estimate=value, threshold=margin, passed=passed, ci95=stats["ci95"])
    summary["goals"] = gates
    summary["complete_coverage"] = all(
        run["metrics"]["iou2d"]["n"] == s["rooms"]
        for s in summary["strata"].values() for name, run in s["arms"].items() if name in ARMS)
    summary["all_point_targets_met"] = summary["complete_coverage"] and all(x["passed"] for x in gates.values())
    return summary


def pct(value):
    return "—" if value is None else f"{value*100:.2f}%"


def change(stats):
    if stats["delta"] is None:
        return "—"
    interval = stats["ci95"]
    ci = "[" + ", ".join(f"{v*100:+.2f}" for v in interval) + "]" if interval else "区间不可估"
    return f"{100*stats['delta']:+.2f} {ci}"


def markdown(summary):
    ref = summary["baseline"]
    lines = ["# 四机位空间延续预测实验", "",
             f"四种固定 1D 方法中，{ref} 在 210 间源验证房上平面 IoU 最高，作为配对比较基准。"
             "T1 至 T4 先在每间房内对三个随机种子取平均，再按住宅重采样 5,000 次。"
             "差值和 95% 区间的单位为百分点。", "",
             "| 评测组 | 房间 / 住宅 | 固定基准 | T4 | T4 减固定基准 | T3 减 T2 | 弱可见墙差值（房间数） |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key in SUBSETS:
        s = summary["strata"][key]
        def value(arm):
            return pct(s["arms"][arm]["metrics"]["iou2d"]["mean"])
        contrast = s["paired"]["T4-" + ref]
        weak = contrast["weak_wall_recall"]
        lines.append(f"| {LABELS[key]} | {s['rooms']} / {s['houses']} | {value(ref)} | {value('T4')} | "
                     f"{change(contrast['iou2d'])} | {change(s['paired']['T3-T2']['iou2d'])} | "
                     f"{change(weak)}（{weak['n']}） |")
    if "B0" in summary["strata"]["test"]["arms"]:
        lines += ["", "## 原版与各项改动的配对比较", "",
                  "各格为平面 IoU 的百分点差和 95% 区间。最右列记录硬拆分实际触发次数。", "",
                  "| 评测组 | T2 减原版 | T4 减原版 | T2 减 T1 | T4 减 T2 | B5 触发 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k in SUBSETS[1:]:
            group = summary["strata"][k]
            cells = [change(group["paired"][pair]["iou2d"]) for pair in ("T2-B0","T4-B0","T2-T1","T4-T2")]
            lines.append(f"| {LABELS[k]} | " + " | ".join(cells)
                         + f" | {group['split_proposals']} / {group['rooms']} |")
    lines += ["", "## 各方法的平均平面 IoU", "",
              "| 方法 | 源验证 | 扩展留出 | 无开口记录验证 | 无开口记录测试 | 有记录复杂测试 | 普通测试 | 历史主组 | 整个测试集 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in summary["strata"]["test"]["arms"]:
        values = []
        for k in SUBSETS:
            arm = summary["strata"][k]["arms"].get(name)
            values.append(pct(arm["metrics"]["iou2d"]["mean"]) if arm else "—")
        lines.append("| " + " | ".join([name] + values) + " |")
    lines += ["", "B0 为原版 PolyLayout，B1 为延伸轮廓直接并集，B2 和 B3 分别使用闭合与延伸深度，"
              "B4 为固定跨视图规则，B5 为旧版硬分区。T1 使用单图深度修正，T2 增加跨视图聚合与一致性，"
              "T3 增加分界监督，T4 增加不确定度和自由空间约束。", "",
              "扩展留出仅隔离了新增训练，已有前端接触过这些住宅。源验证参与选模。"
              "开口记录为空表示人工分界数组为空。弱墙召回使用完整多边形下 1–2 个机位几何可见的边界。"
              "表中的横线表示未提供相应估计。分指标分母、比较区间和求解状态见同目录 summary.json。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--without-references", action="store_true")
    args = parser.parse_args()
    summary = make_report(args.root, not args.main_only, not args.without_references)
    folder = "preview" if args.main_only or args.without_references else "report"
    out = args.root / folder
    save_json(out / "summary.json", summary)
    (out / "RESULTS.md").write_text(markdown(summary))
    print(markdown(summary).split("##")[0])


if __name__ == "__main__":
    main()
