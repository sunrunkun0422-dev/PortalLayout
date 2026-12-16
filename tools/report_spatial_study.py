"""Publish paired, seed-complete results only after all requested jobs finish."""

import csv

from portallayout.continuation.inputs import ROOT, SEEDS, groups, read, digest, save
from portallayout.continuation.reporting import (
    STRATA,
    NAMES,
    MODES,
    FLOOR,
    ROOM,
    case_scores,
    floor_study,
    label_audit,
    paired,
    room_study,
    sensitivity,
)

OUT = ROOT.parents[1]
LABELS = dict(four="固定四机位", all="全部机位", frozen="冻结骨架", learned="同条件重训")
METRICS = dict(
    iou2d="房间交并比",
    external="越界面积比",
    weak_wall_recall="弱墙召回率",
    missing_area_ratio="漏估面积比",
    boundary_f1="边界调和均值",
    worst_region_coverage="最差子区覆盖率",
    false_extension="拟合前误延伸率",
    retention="拟合前真远墙保留率",
    extreme="拟合前极端外伸率",
    fitted_false_extension="轮廓误延伸率",
    fitted_retention="轮廓真远墙保留率",
    fitted_extreme="轮廓极端外伸率",
    floor_iou="整层交并比",
    room_iou="层内平均房间交并比",
    overlap="重复覆盖面积",
    missed="漏估面积",
    excess="多估面积",
)


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, list(first))
        out.writeheader()
        out.writerow(first)
        out.writerows(rows)


def effects(rows, scope, name, comparisons):
    for key, metrics in comparisons.items():
        a, b = key.split(">")
        for m, r in metrics.items():
            if not r["n"]:
                continue
            ci = r["ci95"] or [None, None]
            rows.append(
                dict(
                    范围=scope,
                    参考=name[a],
                    比较=name[b],
                    指标=METRICS[m],
                    单位="平方米" if m in ("overlap", "missed", "excess") else "比例",
                    总数=r["total"],
                    共同有效=r["n"],
                    住宅=r["houses"],
                    参考均值=r["reference"],
                    比较均值=r["estimate"],
                    差值=r["delta"],
                    区间下限=ci[0],
                    区间上限=ci[1],
                    相对变化=r["relative"],
                    改善=r["improved"],
                    持平=r["tied"],
                    退化=r["worsened"],
                )
            )


def main():
    complete = read(ROOT / "evaluated.json")
    if complete != {"training": digest(ROOT / "freeze.json"), "views": digest(ROOT / "views.json")}:
        raise ValueError("Incomplete or stale scores")
    freeze = read(ROOT / "freeze.json")
    if set(freeze) != {f"{a}_{s}" for a in NAMES for s in SEEDS}:
        raise ValueError("Incomplete training")
    g = groups()
    result = dict(
        inputs=digest(ROOT / "inputs.json"),
        completed=complete,
        seeds=SEEDS,
        bootstrap=5000,
        calibration=read(ROOT / "gate.json"),
        training=freeze,
        supervision=label_audit(),
        rooms={},
        view_effects={},
    )
    rows, paired_rows, targets, gates = [], [], [], []
    for protocol in ("four", "all"):
        studies = {}
        for stage in ("frozen", "learned"):
            tag = stage + "/" + protocol
            report, vals = room_study(stage, protocol)
            names = report["names"]
            scope = LABELS[protocol] + "／" + LABELS[stage]
            studies[stage] = vals
            result["rooms"][tag] = report
            a, b = (
                ("frozen", "frozen_adaptive")
                if stage == "frozen"
                else ("backbone", "combined_adaptive")
            )
            report["sensitivity"] = sensitivity(vals, g["target_test"], a, b)
            for k, part in report["strata"].items():
                title = scope + "／" + STRATA[k]
                effects(paired_rows, title, names, part["effects"])
                for key, scores in part["stats"].items():
                    rows.append(
                        dict(
                            范围=title,
                            方案=names[key],
                            总数=part["total"],
                            **{METRICS[m]: scores[m]["mean"] for m in ROOM},
                            **{METRICS[m] + "有效房间": scores[m]["n"] for m in ROOM},
                        )
                    )
            for u in sorted(g["target_test"]):
                targets.append(
                    dict(
                        范围=scope,
                        房间=u,
                        骨架=vals[a][u]["iou2d"],
                        完整方案=vals[b][u]["iou2d"],
                        变化=paired(vals[a], vals[b], [u], "iou2d")["delta"],
                        骨架越界面积比=vals[a][u]["external"],
                        完整方案越界面积比=vals[b][u]["external"],
                    )
                )
            for key, gate in report["gates"].items():
                k, m, kind = key.split("/")
                gates.append(
                    dict(
                        范围=scope + "／" + STRATA[k],
                        参考=names[a],
                        方案=names[b],
                        指标=METRICS[m] + ("目标" if kind == "goal" else "门槛"),
                        口径="相对变化" if gate["measure"] == "relative" else "比例差值",
                        要求=gate["limit"],
                        实测=gate["value"],
                        通过=gate["passed"],
                    )
                )
            print(tag, report["rooms"], report["views"], flush=True)
        if protocol == "four":
            four = studies
        else:
            for stage, vals in studies.items():
                for arm in (
                    ["frozen", "frozen_adaptive"]
                    if stage == "frozen"
                    else ["backbone", "combined_adaptive"]
                ):
                    for k in ("test", "target_test", "hidden_test", "simple_test"):
                        title = (
                            LABELS[stage]
                            + "／"
                            + STRATA[k]
                            + "／"
                            + result["rooms"][stage + "/all"]["names"][arm]
                        )
                        comparison = {
                            m: paired(four[stage][arm], vals[arm], g[k], m)
                            for m in ("iou2d", "external", "missing_area_ratio", "boundary_f1")
                        }
                        result["view_effects"][arm + "/" + k] = comparison
                        effects(paired_rows, title, LABELS, {"four>all": comparison})
    result["floors"], outputs = floor_study()
    result["case"] = case_scores()
    selected = NAMES[result["floors"]["selected"]] + "＋跨视图核验＋自适应拓扑"
    floor_names = {k: selected + "＋" + v for k, v in MODES.items()}
    floor_rows = []
    for k, name in [("full", "含单机位"), ("multi_only", "移除单机位预测")]:
        effects(paired_rows, "整层／" + name, floor_names, result["floors"][k]["effects"])
        for arm, values in outputs[k].items():
            for f, r in values.items():
                floor_rows.append(
                    dict(
                        范围=name,
                        楼层=f,
                        方案=floor_names[arm],
                        **{METRICS[m]: r[m] for m in FLOOR},
                    )
                )
    write_csv(OUT / "room_metrics.csv", rows)
    write_csv(OUT / "paired_effects.csv", paired_rows)
    write_csv(OUT / "target_rooms.csv", targets)
    write_csv(OUT / "thresholds.csv", gates)
    write_csv(OUT / "floor_metrics.csv", floor_rows)
    save(OUT / "summary.json", result)


if __name__ == "__main__":
    main()
