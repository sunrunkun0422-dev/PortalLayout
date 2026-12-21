"""Render three ranked SALVe oracle-pose floor masks and verify pixel counts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/salve_paper_comparison_20261209"
# Gray background, orange GT-only, blue predicted-only, dark gray-green overlap.
PALETTE = np.array([[249, 250, 248], [225, 139, 53], [62, 135, 183],
                    [53, 92, 88]], dtype=np.uint8)


def case_data(run, raw, row, output):
    mask = run / row["mask"]
    with np.load(mask) as z:
        pred, gt = z["pred"], z["gt"]
        resolution, origin = float(z["meters_per_pixel"]), z["origin_m"]
    if not np.isin(gt, [0, 1]).all() or not np.isin(pred, [0, 1]).all() or gt.shape != pred.shape:
        raise ValueError("input masks must be binary and share a grid")
    code = gt.astype("uint8") + 2 * pred.astype("uint8")
    raster_name = row["building"] + "_" + row["floor"] + "_overlay.png"
    Image.fromarray(PALETTE[code]).save(output / raster_name)
    decoded = np.asarray(Image.open(output / raster_name))
    assert np.array_equal(decoded, PALETTE[code])
    counts = np.array([np.count_nonzero((decoded == rgb).all(axis=2)) for rgb in PALETTE])
    bg, gt_only, pred_only, intersection = map(int, counts)
    union = gt_only + pred_only + intersection
    assert bg + union == code.size
    assert (gt_only + intersection, pred_only + intersection, intersection, union) == tuple(
        row[k] for k in ("gt_pixels", "prediction_pixels", "intersection_pixels", "union_pixels"))
    assert abs(row["iou"] - intersection / union) < 1e-12
    house = json.loads((raw / row["building"] / "zind_data.json").read_text())
    floor = house["merger"][row["floor"]]
    poses = {}
    for complete in floor.values():
        for partial in complete.values():
            for pano in partial.values():
                # SALVe's Sim2 maps the origin to ZInD's t with its x sign reversed.
                center = np.array(pano["floor_plan_transformation"]["translation"]) * [-1, 1]
                poses[Path(pano["image_path"]).stem] = (center * row["scale_meters_per_coordinate"]).tolist()
    assert len(poses) == row["panorama_count"]
    centers = np.array(list(poses.values()))
    iy, ix = np.nonzero(code)
    occupied = np.column_stack((ix, iy)) * resolution + origin
    all_xy = np.vstack([occupied, centers])
    world_min = all_xy.min(axis=0)
    world_max = all_xy.max(axis=0)
    report = {"building": row["building"], "floor": row["floor"], "iou": row["iou"],
              "panoramas": row["panorama_count"], "panoramas_with_shapes": row["predicted_panorama_count"],
              "gt_only_pixels": gt_only, "prediction_only_pixels": pred_only,
              "intersection_pixels": intersection, "union_pixels": union, "meters_per_pixel": resolution,
              "camera_centers_oracle_m": poses, "grid_origin_center_m": origin.tolist(),
              "mask_file": row["mask"], "mask_sha256": hashlib.sha256(mask.read_bytes()).hexdigest(),
              "native_overlay_png": raster_name, "overlay_png_sha256": hashlib.sha256((output / raster_name).read_bytes()).hexdigest()}
    # imshow locates pixel centers at the raster sample points.
    extent = [origin[0] - resolution/2, origin[0] + (code.shape[1] - .5)*resolution,
              origin[1] - resolution/2, origin[1] + (code.shape[0] - .5)*resolution]
    return report, gt, pred, code, extent, centers, world_min, world_max


def engineering_plot(record_path, raw, out):
    import networkx as nx
    import matplotlib.patheffects as path_effects

    data = json.loads(record_path.read_bytes())
    if (data["building"], data["floor"], data["verifier_md5"]) != (
            "0007", "floor_02", "9fcbb628bd5efffbdcc4ce55a9eb380d"):
        raise ValueError("engineering provenance does not match this illustration")
    mask_path = record_path.parent / data["predicted_layout_mask"]
    with np.load(mask_path) as z:
        pred, gt = z["pred"], z["gt"]
        step, origin = float(z["meters_per_pixel"]), z["origin_m"]
    code = gt.astype(np.uint8) + 2 * pred.astype(np.uint8)
    intersection = int(np.count_nonzero(code == 3))
    union = int(np.count_nonzero(code))
    assert abs(intersection / union - data["predicted_layout_iou"]) < 1e-12
    graph = nx.Graph()
    graph.add_nodes_from(i for c in data["components"] for i in c)
    graph.add_edges_from(data["accepted_unique_edges"])
    components = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: (-len(c), c))
    assert components == data["components"] and graph.number_of_edges() == data["accepted_unique_edge_count"]
    assert data["localized_count"] == len(components[0]) == len(data["aligned_poses"])
    connected = graph.subgraph(components[0])
    pos = nx.kamada_kawai_layout(connected)
    # Set aside the unconnected panorama; diagram positions express adjacency only.
    pos.update({components[1][0]: np.array([1.39, -.84])})
    r = data["meters_per_coordinate"]
    poses = {int(k):np.array(v["t"]) * v["s"] * r for k,v in data["aligned_poses"].items()}
    annot = json.loads((raw / data["building"] / "zind_data.json").read_bytes())["merger"][data["floor"]]
    gt_xy = {int(Path(p["image_path"]).stem.rsplit("_",1)[1]):
             np.asarray(p["floor_plan_transformation"]["translation"]) * [-r, r]
             for cr in annot.values() for pr in cr.values() for p in pr.values()}
    assert set(gt_xy) == set(graph)
    figure = plt.figure(figsize=(12.5, 7.35), facecolor="white")
    figure.text(.043,.94,"7 张全景进入最大分量，楼层占据 IoU 为 0.3344", fontsize=22,
                weight="bold", color="#1D3734")
    figure.text(.045,.881,"训练楼层 0007 / floor_02    ·    DAV2 替代深度    ·    587 栋训练版 SALVe 验证器",
                fontsize=13, color="#486158")
    figure.text(.045,.83,f'63 个候选 → 阈值 {data["threshold"]:.2f} 接受 {data["accepted_hypotheses"]} 个假设 → '
                f'{graph.number_of_edges()} 条不同全景对边。最大分量为 7/8（87.5%），17 号全景孤立。',
                fontsize=11, color="#3A4A45")
    gs = figure.add_gridspec(1,2,left=.045,right=.97,top=.734,bottom=.238,wspace=.18)
    graph_ax = figure.add_subplot(gs[0,0])
    map_ax = figure.add_subplot(gs[0,1])
    graph_ax.set_title("接受的全景对 · 节点编号为全景 ID", fontsize=14, pad=13)
    map_ax.set_title("预测位姿融合的户型 · 与整层真值叠加", fontsize=14, pad=13)
    colors = {i:("#345E58" if i in connected else "#AE622B") for i in graph.nodes()}
    for a,b in graph.edges():
        graph_ax.plot(*np.array([pos[a],pos[b]]).T, color="#6E8585", lw=1.9, zorder=1)
    for i,(x,y) in pos.items():
        graph_ax.scatter([x],[y],s=530,c=colors[i],zorder=2)
        graph_ax.text(x,y,str(i),ha="center",va="center",color="white",fontsize=11,weight="bold")
    graph_ax.set(xlim=(-1.37,1.65),ylim=(-1.13,1.20),aspect="equal")
    graph_ax.axis("off")
    extent = [origin[0]-step/2,origin[0]+(code.shape[1]-.5)*step,
              origin[1]-step/2,origin[1]+(code.shape[0]-.5)*step]
    map_ax.imshow(PALETTE[code],origin="lower",extent=extent,interpolation="nearest")
    gt_pts, pred_pts = np.asarray(list(gt_xy.values())), np.asarray(list(poses.values()))
    map_ax.scatter(*gt_pts.T,s=37,marker="o",linewidth=1.25,edgecolor="#312E31",facecolor="white",zorder=3)
    markers = map_ax.scatter(*pred_pts.T,s=32,marker="x",linewidth=1.5,color="#58286F",zorder=4)
    markers.set_path_effects([path_effects.Stroke(linewidth=3, foreground="white"), path_effects.Normal()])
    y,x = np.nonzero(code)
    all_xy = np.vstack((np.column_stack((x,y))*step+origin,gt_pts,pred_pts))
    mid = (all_xy.max(0)+all_xy.min(0))/2
    span = np.ceil(np.max(np.ptp(all_xy,axis=0))*1.15)
    map_ax.set(xlim=(mid[0]-span/2,mid[0]+span/2),ylim=(mid[1]-span/2,mid[1]+span/2),aspect="equal")
    map_ax.set_xticks([]); map_ax.set_yticks([])
    for spine in map_ax.spines.values():
        spine.set_color("#CED5D0")
    x0,y0=mid[0]-span*.455,mid[1]-span*.455
    map_ax.plot([x0,x0+2],[y0,y0],lw=2,color="#283631",solid_capstyle="butt")
    map_ax.text(x0+1,y0+.022*span,"2 m",ha="center",fontsize=8)
    legend=[Patch(color=PALETTE[i]/255,label=s) for i,s in [(3,"重叠占据"),(1,"仅真值"),(2,"仅预测")]]
    legend.extend([Line2D([],[],ls="",marker="o",mfc="white",mec="#312E31",label="真值相机中心"),
                   Line2D([],[],ls="",marker="x",color="#58286F",label="对齐后的估计中心")])
    figure.legend(handles=legend,loc="lower left",bbox_to_anchor=(.042,.165),ncol=5,frameon=False,fontsize=10)
    figure.text(.045,.127,f'上游位姿评测对 7 个估计位姿做 Sim(3) 对齐，平均旋转误差 {data["rotation_deg"]:.2f}°，'
                f'平均平移误差 {data["translation_m"]:.2f} m。',fontsize=13,color="#213E36",weight="bold")
    figure.text(.045,.079,"真值位姿用于评测对齐，户型以估计位姿和 MHNet 预测轮廓融合。左图节点按连边排布，右图按融合坐标绘制。",
                fontsize=10.5,color="#4D6058")
    figure.text(.045,.042,"掩膜分辨率 0.1 m / 像素。此楼层采用替代深度，仅用于检查工程链路。",fontsize=10,color="#4D6058")
    figure.savefig(out/"engineering_0007_floor_02.png",dpi=180)
    plt.close(figure)
    info = {"building": data["building"],"floor": data["floor"],"split":"train","depth":"Depth Anything V2",
            "accepted_edges":data["accepted_unique_edges"],"components":components,"intersection_pixels":intersection,
            "union_pixels":union,"iou":intersection/union,"gt_centers_m":{str(k):v.tolist() for k,v in gt_xy.items()},
            "aligned_estimated_centers_m":{str(k):v.tolist() for k,v in poses.items()},
            "pose_error_note":"Reported source metric uses SALVe's as_3d_pose_graph translations t; occupancy centers use Sim2(0)=s*t.",
            "record":str(record_path.resolve().relative_to(ROOT)),"mask":str(mask_path.resolve().relative_to(ROOT)),
            "record_sha256":hashlib.sha256(record_path.read_bytes()).hexdigest(),
            "mask_sha256":hashlib.sha256(mask_path.read_bytes()).hexdigest()}
    (out/"engineering_0007_floor_02.json").write_text(json.dumps(info,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle", type=Path, default=BASE / "oracle/test")
    p.add_argument("--raw", type=Path, default=ROOT.parent / "zind/data")
    p.add_argument("--output", type=Path, default=BASE / "examples")
    p.add_argument("--engineering-record", type=Path, default=BASE / "backend_checks/engineering_floor/0007_floor_02.json")
    args = p.parse_args()
    summary = json.loads((args.oracle / "summary.json").read_text())
    rows = [json.loads(path.read_text()) for path in sorted((args.oracle / "floors").glob("*.json"))]
    assert summary["split"] == "test" and summary["repair_invalid_corners"] is False
    assert len(rows) == summary["requested_floors"]
    valid = [r for r in rows if r["status"] == "ok"]
    assert len(valid) == summary["evaluated_floors"] and len(valid) >= 3
    def key(r):
        return (r["iou"], r["building"], r["floor"])
    ordered = sorted(valid, key=key)
    median = float(np.median([r["iou"] for r in valid]))
    median_case = min(valid, key=lambda r: (abs(r["iou"] - median), r["building"], r["floor"]))
    chosen = [ordered[0], median_case, ordered[-1]]
    assert len({(r["building"], r["floor"]) for r in chosen}) == 3
    failures = [r for r in rows if r["status"] != "ok"]
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [case_data(args.oracle, args.raw, r, args.output) for r in chosen]
    best_span = np.max([np.max(case[-1] - case[-2]) for case in cases])
    view_span = float(np.ceil(best_span * 1.12))
    local_font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(local_font.get_file())
    plt.rcParams["font.family"] = local_font.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    scale_rgb = PALETTE / 255.
    figure = plt.figure(figsize=(12.4, 10.9), facecolor="white")
    gs = figure.add_gridspec(3, 4, left=.04, right=.975, top=.823, bottom=.12,
                             width_ratios=[.58, 1, 1, 1], hspace=.12, wspace=.12)
    figure.text(.042, .96, "给定真值位姿的楼层重建", fontsize=24, weight="bold", color="#1D3734")
    figure.text(.044, .918, f"官方 ZInD 测试集 · {len(valid)}/{len(rows)} 层可评分 · 每行选取一个 IoU 排位案例",
                fontsize=12, color="#485853")
    figure.text(.044, .882, "所有图均以相同米制比例展示；相机中心与朝向来自标注。融合预测使用 MHNet 图像轮廓。",
                fontsize=11, color="#485853")
    for i, (case, rank) in enumerate(zip(cases, ["最低", "最接近中位数", "最高"])):
        rec, gt, pred, code, extent, centers, low, high = case
        meta = figure.add_subplot(gs[i, 0])
        meta.axis("off")
        meta.text(0, .70, rank, fontsize=14, color="#425D58", weight="bold")
        meta.text(0, .53, rec["building"] + " / " + rec["floor"], fontsize=11)
        meta.text(0, .38, f'IoU  {rec["iou"]:.4f}', fontsize=13, weight="bold")
        meta.text(0, .24, f'{rec["panoramas"]} 张全景', fontsize=10, color="#52625B")
        center = (low + high)/2
        for col, (title, im) in enumerate(zip(["真值占据与相机", "融合后的预测占据", "逐像素叠加"],
                                             [gt*3, pred*3, code])):
            ax = figure.add_subplot(gs[i, col+1])
            ax.imshow(PALETTE[im], origin="lower", extent=extent, interpolation="nearest", aspect="equal")
            ax.set_xlim(center[0]-view_span/2, center[0]+view_span/2)
            ax.set_ylim(center[1]-view_span/2, center[1]+view_span/2)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#CBD2CF"); spine.set_linewidth(.7)
            if col == 0:
                ax.scatter(centers[:,0], centers[:,1], s=16, marker="o",
                           color="#F9E479", edgecolors="#1B302D", linewidth=.55, zorder=3)
            if i == 0:
                ax.set_title(title, fontsize=13, pad=10, color="#253F3B")
            if col == 2:
                # Native scales are identical across panels and rows.
                x, y = center[0]-view_span*.44, center[1]-view_span*.435
                ax.plot([x, x+2], [y, y], color="#283631", lw=2, solid_capstyle="butt")
                ax.text(x+1, y+view_span*.025, "2 m", ha="center", fontsize=8, color="#283631")
    legend = [Patch(color=scale_rgb[3], label="重叠占据"), Patch(color=scale_rgb[1], label="仅真值"),
              Patch(color=scale_rgb[2], label="仅预测"), Line2D([], [], marker="o", linestyle="",
              markersize=6, markerfacecolor="#F9E479", markeredgecolor="#1B302D", label="真值相机中心")]
    figure.legend(handles=legend, loc="lower left", bbox_to_anchor=(.035,.061), ncol=4,
                  frameon=False, fontsize=11)
    if failures:
        failure_line = "；".join(r["building"] + " / " + r["floor"] for r in failures)
        figure.text(.044,.037, f"未评分案例：{failure_line}。预测房间轮廓在求交时发生拓扑错误，未产生该层 IoU。",
                    fontsize=10, color="#645343")
    figure.savefig(args.output / "oracle_floor_examples.png", dpi=180)
    plt.close(figure)
    report = {"scope": "oracle GT poses, MHNet predicted contours, frozen test protocol", "split": "test",
              "planned_floors": len(rows), "scored_floors": len(valid), "median_iou": median,
              "selection": "min, nearest absolute distance to median (ties by house/floor), max",
              "view_width_m": view_span, "native_overlay_palette_rgb": PALETTE.tolist(),
              "native_overlay_palette_labels": ["neither", "GT only", "prediction only", "intersection"],
              "cases": [c[0] for c in cases], "failures": [{"building": r["building"], "floor": r["floor"],
              "panoramas": r["panorama_count"], "error": r["error"].split(":")[0]} for r in failures]}
    (args.output / "examples.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    engineering_plot(args.engineering_record, args.raw, args.output)
    print([(r["building"], r["floor"], r["iou"]) for r in chosen], view_span)


if __name__ == "__main__":
    main()
