"""Reporting and visual audit for the P2 Oracle."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from portallayout.evaluation.p2_oracle import GROUPS, merged_intervals

COVERAGE = [f'{r}_{unit}' for r in ('host', 'vis', 'combined')
            for unit in ('m', 'perimeter_pct', 'column_pct')]
PORTAL = 'Oracle-PortalVis'
GAIN = '__gain_iou_pct'
LOCAL_GAIN = '__gain_vis_normal_mean_cm'


def distribution(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    s = {'n': len(a), **dict.fromkeys(('mean', 'median', 'p25', 'p75', 'p90'))}
    if len(a):
        s.update(mean=float(a.mean()), **dict(zip(('p25', 'median', 'p75', 'p90'),
                                                 map(float, np.percentile(a, [25, 50, 75, 90])))))
    return s


def paired_ci(rows, field):
    houses = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            houses[row['house']].append(row[field])
    sums = np.asarray([sum(houses[k]) for k in sorted(houses)])
    counts = np.asarray([len(houses[k]) for k in sorted(houses)])
    result = dict(n=int(counts.sum()), houses=len(counts), ci95=None,
                  mean=float(sums.sum() / counts.sum()) if len(counts) else None)
    if len(counts) > 1:
        draw = np.random.default_rng(123).integers(0, len(counts), size=(2000, len(counts)))
        result['ci95'] = np.percentile(sums[draw].sum(1) / counts[draw].sum(1), [2.5, 97.5]).tolist()
    return result


def summary(rows):
    good = [r for r in rows if 'vis_column_pct' in r]
    empty = sum(r['vis_column_pct'] == 0 for r in good)
    common = [r for r in rows if all(r.get(g + '__iou_pct') is not None for g in GROUPS)]
    buckets = {
        'Vis 0%': [r for r in good if r['vis_column_pct'] == 0],
        'Vis (0%, 5%]': [r for r in good if 0 < r['vis_column_pct'] <= 5],
        'Vis (5%, 15%]': [r for r in good if 5 < r['vis_column_pct'] <= 15],
        'Vis >15%': [r for r in good if r['vis_column_pct'] > 15],
        'Vis <5%': [r for r in good if r['vis_column_pct'] < 5],
        'Vis >10%': [r for r in good if r['vis_column_pct'] > 10],
        'Baseline <80%': [r for r in rows if r.get('Baseline__iou_pct') is not None
                          and r['Baseline__iou_pct'] < 80],
        'Baseline ≥80%': [r for r in rows if r.get('Baseline__iou_pct', -1) is not None
                          and r.get('Baseline__iou_pct', -1) >= 80]}
    variants = {}
    for g in GROUPS:
        keys = sorted({k for r in rows for k, v in r.items() if k.startswith(g + '__')
                       and (v is None or isinstance(v, (float, int)))})
        variants[g] = {'metrics': {k.split('__')[1]: distribution(r.get(k) for r in rows) for k in keys},
                       'iou_gain': paired_ci(rows, g + GAIN),
                       'common_iou_gain': paired_ci(common, g + GAIN),
                       'vis_gain': paired_ci(rows, g + LOCAL_GAIN),
                       'status': dict(Counter(r.get(g + '__status', 'unavailable') for r in rows))}
    diagnostics = {}
    for region in ('host', 'vis'):
        for metric in ('radial', 'normal'):
            key = f'{region}_{metric}_minus_other_cm'
            a = f'Baseline__{region}_{metric}_mean_cm'
            b = f'Baseline__other_{metric}_mean_cm'
            diagnostics[key] = paired_ci([{'house': r['house'], key: r[a] - r[b]}
                                          for r in rows if r.get(a) is not None and r.get(b) is not None], key)
    return dict(n=len(rows), geometry_n=len(good), empty_vis=empty,
                empty_vis_pct=100 * empty / len(good) if good else None,
                status=dict(Counter(r['status'] for r in rows)), variants=variants,
                coverage={k: distribution(r.get(k) for r in rows) for k in COVERAGE + ['vis_mask_iou_to_gt']},
                regional_error_vs_other=diagnostics, door_open_verified=0,
                aperture_types={k: distribution(r.get(k + '_vis_column_pct') for r in rows)
                                for k in ('door', 'opening')},
                buckets={k: {'n': len(rs), 'iou': {g: paired_ci(rs, g + GAIN) for g in GROUPS},
                             'wall': {g: distribution(r.get(g + '__gain_wall_distance_cm') for r in rs)
                                      for g in GROUPS}} for k, rs in buckets.items()})


def pose_comparison(rows):
    gt = {r['sample_id']: r for r in rows if r['pose_mode'] == 'gt'}
    pred = {r['sample_id']: r for r in rows if r['pose_mode'] == 'pred'}
    valid = [k for k in sorted(gt.keys() & pred.keys())
             if 'vis_column_pct' in gt[k] and 'vis_column_pct' in pred[k]]
    result = dict(gt_total=len(gt), pred_total=len(pred), common_geometry_n=len(valid), metrics={},
                  pred_status=dict(Counter(r.get('pose_status', r['status']) for r in pred.values())))
    for field in ('vis_column_pct', PORTAL + GAIN, PORTAL + LOCAL_GAIN,
                  'Oracle-Host+PortalVis' + GAIN, 'Oracle-Host+PortalVis' + LOCAL_GAIN):
        keys = [k for k in valid if gt[k].get(field) is not None and pred[k].get(field) is not None]
        diff = [{'house': gt[k]['house'], field: gt[k][field] - pred[k][field]} for k in keys]
        result['metrics'][field] = {'gt': paired_ci([gt[k] for k in keys], field),
                                    'pred': paired_ci([pred[k] for k in keys], field),
                                    'drop': paired_ci(diff, field)}
    return result


def positive(stat):
    return stat['ci95'] is not None and stat['ci95'][0] > 0


def decision(room, pose, smoke):
    if smoke:
        return dict(route='冒烟样本用于几何和输出验收。', pose='全量后判定。')
    med = room['coverage']['vis_column_pct']['median']
    empty = room['empty_vis_pct']
    v = room['variants']
    p = v[PORTAL]['common_iou_gain']
    local = v[PORTAL]['vis_gain']
    total = v['Oracle-Host+PortalVis']['common_iou_gain']['mean']
    host = [v[g]['common_iou_gain']['mean'] for g in ('Oracle-HostWall', 'Oracle-Host+AdjCorners')]
    dual = (med is not None and med >= 8 and empty < 50 and p['mean'] is not None
            and p['mean'] >= 1 and local['mean'] is not None and local['mean'] >= 2
            and positive(p) and positive(local))
    geometric = (med is not None and (med < 5 or (p['mean'] is not None and p['mean'] < .5))
                 and total is not None and total > 0 and any(x is not None and x >= .8 * total for x in host))
    route = ('推进完整双源路线。' if dual else
             '优先验证共享墙、门洞与角点的图级几何联合精修。' if geometric else
             '当前结果未达到预设路线阈值，保留两条路线。')
    paired = pose['metrics'][PORTAL + GAIN]
    gt, drop = paired['gt']['mean'], paired['drop']['mean']
    ratio = drop / gt if gt is not None and gt > 0 else None
    hint = '共同集中无可判定的正向 GT 位姿增益。'
    if ratio is not None:
        hint = ('在共同集上，将位姿残差 ΔT 纳入模块 03 的联合优化优先项。'
                if gt >= 1 and ratio >= .30 and positive(paired['drop'])
                else '共同集未触发位姿联合微调阈值。')
    return dict(route=route, pose=hint, pose_relative_drop=ratio,
                route_inputs=dict(vis_median_pct=med, vis_empty_pct=empty, portal_iou_gain=p,
                                  portal_vis_normal_gain=local, combined_iou_gain_pp=total,
                                  geometry_iou_gain_pp=host))


def write_csv(path, rows):
    fields = list(rows[0]) if rows else []
    fields.extend(sorted(set().union(*(r.keys() for r in rows)) - set(fields)))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (dict, list)) else v for k, v in row.items()})


def fmt(value):
    return 'NA' if value is None else f'{value:.3f}'


def ci(stat):
    return fmt(stat['mean']) + (' [' + ', '.join(map(fmt, stat['ci95'])) + ']' if stat.get('ci95') else '')


def markdown(result):
    meta = result['run']
    lines = ['# 研究点二｜ZInD val Oracle 诊断', '',
             f'验证房屋 {meta["val_houses"]} 个，几何正房间对 {meta["positive_pairs"]} 个，'
             f'本次评测 {meta["evaluated_pairs"]} 对。耗时 {meta["elapsed_seconds"]:.1f} 秒。', '',
             f'单房深度来源 {meta["depth_sources"]}。失败 {meta["depth_failures"]}。', '',
             '可见区基于二维理想孔口。Door 的实际开闭状态未知，抽样图附带关联 RGB。'
             'IoU 增益为百分点，墙误差为 cm，置信区间按房屋聚类。', '',
             f'输入与配对异常计数 {meta["inventory_counts"]}。', '']
    for label, modes in result['results'].items():
        for mode, info in modes.items():
            lines += [f'## {label} · {mode.upper()}', '',
                      f'样本 {info["n"]}，几何有效 {info["geometry_n"]}，空 Vis {info["empty_vis"]} '
                      f'（{fmt(info["empty_vis_pct"])}%）。状态 {info["status"]}。', '',
                      '| 区域 | n | 均值 | 中位数 | P25 | P75 | P90 |',
                      '|---|---:|---:|---:|---:|---:|---:|']
            for key, stat in info['coverage'].items():
                lines.append('| ' + ' | '.join([key, str(stat['n'])] +
                             [fmt(stat[x]) for x in ('mean', 'median', 'p25', 'p75', 'p90')]) + ' |')
            lines += ['', '### 基线分区误差（cm）', '',
                      '| 区域 | 径向均值 / 中位数 | 法向均值 / 中位数 | 有效 n |',
                      '|---|---:|---:|---:|']
            base = info['variants']['Baseline']['metrics']
            for r in ('all', 'host', 'vis', 'other'):
                stats = [base.get(f'{r}_{metric}_{stat}_cm', dict(mean=None, n=0))
                         for metric in ('radial', 'normal') for stat in ('mean', 'median')]
                a, b, c, d = [fmt(s['mean']) for s in stats]
                lines.append(f'| {r} | {a} / {b} | {c} / {d} | {stats[2]["n"]} |')
            lines.append('')
            for key, stat in info['regional_error_vs_other'].items():
                lines.append(f'- {key} {ci(stat)}（n={stat["n"]}）。')
            for key, stat in info['aperture_types'].items():
                lines.append(f'- {key} 可见列占比均值 {fmt(stat["mean"])}%（n={stat["n"]}）。')
            lines += ['', '### 五组指标', '',
                      '| 组 | n | IoU % | Δ IoU [95% CI] | 双向墙误差 | Δ双向 | Host 法向 | Vis 法向 | ΔVis [95% CI] | 门中心 | 墙角度差 ° |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for g, item in info['variants'].items():
                m = item['metrics']
                def f(key):
                    return fmt(m.get(key, {}).get('mean'))
                lines.append(f'| {g} | {m.get("iou_pct", {}).get("n", 0)} | {f("iou_pct")} | {ci(item["iou_gain"])} | '
                             f'{f("wall_distance_cm")} | {f("gain_wall_distance_cm")} | {f("host_normal_mean_cm")} | '
                             f'{f("vis_normal_mean_cm")} | {ci(item["vis_gain"])} | {f("portal_center_cm")} | '
                             f'{f("host_parallel_deg")} |')
            raw = base.get('single_room_raw_iou_pct', {})
            lines += ['', f'同一基线在 layout_raw 上的 IoU 均值 {fmt(raw.get("mean"))}%（n={raw.get("n", 0)}）。', '',
                      '### 分桶增益（IoU pp / 全局墙 cm）', '',
                      '| 分桶 | n | Host | Vis | Host+Vis | Host+AdjCorners |',
                      '|---|---:|---:|---:|---:|---:|']
            for key, bucket in info['buckets'].items():
                lines.append(f'| {key} | {bucket["n"]} | ' + ' | '.join(
                    f'{ci(bucket["iou"][g])} / {fmt(bucket["wall"][g]["mean"])}'
                    for g in GROUPS if g != 'Baseline') + ' |')
            lines.append('')
    lines += ['## 位姿共同集', '',
              '| 口径 | GT 分母 | 共同几何 n | 共同 IoU n | GT PortalVis Δ | Pred PortalVis Δ | 衰减 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for label, comparison in result['pose_comparison'].items():
        s = comparison['metrics'][PORTAL + GAIN]
        lines.append(f'| {label} | {comparison["gt_total"]} | {comparison["common_geometry_n"]} | '
                     f'{s["drop"]["n"]} | {ci(s["gt"])} | {ci(s["pred"])} | {ci(s["drop"])} |')
    lines += [''] + [f'- {k} Pred 状态 {v["pred_status"]}。' for k, v in result['pose_comparison'].items()]
    verdict = result['decision']
    lines += ['', '## 路线判断', '', verdict['route'], '', verdict['pose'], '',
              '完整双源要求非空过半、中位可见列至少 8%、IoU 增益至少 1 pp、局部下降至少 2 cm，'
              '且两个增益区间下界大于零。几何优先要求中位数低于 5% 或 IoU 增益低于 0.5 pp，'
              '且几何组达到联合组正增益的 80%。位姿微调要求共同集 GT 增益至少 1 pp、相对衰减至少 30%，'
              '且衰减区间下界大于零。', '']
    return '\n'.join(lines)


def select_plots(candidates, count):
    keys = sorted(candidates, key=lambda k: ('occlusion' not in k[1] and 'seam' not in k[1], k))
    selected = []
    while keys and len(selected) < count:
        for key in keys[:]:
            if not candidates[key]:
                keys.remove(key)
                continue
            _, row, plot = candidates[key].pop(0)
            selected.append((key[1], row, plot))
            if len(selected) == count:
                break
    return selected


def render(out, samples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    out.mkdir(exist_ok=True)
    records = []
    for i, (bucket, row, plot) in enumerate(samples, 1):
        room, pred, grid, truth, _, masks, details = plot
        fig = plt.figure(figsize=(10, 8), constrained_layout=True)
        gs = fig.add_gridspec(3, 1, height_ratios=(4.3, 1, 1))
        ax = fig.add_subplot(gs[0])
        for j, (a, b) in enumerate(zip(room.walls.starts, room.walls.ends)):
            ax.plot(*np.stack((a, b)).T, 'k-', lw=1.25, label='A GT' if j == 0 else None)
        if pred is not None:
            p = pred[:, None] * grid
            ax.plot(*np.vstack((p, p[0])).T, '--', color='#777777', label='A prediction')
        ax.scatter(0, 0, c='black', s=18, label='A camera', zorder=5)
        vis, hosts = defaultdict(list), set()
        for j, d in enumerate(details):
            hosts |= d['host']
            for k, spans in d['intervals'].items():
                vis[k] += spans
            for a, b in zip(d['source_walls'].starts, d['source_walls'].ends):
                ax.plot(*np.stack((a, b)).T, '-', color='#bbbbbb', lw=.8)
            ax.scatter(*d['camera'], c='#bf3032', s=26, label='B camera' if j == 0 else None)
            ax.plot(*d['portal'].T, color='#ed9121', lw=5, label='Portal' if j == 0 else None, zorder=8)
            extent = np.linalg.norm(np.ptp(np.vstack((room.walls.starts, d['camera'])), axis=0))
            for k, e in enumerate(d['portal']):
                v = e - d['camera']
                if np.linalg.norm(v) > 0:
                    ax.plot(*np.stack((d['camera'], d['camera'] + extent * v / np.linalg.norm(v))).T,
                            '--', color='#71b4dd', lw=1.1, label='Cone' if j == k == 0 else None)
        for j, k in enumerate(sorted(hosts)):
            ax.plot(*np.stack((room.walls.starts[k], room.walls.ends[k])).T, color='#2359c4',
                    lw=3, label='Host wall' if j == 0 else None, zorder=7)
        mark = 'Visible wall'
        for k, spans in vis.items():
            if k in hosts:
                continue
            a, b = room.walls.starts[k], room.walls.ends[k]
            for lo, hi in merged_intervals(spans):
                ax.plot(*np.stack((a + lo * (b - a), a + hi * (b - a))).T, color='#149359',
                        lw=4, label=mark, zorder=7)
                mark = None
        blocked = np.logical_or.reduce([d['blocked'] for d in details]) & ~masks['vis']
        if blocked.any():
            ax.scatter(*(truth[:, None] * grid)[blocked].T, c='#955b71', s=7, label='Blocked', zorder=9)
        ax.set_aspect('equal')
        ax.set_xlabel('ZInD x (m)')
        ax.set_ylabel('ZInD y (m)')
        ax.legend(loc='upper left', fontsize=7, ncol=2)
        names = ('Base', 'Host', 'Vis', 'Host+Vis', 'Host+Adj')
        values = '  '.join(f'{name} {fmt(row.get(g + "__iou_pct"))}' for name, g in zip(names, GROUPS))
        ax.set_title(f'{row["sample_id"]} ({row["pose_mode"].upper()}) · Vis {row["vis_column_pct"]:.2f}%\nIoU %  {values}',
                     fontsize=10)
        for side, path, slot in [('A', row['target_image'], 1), ('B', row['source_image'], 2)]:
            panel = fig.add_subplot(gs[slot])
            try:
                with Image.open(path) as image:
                    image.thumbnail((640, 320))
                    panel.imshow(np.asarray(image))
            except OSError:
                panel.text(.5, .5, 'RGB unavailable', ha='center')
            panel.set_title(f'{side} panorama · door state unverified', fontsize=8)
            panel.axis('off')
        name = f'{i:02d}_{row["pose_mode"]}_{bucket}.png'
        fig.savefig(Path(out) / name, dpi=120)
        plt.close(fig)
        records.append(dict(image=name, bucket=bucket, sample_id=row['sample_id'],
                            pose_mode=row['pose_mode'], vis_column_pct=row['vis_column_pct'],
                            blocked_columns=row['blocked_portal_columns'], door_state=row['door_state']))
    write_csv(out / 'index.csv', records)
    return records
