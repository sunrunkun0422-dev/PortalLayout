"""Reproduce the frozen P2 common set and compare robust portal visibility."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from shapely.geometry import Point

from portallayout.datasets.zind_pair_mining import transform_points
from portallayout.evaluation import p2_oracle_report as report
from portallayout.evaluation.p2_oracle import Walls, coverage, directions, first_hits, merged_intervals
from portallayout.evaluation.p2_pose_visibility import NOMINAL_CAMERA_M, PortalRays, depenetrate, exterior_normal

GT = 'GT Pose + strict_order'
STRICT = 'Pred Pose + strict_order'
MID = 'Pred Pose + mid_portal'
DEPEN = 'Pred Pose + depenetrated'
GAIN = 'Oracle-PortalVis__gain_iou_pct'
COMBINED = 'Oracle-Host+PortalVis__gain_iou_pct'
STEP_M = .005


def rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def common_set(reference, filename):
    data = rows(reference / filename)
    ids = {r['sample_id'] for r in data if r['pose_mode'] == 'pred' and r['status'] == 'ok'}
    return {(r['pose_mode'], r['sample_id']): r for r in data if r['sample_id'] in ids}


def check_strict(actual, reference):
    index = {(r['pose_mode'], r['sample_id']): r for r in actual}
    for key, old in reference.items():
        current = index[key]
        for field in ('status', 'portal_types', 'host_columns', 'vis_columns', 'combined_columns',
                      'vis_column_pct', 'vis_perimeter_pct', 'Baseline__iou_pct', GAIN, COMBINED):
            value = current.get(field)
            if isinstance(value, (int, float)) and old[field]:
                equal = abs(value - float(old[field])) <= 1e-8
            else:
                equal = (value or '') == old[field]
            if not equal:
                raise ValueError(f'strict parity failed at {key}, {field}: {value} vs {old[field]}')


def load_predictions(path, pose_ids, digest):
    from tools.evaluate_zind_portal_geometry_val_full import _frozen_path

    result, hashes = {}, {}
    manifest_path = path.parent / 'full_val_manifest.json'
    indices = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest['split'] != 'val' or manifest['test_data_accessed']:
            raise ValueError('unexpected frozen prediction manifest')
        indices = {pid: i for i, pid in enumerate(manifest['pair_ids']) if pid in pose_ids}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            pid = item['pair_id']
            if pid not in pose_ids:
                continue
            if pid in result:
                raise ValueError(f'duplicate frozen prediction id {pid}')
            geometry = item['prediction']['geometry_modes']['candidate_local_m2']
            archive = _frozen_path(path.parent, indices[pid], pid) if pid in indices else None
            contours = {}
            if archive is not None and archive.is_file():
                hashes[pid] = digest(archive)
                with gzip.open(archive, 'rt') as payload:
                    frozen = json.load(payload)
                same = ('pair_id', 'house_id', 'floor_id', 'room_a', 'room_b', 'pano_a', 'pano_b')
                if any(frozen[k] != item[k] for k in same) or frozen['gt_available_to_prediction'] is not False:
                    raise ValueError(f'frozen prediction identity mismatch for {pid}')
                for side in 'AB':
                    layout = frozen.get('layout_' + side) or {}
                    contours[side] = layout.get('pre_manhattan_contour_zind_xy')
            target_key = (item['house_id'], item['floor_id'], item['room_a'], item['pano_a'])
            result[pid] = geometry, contours, target_key
    return result, hashes


def corrected_pose(record, a, b, strict_matrix, thickness):
    if record is None:
        return strict_matrix, {'status': 'missing_prediction_record', 'shift_nominal_m': 0.,
                               'separation_nominal_m': None}
    geometry, contours, forward_target = record
    if forward_target not in (a.key, b.key):
        raise ValueError('prediction direction does not match the frozen directed sample')
    reverse = forward_target == b.key
    contour = contours.get('B' if reverse else 'A')
    if contour is None:
        return strict_matrix, {'status': 'missing_predicted_contour', 'shift_nominal_m': 0.,
                               'separation_nominal_m': None}
    adjusted, audit = depenetrate(geometry, contour, reverse, thickness)
    target_units = np.diag([a.camera_m, a.camera_m, 1.])
    source_units = np.diag([1. / b.camera_m, 1. / b.camera_m, 1.])
    matrix = target_units @ adjusted @ source_units
    if not np.allclose(matrix[:2, :2], strict_matrix[:2, :2], rtol=1e-8, atol=1e-8):
        raise ValueError('correction changed rotation or scale')
    audit['shift_evaluation_m'] = float(np.linalg.norm(matrix[:2, 2] - strict_matrix[:2, 2]))
    return matrix, audit


def portal_geometries(pair, reverse, matrix, a, b):
    source = matrix[:2, 2]
    source_walls = Walls(transform_points(b.walls.starts, matrix),
                         transform_points(b.walls.ends, matrix), b.walls.exterior_count)
    outside = not a.shape.covers(Point(source))
    for kind, pa, pb in pair.openings:
        target, local = (pb, pa) if reverse else (pa, pb)
        transformed = local[0], transform_points(local[1], matrix)
        n_a = exterior_normal(a.walls, target[0], a.shape.exterior.is_ccw)
        n_b = matrix[:2, :2] @ exterior_normal(b.walls, local[0], b.shape.exterior.is_ccw)
        yield kind, PortalRays(source, a.walls, source_walls, target, transformed, n_a, n_b, outside)


def distance_bin(gap):
    if gap is None:
        return 'not_in_double_hit_cohort'
    if abs(gap) <= .05:
        return 'touching'
    if gap < -.30:
        return 'heavy_penetration'
    if gap < -.05:
        return 'light_penetration'
    return 'positive_separation'


def failure_row(job):
    sample_id, entries, points, edge, house = job
    records = [portal.diagnostic(points, edge) for _, portal in entries]
    gaps = [g for row in records for g in row['double_hit_gaps_m']]
    maximum = max(gaps) if gaps else None
    return dict(sample_id=sample_id, house=house, delta_d_max_m=maximum, reason=distance_bin(maximum),
                camera_in_target_or_boundary=any(r['camera_in_target_or_boundary'] for r in records),
                raw_double_hit_columns=sum(r['raw_double_hit_columns'] for r in records),
                double_hit_columns=len(gaps), facing_columns=sum(r['facing_columns'] for r in records),
                strict_order_columns_before_occlusion=sum(r['strict_order_columns_before_occlusion'] for r in records),
                double_hit_gaps_m=gaps)


def diagnose(failures):
    gaps = [r['delta_d_max_m'] for r in failures if r['delta_d_max_m'] is not None]
    return {
        'directed_n': len(failures), 'double_hit_n': len(gaps),
        'gap_percentiles_m': dict(zip(('min', 'p10', 'p25', 'median', 'p75', 'p90', 'max'),
                                      np.percentile(gaps, [0, 10, 25, 50, 75, 90, 100]).tolist())) if gaps else {},
        'bins': dict(Counter(r['reason'] for r in failures if r['delta_d_max_m'] is not None)),
        'camera_in_target_or_boundary_n': sum(r['camera_in_target_or_boundary'] for r in failures),
        'no_facing_ray_among_double_hits_n': sum(r['delta_d_max_m'] is not None and not r['facing_columns']
                                                for r in failures),
        'double_hit_columns': sum(r['double_hit_columns'] for r in failures),
        'wrong_facing_columns': sum(r['double_hit_columns'] - r['facing_columns'] for r in failures),
        'strict_order_columns_before_occlusion': sum(r['strict_order_columns_before_occlusion'] for r in failures),
    }


def robust_details(b, entries, points, edge, tolerance, step):
    details = []
    for kind, portal in entries:
        vis, blocked = portal.mid(points, edge, tolerance)
        spans = portal.wall_intervals(tolerance, step)
        details.append(dict(kind=kind, host={portal.target_portal[0]}, vis=vis, blocked=blocked,
                            intervals=spans, camera=portal.source, portal=portal.target_portal[1],
                            source=b, source_portal=portal.source_portal[1], source_walls=portal.source_walls))
    return details


def frozen_input(args, api):
    reference = args.strict_reference
    manifest = api.read(reference / 'manifest.json')
    pair_ref = common_set(reference, 'per_pair_metrics.csv')
    room_ref = common_set(reference, 'per_room_union_metrics.csv')
    if manifest['split'] != 'val' or manifest['test_data_accessed'] or not pair_ref or not room_ref:
        raise ValueError('expected the frozen val-only Strict comparison')
    root = (args.zind_root / 'data').resolve()
    partition = api.read(args.zind_root / 'zind_partition.json')
    if sorted(partition['val']) != manifest['val_houses']:
        raise ValueError('val house list differs from the frozen reference')
    inventory, _, annotations, _ = api.inventory(root, sorted(partition['val']), api.read(api.RELATION_CONFIG))
    if annotations != manifest['annotation_sha256']:
        raise ValueError('val annotations differ from the frozen reference')
    pair_ids = {r['pair_id'] for r in pair_ref.values()}
    pairs = [p for p in inventory if p.uid in pair_ids]
    if len(pairs) != len(pair_ids):
        raise ValueError('frozen positive pair inventory changed')
    if args.max_pairs is not None:
        # Keep each selected target's whole frozen neighbourhood in the smoke comparison.
        pairs = sorted(pairs, key=lambda p: sha256(p.uid.encode()).digest())[:args.max_pairs]
        ids = {p.uid for p in pairs}
        pair_ref = {k: r for k, r in pair_ref.items() if r['pair_id'] in ids}
        neighbours = Counter('/'.join(room.uid) for p in pairs for room in (p.a, p.b))
        room_ref = {k: r for k, r in room_ref.items() if neighbours[k[1]] == int(r['eligible_neighbors'])}
    degree = Counter(room.uid for p in inventory for room in (p.a, p.b))
    poses, contract = api.pose_index(args.pose_cache, pairs)
    if contract != manifest['pose_contract']:
        raise ValueError('Pred pose cache differs from reference')
    for r in pair_ref.values():
        if r['pose_mode'] == 'pred' and poses[r['pair_id']][2] != r['pose_cache_pair_id']:
            raise ValueError('frozen pose record changed')
    depths = api.Depths(args.depth_cache, reference.parent / 'single_room_depth_cache', root,
                       args.device, read_only=True)
    if depths.contract != manifest['branch_contract']:
        raise ValueError('single-room baseline differs from reference')
    rooms = {room.uid: room for p in pairs for room in (p.a, p.b)}
    predicted = {uid: depths.obtain(room) for uid, room in rooms.items()}
    if any(val is None for val, _ in predicted.values()):
        raise ValueError('shared-set snapshot is missing frozen single-room depth')
    return pairs, degree, pair_ref, room_ref, poses, predicted, contract


def run(args, api):
    start = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out = args.output_dir / ('pred_pose_fix_' + timestamp)
    out.mkdir()
    print('产物目录', out, flush=True)
    pairs, degree, pair_ref, room_ref, poses, predicted, contract = frozen_input(args, api)
    frozen_pairs, frozen_rooms, _ = api.evaluate(pairs, poses, predicted, ('gt', 'pred'), degree, 0)
    check_strict(frozen_pairs, pair_ref)
    check_strict(frozen_rooms, room_ref)
    for entries, frozen in ((frozen_pairs, pair_ref), (frozen_rooms, room_ref)):
        entries[:] = [r for r in entries if (r['pose_mode'], r['sample_id']) in frozen]
        for r in entries:
            r['comparison'] = GT if r['pose_mode'] == 'gt' else STRICT
    print(f'Strict 逐样本复现通过，有向对 {len(frozen_pairs)//2}，房间 {len(frozen_rooms)//2}', flush=True)

    strict_pairs = {r['sample_id']: r for r in frozen_pairs if r['comparison'] == STRICT}
    grid = directions(api.WIDTH)
    grids, jobs, failures = {}, [], []
    for pair in pairs:
        _, matrix, pid = poses[pair.uid]
        for reverse, a, b, pose in ((False, pair.a, pair.b, matrix),
                                    (True, pair.b, pair.a, np.linalg.inv(matrix))):
            sid = pair.uid + ('/B_from_A' if reverse else '/A_from_B')
            if a.uid not in grids:
                r, edge = first_hits(np.zeros(2), grid, a.walls)
                grids[a.uid] = grid, r, edge
            _, r, edge = grids[a.uid]
            points = r[:, None] * grid
            current = list(portal_geometries(pair, reverse, pose, a, b))
            failures.append(failure_row((sid, current, points, edge, a.uid[0])))
            jobs.append((pair, reverse, a, b, pose, pid, sid, current))
    diagnosis = diagnose(failures)
    if args.max_pairs is None and diagnosis['double_hit_n'] != 414:
        raise ValueError('frozen pre-fix double-hit denominator changed')
    report.write_csv(out / 'pred_pose_failure_per_pair.csv', failures)
    api.write(out / 'pred_pose_failure_distribution.json', diagnosis)
    print('已保存修复前失败分布', diagnosis['bins'], flush=True)

    modes = [MID, DEPEN] if args.portal_vis_mode == 'all' else [
        MID if args.portal_vis_mode == 'mid_portal' else DEPEN]
    prediction_records, prediction_hashes = ({}, {})
    if DEPEN in modes:
        prediction_records, prediction_hashes = load_predictions(
            args.pose_cache.resolve(), {j[5] for j in jobs}, api.digest)
    plots, resolutions = robust_evaluation(api, args, jobs, modes, grids, strict_pairs, room_ref, degree,
                                           predicted, prediction_records, frozen_pairs, frozen_rooms)
    report.write_csv(out / 'per_pair_metrics.csv', frozen_pairs)
    report.write_csv(out / 'per_room_union_metrics.csv', frozen_rooms)
    plot_count = render(out / 'vis_sanity_fixed', plots, min(args.num_vis, 10))
    result = summarize(frozen_pairs, frozen_rooms, [GT, STRICT] + modes, diagnosis)
    result.update(plot_count=plot_count, rescued_for_plots=len(plots), resolution_checks=resolutions,
                  parameters=dict(penetration_tol_m=args.penetration_tol, min_wall_thickness_m=args.min_wall_thickness,
                                  nominal_camera_m=NOMINAL_CAMERA_M, robust_wall_step_m=STEP_M),
                  elapsed_seconds=perf_counter() - start, smoke=args.max_pairs is not None,
                  provenance=dict(reference=str(args.strict_reference.resolve()), pose_contract=contract,
                                  reference_pair_sha256=api.digest(args.strict_reference / 'per_pair_metrics.csv'),
                                  reference_room_sha256=api.digest(args.strict_reference / 'per_room_union_metrics.csv'),
                                  code_sha256={str(p.relative_to(api.ROOT)): api.digest(p) for p in (
                                      Path(__file__).resolve(), Path(api.__file__).resolve(),
                                      api.ROOT / 'portallayout/evaluation/p2_pose_visibility.py',
                                      api.ROOT / 'portallayout/evaluation/p2_oracle.py')},
                                  test_data_accessed=False,
                                  prediction_source='frozen M2 per-pair cache and pre-Manhattan contours',
                                  prediction_contour_sha256=prediction_hashes))
    reference_open = [r for r in rows(args.strict_reference / 'per_room_union_metrics.csv')
                      if r['pose_mode'] == 'gt' and r['portal_types'] == 'opening']
    result['reference_opening_only_room_n'] = len(reference_open)
    result['reference_opening_only_mean_gain_pp'] = (
        float(np.mean([float(r[GAIN]) for r in reference_open])) if reference_open else None)
    api.write(out / 'pred_pose_fix_summary.json', result)
    path = out / 'pred_pose_fix_comparison.md'
    path.write_text(markdown(result), encoding='utf-8')
    print(f'完成 {result["elapsed_seconds"]:.1f} 秒，报告 {path}', flush=True)
    return 0


def robust_evaluation(api, args, jobs, modes, grids, strict_pairs, room_ref, degree,
                      predictions, records, pair_rows, room_rows):
    plots = []
    resolution = []
    unions = defaultdict(list)
    for index, (pair, rev, a, b, pose, pid, sid, entries) in enumerate(jobs, 1):
        grid, truth, edge = grids[a.uid]
        points = truth[:, None] * grid
        gt = api.regions(pair, rev, api.gt_pose(a, b), grids)
        states = []
        for mode in modes:
            audit = {}
            portals = entries
            if mode == DEPEN:
                adjusted, audit = corrected_pose(records.get(pid), a, b, pose, args.min_wall_thickness)
                if audit['status'] == 'corrected':
                    portals = list(portal_geometries(pair, rev, adjusted, a, b))
            details = robust_details(b, portals, points, edge, args.penetration_tol, STEP_M)
            if args.max_pairs is not None:
                refined = robust_details(b, portals, points, edge, args.penetration_tol, STEP_M / 2)
                _, coarse = coverage(details, edge, a.walls)
                _, fine = coverage(refined, edge, a.walls)
                resolution.append(abs(coarse['vis_m'] - fine['vis_m']))
            row, plot = api.evaluation_row(
                a, 'pred', sid, details, gt, grids[a.uid], predictions[a.uid], comparison=mode, pair_id=pair.uid,
                source_room=b.uid[-1], source_pano=b.pano, pose_cache_pair_id=pid,
                correction_status=audit.get('status'), correction=audit)
            pair_rows.append(row)
            if ('pred', '/'.join(a.uid)) in room_ref:
                unions[mode, a.uid].append((a, details, gt, audit.get('status')))
            states.append((mode, row, plot))
        old = strict_pairs[sid]
        if args.num_vis and old['vis_columns'] == 0 and any(row['vis_columns'] > 0 for _, row, _ in states):
            strict_details = api.regions(pair, rev, pose, grids)
            masks, _ = coverage(strict_details, edge, a.walls)
            strict_plot = (a, predictions[a.uid][0], grid, truth, edge, masks, strict_details)
            plots.append((sid, [(STRICT, old, strict_plot)] + states))
        if index % 100 == 0 or index == len(jobs):
            print(f'宽容模式有向对进度 {index}/{len(jobs)}', flush=True)

    for (mode, uid), links in sorted(unions.items()):
        a = links[0][0]
        if len(links) != degree[uid]:
            raise ValueError(f'changed frozen neighbourhood: {uid}')
        detail = [item for _, ds, _, _ in links for item in ds]
        gt = [item for _, _, ds, _ in links for item in ds]
        audit = dict(Counter(status for _, _, _, status in links if status is not None))
        row, _ = api.evaluation_row(
            a, 'pred', '/'.join(uid), detail, gt, grids[uid], predictions[uid], comparison=mode,
            correction_status_counts=audit, eligible_neighbors=degree[uid], sampled_neighbors=len(links))
        room_rows.append(row)
    return plots, {'n': len(resolution), 'median_error_m': float(np.median(resolution)) if resolution else None,
                   'max_error_m': max(resolution) if resolution else None}


def bucket(row):
    return {'opening': 'opening_only', 'door': 'door_only'}.get(row.get('portal_types'), 'mixed')


def measure(data):
    good = [r for r in data if 'vis_columns' in r]
    return dict(n=len(data), geometry_n=len(good), nonempty=sum(r['vis_columns'] > 0 for r in good),
                median_vis_pct=report.distribution(r['vis_column_pct'] for r in good)['median'],
                portal_iou_gain=report.paired_ci(data, GAIN), combined_iou_gain=report.paired_ci(data, COMBINED))


def summarize(pair_rows, room_rows, modes, diagnosis):
    groups = {}
    for name in ('all', 'opening_only', 'door_only'):
        p = [r for r in pair_rows if name == 'all' or bucket(r) == name]
        q = [r for r in room_rows if name == 'all' or bucket(r) == name]
        old = {r['sample_id']: r for r in q if r['comparison'] == STRICT}
        group = {}
        for mode in modes:
            ds = [r for r in p if r['comparison'] == mode]
            rs = [r for r in q if r['comparison'] == mode]
            paired = {}
            for field in (GAIN, COMBINED):
                changes = [{'house': r['house'], field: r[field] - old[r['sample_id']][field]}
                           for r in rs if r['sample_id'] in old and r.get(field) is not None
                           and old[r['sample_id']].get(field) is not None]
                paired[field] = report.paired_ci(changes, field)
            group[mode] = dict(directed=measure(ds), rooms=measure(rs), vs_pred_strict=paired)
        groups[name] = group
    strict = {r['sample_id']: r for r in pair_rows if r['comparison'] == STRICT}
    directed_corrections = [r for r in pair_rows if r['comparison'] == DEPEN]
    good_status = {'corrected', 'already_separated'}
    corrected_rooms = [r for r in room_rows if r['comparison'] == DEPEN
                       and set(r['correction_status_counts']) <= good_status]
    corrected_pairs = [r for r in directed_corrections if r['correction_status'] in good_status]
    opening_recovery = {}
    for mode in modes:
        if mode not in (MID, DEPEN):
            continue
        ds = [r for r in pair_rows if r['comparison'] == mode]
        opening_recovery[mode] = {'rescued_directions': sum(r['vis_columns'] > 0 and
                                      not strict[r['sample_id']]['vis_columns'] for r in ds),
                                  'positive_rescues': sum(r['vis_columns'] > 0 and
                                      not strict[r['sample_id']]['vis_columns'] and (r.get(GAIN) or 0) > 0
                                      for r in ds),
                                  'negative_rescues': sum(r['vis_columns'] > 0 and
                                      not strict[r['sample_id']]['vis_columns'] and (r.get(GAIN) or 0) < 0
                                      for r in ds)}
    mid = {r['sample_id']: r for r in room_rows if r['comparison'] == MID}
    added_normal_shift = {}
    for field in (GAIN, COMBINED):
        diff = [{'house': r['house'], field: r[field] - mid[r['sample_id']][field]}
                for r in room_rows if r['comparison'] == DEPEN and r['sample_id'] in mid
                and r.get(field) is not None and mid[r['sample_id']].get(field) is not None]
        added_normal_shift[field] = report.paired_ci(diff, field)
    return dict(groups=groups, diagnosis=diagnosis, recovery=opening_recovery,
                depenetrated_vs_mid=added_normal_shift,
                correction_status=dict(Counter(r['correction_status'] for r in directed_corrections)),
                nominal_shift_m=report.distribution(r['correction']['shift_nominal_m'] for r in corrected_pairs),
                successful_correction_subset=dict(directed=measure(corrected_pairs), rooms=measure(corrected_rooms)))


def markdown(result):
    d = result['diagnosis']
    params = result['parameters']
    summary = ['# ZInD Pred Pose 可见性修复对比', '',
               f'冻结 Strict 逐样本复现通过。耗时 {result["elapsed_seconds"]:.1f} 秒。'
               f'本次运行模式为 {"冒烟" if result["smoke"] else "完整共同集"}。', '',
               '## 修复前双孔口诊断', '',
               f'有向对 {d["directed_n"]}，外侧相机且至少一列双命中 {d["double_hit_n"]}。'
               f'取每对最佳穿越列的 Δd = dA−dB，单位 m。', '',
               '| Min | P10 | P25 | Median | P75 | P90 | Max |',
               '|---:|---:|---:|---:|---:|---:|---:|',
               '| ' + ' | '.join(report.fmt(d['gap_percentiles_m'].get(k))
                                 for k in ('min', 'p10', 'p25', 'median', 'p75', 'p90', 'max')) + ' |', '',
               '| 原因 | 对数 | 占双命中比例 |', '|---|---:|---:|']
    for key, label in (('touching', '贴合'), ('light_penetration', '轻度翻转'),
                       ('heavy_penetration', '重度翻转'), ('positive_separation', '正向间距 >5 cm')):
        count = d['bins'].get(key, 0)
        pct = report.fmt(100 * count / d['double_hit_n'] if d['double_hit_n'] else None)
        summary.append(f'| {label} | {count} | {pct}% |')
    summary += ['', f'B 相机位于 A 内或边界共 {d["camera_in_target_or_boundary_n"]} 对，在双命中队列之前排除。'
                 f'双命中队列中，无正确穿越法向的样本为 {d["no_facing_ray_among_double_hits_n"]} 对，'
                 f'逐列法向反向命中 {d["wrong_facing_columns"]}/{d["double_hit_columns"]}。', '',
                 f'穿模容差 {params["penetration_tol_m"]:.2f} m，最小孔口分离 {params["min_wall_thickness_m"]:.2f} m。'
                 f'法向校正以 {params["nominal_camera_m"]:.2f} m 名义相机高度换算，'
                 '矩阵校正只读取冻结预测。可见性评分和 GT 替换使用标注几何。', '',
                 '中面模式要求有限射线同时命中两侧孔口，A 的遮挡从较远的孔口之后检查。'
                 'IoU 增益单位为百分点，掩码为空的有效样本保留。', '']
    for group, modes in result['groups'].items():
        summary += [f'## {group}', '',
                    '| 模式 | 有效有向对 | 有效房间 | 可见非空对/房 | Vis 中位数 对/房 % | PortalVis Δ | Host+PortalVis Δ | 相对 Pred Strict 的 PortalVis Δ [95% CI] |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
        for mode, row in modes.items():
            p, r = row['directed'], row['rooms']
            summary.append(f'| {mode} | {p["geometry_n"]} | {r["geometry_n"]} | {p["nonempty"]}/{r["nonempty"]} | '
                           f'{report.fmt(p["median_vis_pct"])} / {report.fmt(r["median_vis_pct"])} | '
                           f'{report.ci(r["portal_iou_gain"])} | {report.ci(r["combined_iou_gain"])} | '
                           f'{report.ci(row["vs_pred_strict"][GAIN])} |')
        summary.append('')
    summary += [f'历史全量 GT 的纯开放开口房间共 {result["reference_opening_only_room_n"]} 个，'
                f'PortalVis 增益均值 {report.fmt(result["reference_opening_only_mean_gain_pp"])} pp。'
                '本共同集开放开口的 Pred 修复效果无数据可估计。', '',
                '## 恢复与校正状态', '']
    for mode, counts in result['recovery'].items():
        summary.append(f'- {mode} 恢复 {counts["rescued_directions"]} 个 Strict 为空的有向对，'
                       f'其中正增益 {counts["positive_rescues"]}，负增益 {counts["negative_rescues"]}。')
    added = result['depenetrated_vs_mid'][GAIN]
    if added['n']:
        summary.append(f'- 在同一批 {added["n"]} 个房间中，法向平移在 Mid 之上增加 '
                       f'{report.ci(added)} pp 的 PortalVis IoU 增益。')
    summary += [f'- 法向校正状态 {result["correction_status"]}。',
                f'- 校正有效子集房间 PortalVis 平均增益 '
                f'{report.ci(result["successful_correction_subset"]["rooms"]["portal_iou_gain"])} pp。',
                f'- 并排图 {result["plot_count"]} 张，共有 {result["rescued_for_plots"]} 个候选。',
                '- 宽容通过的射线仍需真实门状态和图像可见性核查。', '']
    return '\n'.join(summary)


def plot_priority(item):
    sid, panels = item
    by_mode = {mode: row for mode, row, _ in panels[1:] if row['vis_columns']}
    negative = any((row.get(GAIN) or 0) < 0 for row in by_mode.values())
    return ('negative' if negative else '+'.join(by_mode),
            sha256(f'123:{sid}'.encode()).hexdigest())


def render(out, candidates, number):
    out.mkdir()
    if not candidates or not number:
        return 0
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    by_bucket = defaultdict(list)
    for item in sorted(candidates, key=plot_priority):
        by_bucket[plot_priority(item)[0]].append(item)
    selected = []
    while by_bucket and len(selected) < number:
        for key in list(by_bucket):
            selected.append(by_bucket[key].pop(0))
            if not by_bucket[key]:
                del by_bucket[key]
            if len(selected) == number:
                break
    index = []
    for i, (sid, panels) in enumerate(selected, 1):
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5),
                                 sharex=True, sharey=True, constrained_layout=True)
        for axis, (mode, row, plot) in zip(axes, panels):
            draw(axis, mode, row, plot)
        fig.suptitle(sid + '\nBlack A GT   |   Gray B GT in evaluated pose   |   Orange A portal   |   Purple B portal')
        name = f'{i:02d}.png'
        fig.savefig(out / name, dpi=130)
        plt.close(fig)
        index.append(dict(file=name, sample_id=sid, vis_columns={mode: row['vis_columns']
                                                               for mode, row, _ in panels},
                          portal_iou_gain_pp={mode: row.get(GAIN) for mode, row, _ in panels}))
    report.write_csv(out / 'index.csv', index)
    return len(selected)


def draw(axis, mode, row, plot):
    room, _, _, _, _, _, details = plot
    for a, b in zip(room.walls.starts, room.walls.ends):
        axis.plot(*np.stack((a, b)).T, 'k-', lw=1.)
    axis.scatter(0, 0, s=15, c='black')
    host = set().union(*(d['host'] for d in details))
    for d in details:
        source = d['camera']
        for a, b in zip(d['source_walls'].starts, d['source_walls'].ends):
            axis.plot(*np.stack((a, b)).T, color='#a7abb0', lw=.8)
        axis.scatter(*source, c='#bf3032', s=28, zorder=6)
        axis.annotate('B', source, xytext=(5, 4), textcoords='offset points', color='#bf3032')
        axis.plot(*d['portal'].T, color='#f5a000', lw=4, zorder=7)
        axis.plot(*d['source_portal'].T, color='#9250a8', lw=2, zorder=8)
        extent = np.linalg.norm(np.ptp(np.vstack((room.walls.starts, source)), axis=0))
        for endpoint in d['portal']:
            ray = endpoint - source
            if np.linalg.norm(ray) > 0:
                axis.plot(*np.stack((source, source + extent * ray / np.linalg.norm(ray))).T,
                          '--', color='#70afdb', lw=.8)
        for edge, spans in d['intervals'].items():
            if edge not in host:
                a, b = room.walls.starts[edge], room.walls.ends[edge]
                for lo, hi in merged_intervals(spans):
                    axis.plot(*np.stack((a + lo * (b - a), a + hi * (b - a))).T,
                              color='#149359', lw=3, zorder=5)
    axis.set_aspect('equal')
    axis.set_title(f'{mode}\nVis {row["vis_column_pct"]:.2f}% · ΔIoU {report.fmt(row.get(GAIN))} pp')
    axis.set_xlabel('ZInD x (m)')
