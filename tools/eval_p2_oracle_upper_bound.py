#!/usr/bin/env python3
"""Evaluate the host-wall and portal-visibility Oracle on official ZInD val."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from portallayout.datasets.zind_observable_pairs import geometry_relation, make_unit
from portallayout.datasets.zind_pair_mining import transform_points, zind_transform_matrix
from portallayout.evaluation.p2_oracle import (
    GROUPS, Walls, attach_aperture, coverage, directions, first_hits, portal_visibility,
    score_variants, wall_intervals,
)

WIDTH = 256
SEED = 123
ZIND = ROOT.parent / 'zind'
CONFIG = ROOT / 'configs/layout/zind_all.yaml'
CHECKPOINT = ROOT / 'checkpoints/Bi_Layout_Net/zind_all/zind_all_best_model.pkl'
RELATION_CONFIG = ROOT / 'configs/zind_observable_pairs_v1.json'
CACHE = ROOT / 'checkpoints/Cross_Scene_Matcher/zind_matching_feature_cache/val'
POSE = ROOT / 'outputs/zind_geometry_val_full/t3_frozen_m2'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


@dataclass
class Room:
    uid: tuple
    pano: str
    image: Path
    matrix: np.ndarray
    local_m: float
    camera_m: float
    shape: Polygon
    raw: Polygon
    walls: Walls

    @property
    def key(self):
        return (*self.uid, self.pano)

    def floor_to_metric(self, points):
        return transform_points(points, np.linalg.inv(self.matrix)) * self.local_m

    def metric_to_floor(self, points):
        return transform_points(points / self.local_m, self.matrix)


@dataclass
class Pair:
    a: Room
    b: Room
    openings: list
    expected_openings: int

    @property
    def uid(self):
        return '/'.join((*self.a.uid, self.b.uid[-1]))


def layout_shape(layout, factor):
    try:
        shape = Polygon(np.asarray(layout['vertices'], dtype=float) * factor,
                        [np.asarray(ring, dtype=float) * factor for ring in layout.get('internal', [])])
        if shape.is_valid and shape.area > 1e-8 and shape.contains(Point(0, 0)):
            return shape
    except (KeyError, TypeError, ValueError):
        pass
    return None


def make_rooms(house, floor, rooms, metric, root, cfg, issues):
    units = []
    for rid, partials in sorted(rooms.items()):
        views = []
        candidates = {}
        for partial, panos in sorted(partials.items()):
            for pid, raw in sorted(panos.items()):
                try:
                    matrix = zind_transform_matrix(raw['floor_plan_transformation'])
                    local_m = float(np.linalg.norm(matrix[:2, 0])) * metric
                    camera_m = local_m * float(raw['camera_height'])
                    assert np.isfinite(matrix).all() and camera_m > 0 and raw['is_inside'] is True
                    image = (root / house / raw['image_path']).resolve()
                    image.relative_to(root)
                    ref = '/'.join((house, floor, rid, partial, pid))
                except (KeyError, ValueError, TypeError, AssertionError):
                    issues['invalid_view_source'] += 1
                    continue
                view = {'id': ref, 'matrix': matrix, 'source': ref, 'raw': raw,
                        'primary': bool(raw.get('is_primary')), 'image': image}
                views.append(view)
                shape = layout_shape(raw.get('layout_complete', {}), local_m)
                if shape is None:
                    issues['invalid_complete_view'] += 1
                    continue
                candidates[ref] = Room((house, floor, rid), pid, image, matrix, local_m, camera_m,
                                       shape, layout_shape(raw.get('layout_raw', {}), local_m),
                                       Walls.from_polygon(shape))
        if not candidates:
            issues['no_eligible_room_view'] += 1
            continue
        anchor = min((view for view in views if view['id'] in candidates),
                     key=lambda view: (not view['primary'], view['id']))
        # A duplicate bare ID makes historical pose linkage ambiguous.
        room = candidates[anchor['id']]
        if sum(view['id'].rsplit('/', 1)[-1] == room.pano for view in views) != 1:
            issues['ambiguous_pose_view_id'] += 1
            room.pano = anchor['id'].split('/')[-2] + '/' + room.pano
        unit = make_unit(rid, rid, None, views, 'layout_complete', metric, cfg)
        issues.update('room_' + reason.rsplit(':', 1)[-1] for reason in unit['issues'])
        units.append((unit, room))
    return units


def inventory(root, houses, cfg):
    pairs = []
    issues, provenance = Counter(), {}
    exclusions = []
    for house in houses:
        path = root / house / 'zind_data.json'
        if not path.is_file():
            issues['missing_house_annotation'] += 1
            continue
        payload = read(path)
        provenance[house] = digest(path)
        for floor, records in sorted(payload.get('merger', {}).items()):
            metric = payload.get('scale_meters_per_coordinate', {}).get(floor)
            if not isinstance(metric, (float, int)) or not np.isfinite(metric) or metric <= 0:
                issues['missing_floor_scale'] += 1
                exclusions.append({'floor': [house, floor], 'reason': 'missing_floor_scale'})
                continue
            units = make_rooms(house, floor, records, metric, root, cfg, issues)
            for (a, room_a), (b, room_b) in combinations(units, 2):
                relation = geometry_relation(a, b, metric, cfg)
                label = relation['adjacency']
                issues['adjacency_' + label] += 1
                if label != 'positive':
                    if label == 'unknown':
                        reasons = sorted({r if isinstance(r, str) else r['reason'] for r in relation['conflicts']})
                        issues.update('adjacency_unknown_' + r for r in reasons)
                        exclusions.append({'rooms': [room_a.uid, room_b.uid], 'reasons': reasons})
                    continue
                openings = []
                for match in relation['matches']:
                    try:
                        item = []
                        for room, side in ((room_a, 'opening_a'), (room_b, 'opening_b')):
                            segment = room.floor_to_metric(match[side]['floor_endpoints'])
                            item.append(attach_aperture(segment, room.walls))
                        openings.append((match['opening_a']['kind'], *item))
                    except ValueError as exc:
                        issues[str(exc)] += 1
                        exclusions.append({'rooms': [room_a.uid, room_b.uid],
                                           'openings': [match['opening_a']['id'], match['opening_b']['id']],
                                           'reason': str(exc)})
                # Keep a failed GT mapping in the directed denominator.
                pairs.append(Pair(room_a, room_b, openings, len(relation["matches"])))
                if len(openings) < len(relation['matches']):
                    issues['positive_pairs_incomplete_opening_geometry'] += 1
    return pairs, issues, provenance, exclusions


def gt_pose(a, b):
    ratio = a.local_m / b.local_m
    relative = np.linalg.solve(a.matrix, b.matrix)
    relative[:2, :2] *= ratio
    relative[:2, 2] *= a.local_m
    return relative


def regions(pair, reverse, matrix, grids):
    a, b = (pair.b, pair.a) if reverse else (pair.a, pair.b)
    grid, truth, edges = grids[a.uid]
    source = matrix[:2, 2]
    start = transform_points(b.walls.starts, matrix)
    end = transform_points(b.walls.ends, matrix)
    source_walls = Walls(start, end, b.walls.exterior_count)
    camera_outside = not a.shape.covers(Point(source))
    points = truth[:, None] * grid
    details = []
    for kind, pa, pb in pair.openings:
        target, original = (pb, pa) if reverse else (pa, pb)
        transformed = (original[0], transform_points(original[1], matrix))
        flags, blocked = portal_visibility(points, edges, source, a.walls, source_walls, target, transformed)
        spans = wall_intervals(a.walls, source, source_walls, target, transformed) if camera_outside else {}
        if not camera_outside:
            flags[:] = False
            blocked[:] = False
        details.append({'kind': kind, 'host': {target[0]}, 'vis': flags, 'blocked': blocked,
                        'intervals': spans, 'camera': source, 'portal': target[1], 'source': b,
                        'source_portal': transformed[1], 'source_walls': source_walls})
    return details


def validated_pose(row):
    pred = row['prediction']
    if not pred['is_match']:
        return 'no_match', None
    if not row['evaluation']['selected_candidate_correct']:
        return 'wrong_opening', None
    pose = pred['geometry_modes']['candidate_local_m2']
    if not pose['pose_valid']:
        return 'pose_failed', None
    from portallayout.geometry.floor_geometry import similarity

    record = pose['relative_pose']
    value = np.asarray(record['T_B_to_A'])
    if (record['coordinate_system'] != 'ZInD panorama-A local xy'
            or value.shape != (3, 3) or not np.isfinite(value).all()
            or not np.allclose(value[2], [0, 0, 1])
            or np.linalg.det(value[:2, :2]) <= 0):
        return 'invalid_pose_contract', None
    try:
        return 'ok', similarity(value)
    except ValueError:
        return 'invalid_pose_contract', None


def pose_index(path, pairs):
    if not path.is_file():
        return {}, {}
    metadata = read(path.parent / 'run_metadata.json')
    if (metadata['split'] != 'val' or metadata['test_data_accessed'] is not False
            or metadata['gt_available_to_geometry'] is not False
            or metadata['gt_available_to_prediction'] is not False):
        raise ValueError('historical pose cache contract mismatch')
    keys = {(pair.a.key, pair.b.key): pair for pair in pairs}
    keys.update({(b, a): pair for (a, b), pair in list(keys.items())})
    cache = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            floor = row['house_id'], row['floor_id']
            a = (*floor, row['room_a'], row['pano_a'])
            b = (*floor, row['room_b'], row['pano_b'])
            if (a, b) not in keys:
                continue
            pair = keys[a, b]
            status, value = validated_pose(row)
            if status == 'ok':
                ra, rb = (pair.a, pair.b) if a == pair.a.key else (pair.b, pair.a)
                endpoints = row['ground_truth']
                target_a = np.asarray(endpoints['target_portal_endpoints_A']) * ra.local_m
                target_b = np.asarray(endpoints['target_portal_endpoints_B']) * rb.local_m
                def agrees(segment, expected):
                    return min(np.linalg.norm(segment - expected, axis=1).max(),
                               np.linalg.norm(segment[::-1] - expected, axis=1).max()) <= .20
                if not any(agrees(pa[1], target_a) and agrees(pb[1], target_b)
                           for _, pa, pb in (pair.openings if a == pair.a.key
                                             else [(kind, pb, pa) for kind, pa, pb in pair.openings])):
                    status, value = 'wrong_inventory_opening', None
                else:
                    value = np.diag([ra.camera_m, ra.camera_m, 1]) @ value @ np.diag(
                        [1 / rb.camera_m, 1 / rb.camera_m, 1])
                    if a != pair.a.key:
                        value = np.linalg.inv(value)
            cache[pair.uid].append((status, value, row['pair_id']))
    result = {}
    for pair_id, rows in cache.items():
        valid = [item for item in rows if item[0] == 'ok']
        if len(valid) > 1 and not all(np.allclose(valid[0][1], item[1], atol=1e-5) for item in valid[1:]):
            result[pair_id] = ('ambiguous_pose_records', None, None)
        else:
            result[pair_id] = (valid or sorted(rows, key=lambda item: item[2]))[0]
    return result, {'sha256': digest(path), 'source_checkpoint': metadata['checkpoint']['sha256']}


class Depths:
    def __init__(self, cache, new_cache, root, device, read_only=False):
        self.cache = cache
        self.new = new_cache
        self.root = root
        self.device = device
        self.model = None
        self.read_only = read_only
        self.from_cache = {}
        self.sources = Counter()
        self.contract = {'config_sha256': digest(CONFIG), 'checkpoint_sha256': digest(CHECKPOINT),
                         'shape': [512, 1024], 'width': WIDTH, 'branch': 'new_depth'}
        if (cache / 'metadata.json').is_file():
            meta = read(cache / 'metadata.json')
            ckpt = meta['bi_layout_checkpoint']
            valid = (meta['split'] == 'val' and meta['complete'] and not meta['uses_ground_truth_depth']
                     and meta['branch_order'] == 'extended_first' and meta['token_count'] == WIDTH
                     and meta['image_shape'] == self.contract['shape']
                     and meta['bi_layout_config']['sha256'] == self.contract['config_sha256']
                     and ckpt['size'] == CHECKPOINT.stat().st_size
                     and ckpt['mtime_ns'] == CHECKPOINT.stat().st_mtime_ns)
            old = Path(ckpt['path'])
            if old.is_file() and not old.samefile(CHECKPOINT):
                valid &= digest(old) == self.contract['checkpoint_sha256']
            if not valid:
                raise ValueError('single-room legacy cache contract mismatch')
            self.depth = np.load(cache / 'enclosed_depth.npy', mmap_mode='r', allow_pickle=False)
            completed = np.load(cache / 'completed.npy', allow_pickle=False)
            if self.depth.shape != (len(meta['views']), WIDTH) or len(completed) != len(self.depth):
                raise ValueError('single-room legacy cache shape mismatch')
            self.from_cache = {v['relative_image_path']: v['index'] for v in meta['views']
                               if completed[v['index']]}
            self.contract.update(existing_metadata_sha256=digest(cache / 'metadata.json'),
                                 existing_depth_sha256=digest(cache / 'enclosed_depth.npy'),
                                 legacy_checkpoint_identity='size_and_mtime_plus_hash_when_original_path_exists')
        contract = new_cache / 'contract.json'
        if contract.exists() and read(contract) != self.contract:
            raise ValueError('local cache contract mismatch')
        if read_only and not contract.is_file():
            raise ValueError('frozen local depth cache contract missing')
        if not read_only:
            new_cache.mkdir(exist_ok=True)
            write(contract, self.contract)

    def obtain(self, room):
        relative = room.image.relative_to(self.root).as_posix()
        cache_key = sha256(relative.encode()).hexdigest()
        path = self.new / (cache_key + '.npy')
        if relative in self.from_cache:
            values, source = self.depth[self.from_cache[relative]], 'legacy_val_cache'
        elif path.exists():
            values, source = np.load(path, allow_pickle=False), 'local_cache'
        else:
            if self.read_only:
                return None, 'missing_frozen_depth'
            if not room.image.is_file():
                return None, 'missing_image'
            import torch
            from PIL import Image
            from portallayout.engine.single_view_prediction import load_bi_layout

            if self.model is None:
                device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu')
                                      if self.device == 'auto' else self.device)
                self.device = device
                torch.set_num_threads(min(8, torch.get_num_threads()))
                self.model, _ = load_bi_layout(str(CONFIG), str(CHECKPOINT), device, True, strict_checkpoint=True)
            try:
                with Image.open(room.image) as source_image:
                    resampling = getattr(Image, 'Resampling', Image)
                    image = np.asarray(source_image.convert('RGB').resize((1024, 512), resampling.BICUBIC),
                                       dtype=np.float32) / 255.
                if image.shape != (512, 1024, 3):
                    return None, 'invalid_image_shape'
                with torch.inference_mode():
                    value = self.model(torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device))
                    values = value['new_depth'].detach().cpu().numpy().reshape(-1)
            except (OSError, RuntimeError, ValueError) as exc:
                print('prediction failed', '/'.join(room.key), repr(exc), flush=True)
                return None, 'inference_failed'
            if values.shape == (WIDTH,) and np.isfinite(values).all():
                scratch = path.with_suffix('.tmp')
                with scratch.open('wb') as stream:
                    np.save(stream, values, allow_pickle=False)
                scratch.replace(path)
            source = 'live_' + self.device.type
        if values.shape != (WIDTH,) or not np.isfinite(values).all():
            return None, 'invalid_depth'
        values = np.abs(np.asarray(values, dtype=float)) * room.camera_m
        if (values <= 0).any():
            return None, 'nonpositive_depth'
        self.sources[source] += 1
        return values, source


def compare_segments(a, b):
    u, v = a[1] - a[0], b[1] - b[0]
    norm = float(np.linalg.norm(u) * np.linalg.norm(v))
    return (100 * float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))),
            float(np.degrees(np.arccos(np.clip(abs(u @ v) / norm, 0, 1)))) if norm else None)


def portal_scores(details, pred, truth, masks, depths):
    """Keep B frozen and project the two GT aperture rays into each A layout."""
    from portallayout.evaluation.p2_oracle import mean_median

    for name, groups in GROUPS.items():
        mask = np.logical_or.reduce([masks[r] for r in groups]) if groups else np.zeros(len(pred), bool)
        radius = np.where(mask, truth, pred)
        u = (np.arange(len(pred)) + .5) / len(pred)
        measures = []
        for detail in details:
            segment = detail['portal']
            angles = (np.arctan2(-segment[:, 0], segment[:, 1]) / (2 * np.pi) + .5) % 1
            distance = np.interp(angles, u, radius, period=1.)
            # Transfer depth residual at fractional portal columns while respecting the exact GT aperture.
            gt_samples = np.interp(angles, u, truth, period=1.)
            direction = segment / np.linalg.norm(segment, axis=1)[:, None]
            target = segment + (distance - gt_samples)[:, None] * direction
            measures.append(compare_segments(target, detail['source_portal']))
        depths[name]['portal_center_cm'] = mean_median([m[0] for m in measures])[0]
        depths[name]['host_parallel_deg'] = mean_median([m[1] for m in measures if m[1] is not None])[0]


def evaluation_row(room, mode, sample_id, details, gt_details, grid_data, prediction,
                   status='ok', **metadata):
    grid, truth, edge = grid_data
    pred, prediction_source = prediction
    row = dict(house=room.uid[0], floor=room.uid[1], room=room.uid[-1], pano=room.pano,
               sample_id=sample_id, pose_mode=mode, status=status, depth_source=prediction_source,
               **metadata)
    if not details or not gt_details or status != 'ok':
        return row, None
    masks, area = coverage(details, edge, room.walls)
    gt_masks, gt_area = coverage(gt_details, edge, room.walls)
    union = masks['vis'] | gt_masks['vis']
    overlap = None if not union.any() else float((masks['vis'] & gt_masks['vis']).sum() / union.sum())
    row.update(area, vis_mask_iou_to_gt=overlap, gt_vis_column_pct=gt_area['vis_column_pct'])
    row['blocked_portal_columns'] = int(np.logical_or.reduce([d['blocked'] for d in details]).sum())
    row['portal_types'] = '+'.join(sorted({d['kind'] for d in details}))
    for kind in ('opening', 'door'):
        items = [d for d in details if d['kind'] == kind]
        row[kind + '_count'] = len(items)
        if items:
            _, type_area = coverage(items, edge, room.walls)
            row[kind + '_vis_column_pct'] = type_area['vis_column_pct']
    row['door_state'] = 'unknown' if row['door_count'] else 'not_applicable'
    row['portals'] = [dict(type=d['kind'], target_endpoints_m=d['portal'].tolist(),
                           source_endpoints_m=d['source_portal'].tolist(),
                           source_uid=list(d['source'].key)) for d in details]
    if pred is None:
        row['status'] = prediction_source
    else:
        eval_masks = {'all': np.ones(len(edge), bool),
                      **{name: gt_masks[name] for name in ('host', 'vis', 'other')}}
        scores = score_variants(pred, truth, grid, edge, room.walls, room.shape, room.raw, masks, eval_masks)
        portal_scores(details, pred, truth, masks, scores)
        base = scores['Baseline']
        if base['status'] != 'ok':
            row['status'] = 'invalid_baseline_polygon'
        for group, score in scores.items():
            for field in ('iou_pct', 'wall_distance_cm', 'all_radial_mean_cm', 'all_normal_mean_cm',
                          'host_normal_mean_cm', 'vis_normal_mean_cm', 'host_radial_mean_cm',
                          'vis_radial_mean_cm', 'portal_center_cm', 'host_parallel_deg'):
                old, new = base.get(field), score[field]
                score['gain_' + field] = None if old is None or new is None else (
                    new - old if field == 'iou_pct' else old - new)
            for field, value in score.items():
                row[group + '__' + field] = value
    return row, (room, pred, grid, truth, edge, masks, details)


def evaluate(pairs, poses, predictions, modes, universe_degree, num_vis):
    pool = defaultdict(list)
    for pair in pairs:
        for room in (pair.a, pair.b):
            pool[room.uid].append(pair)
    grids = {}
    grid = directions(WIDTH)
    for uid, connections in pool.items():
        pair = connections[0]
        room = pair.a if pair.a.uid == uid else pair.b
        r, e = first_hits(np.zeros(2), grid, room.walls)
        if not np.isfinite(r).all():
            raise ValueError('target camera ray failed to hit the room: ' + '/'.join(uid))
        grids[uid] = grid, r, e

    pair_rows, room_rows = [], []
    candidates = defaultdict(list)
    for index, (uid, connections) in enumerate(sorted(pool.items()), 1):
        room = connections[0].a if connections[0].a.uid == uid else connections[0].b
        links = []
        for pair in connections:
            reverse = pair.b.uid == uid
            a, b = (pair.b, pair.a) if reverse else (pair.a, pair.b)
            gt = gt_pose(a, b)
            status, pose, pose_id = poses.get(pair.uid, ('missing_pose_record', None, None))
            valid = len(pair.openings) == pair.expected_openings
            gt_details = regions(pair, reverse, gt, grids) if valid else []
            pred_details = regions(pair, reverse, np.linalg.inv(pose) if reverse else pose, grids) if (
                'pred' in modes and valid and pose is not None) else []
            links.append((gt_details, pred_details, status))

            for mode, details in (('gt', gt_details), ('pred', pred_details)):
                if mode not in modes:
                    continue
                state = 'incomplete_gt_opening_geometry' if not valid else ('ok' if mode == 'gt' else status)
                row, plot = evaluation_row(
                    room, mode, pair.uid + ('/B_from_A' if reverse else '/A_from_B'), details, gt_details,
                    grids[uid], predictions[uid], status=state, pair_id=pair.uid,
                    pose_cache_pair_id=pose_id, source_room=b.uid[-1], source_pano=b.pano,
                    pose_status=status, target_image=str(a.image), source_image=str(b.image))
                pair_rows.append(row)
                if plot and num_vis:
                    p = row['vis_column_pct']
                    bucket = 'zero' if p == 0 else 'weak' if p < 5 else 'strong' if p > 10 else 'medium'
                    if row['blocked_portal_columns']:
                        bucket += '_occlusion'
                    if row.get('host_columns') and plot[5]['host'][[0, -1]].all():
                        bucket += '_seam'
                    key = mode, bucket
                    rank = sha256(f'{SEED}:{row["sample_id"]}'.encode()).hexdigest()
                    candidates[key].append((rank, row, plot))
                    candidates[key].sort(key=lambda x: x[0])
                    del candidates[key][num_vis:]
        complete_gt = all(gt for gt, _, _ in links)
        complete_pred = all(pred and status == 'ok' for _, pred, status in links)
        gt_all = [d for group, _, _ in links for d in group]
        pred_all = [d for _, group, _ in links for d in group]
        for mode, details in (('gt', gt_all), ('pred', pred_all)):
            if mode in modes:
                status = 'ok' if complete_gt else 'incomplete_gt_neighbors'
                if mode == 'pred' and status == 'ok' and not complete_pred:
                    status = 'incomplete_pred_neighbors'
                row, _ = evaluation_row(
                    room, mode, '/'.join(uid), details, gt_all, grids[uid], predictions[uid],
                    status=status, eligible_neighbors=universe_degree[uid], sampled_neighbors=len(links),
                    valid_pred_neighbors=sum(s == 'ok' for _, _, s in links),
                    partial_sample=len(links) != universe_degree[uid],
                    neighbor_pose_status=dict(Counter(s for _, _, s in links)))
                room_rows.append(row)
        if index % 100 == 0 or index == len(pool):
            print(f'评测目标房间 {index}/{len(pool)}', flush=True)
    return pair_rows, room_rows, candidates


def audit(out, partition, depths, poses):
    text = f"""# ZInD val 坐标审计

1. 整房 GT 取 merger/<floor>/<complete_room>/<partial_room>/<pano>/layout_complete 的
   vertices 和 internal。单房参考另用 layout_raw。预测取 extended_first 下的围合分支
   new_depth，单位为相机高度。标签深度由相机射线首次命中墙边获得。
2. W={WIDTH} 原生 token。u=(k+0.5)/W，θ=2π(u−0.5)。Bi x/z 为 (r sinθ, r cosθ)，
   ZInD x/y 为 (−r sinθ, r cosθ)。θ 在常规 XY 图上逆时针，零度指 +Y，接缝位于 −Y。
   官方图像端点网格另按像素宽度减一计算。
3. 楼层变换 p_floor=sR·p_local+t，GT 变换 T_B→A=G_A⁻¹G_B。
   local 单位乘本方 s 和 scale_meters_per_coordinate 得米。预测 M2 变换为
   H_A·T_B→A·H_B⁻¹，H_i=diag(实际相机高度米, 实际相机高度米, 1)，保留相似尺度。
4. doors/openings 每三条是两个水平局部端点和相对相机的垂直高度区间。通过楼层坐标配对，
   各侧端点最多投影 2 cm 至本方墙面。射线接触容差 1 μm，遮挡包含 GT 内部墙体轮廓。
5. 全房 IoU 为 Shapely 交并面积比，无洞 GT 使用仓库 calc_IoU_2D。
   正径向轮廓使用无后处理评测的 abs(depth)。双向墙误差沿用 floor_metrics 的
   2 cm 取样、2 m 截断和长度权重。法向误差按每列 GT 墙的法向投影。

- 划分 SHA256 {digest(partition)}。
- 邻接规则 SHA256 {digest(RELATION_CONFIG)}。
- 单房深度契约 {json.dumps(depths, ensure_ascii=False)}。
- 预测位姿契约 {json.dumps(poses, ensure_ascii=False)}。
- 几何正样本为标注开口和相邻房间通过匹配约束的对。代表视图按 primary 和稳定 ID 选定。
- 预测位姿共同集要求正确开口身份和有效位姿。各组在固定 GT 可见区评估局部误差。
- 门洞辅助指标在 GT 孔口角度上将 A 的径向残差转移到 GT 端点，与变换后的 B 侧 GT 孔口比较。
  墙方向辅助指标取该端点线段与 B 侧孔口的无向夹角。
- 门楣、开闭状态和家具不在平面模型内。
"""
    (out / 'coordinate_audit.md').write_text(text)
    print(text, flush=True)


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=('val',), default='val')
    ap.add_argument('--max-pairs', type=int)
    ap.add_argument('--portal-vis-mode', choices=('strict_order', 'mid_portal', 'depenetrated', 'all'),
                    default='strict_order')
    ap.add_argument('--penetration-tol', type=float, default=.30)
    ap.add_argument('--min-wall-thickness', type=float, default=.15)
    ap.add_argument('--strict-reference', type=Path,
                    default=ROOT / 'experiments/p2_oracle_upper_bound/full_20261126_152202_473218')
    ap.add_argument('--pose-mode', choices=('gt', 'pred', 'both'), default='both')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'experiments/p2_oracle_upper_bound')
    ap.add_argument('--num-vis', type=int, default=20)
    ap.add_argument('--zind-root', type=Path, default=ZIND)
    ap.add_argument('--depth-cache', type=Path, default=CACHE)
    ap.add_argument('--pose-cache', type=Path, default=POSE / 'per_pair.jsonl')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args(argv)
    if (args.max_pairs is not None and args.max_pairs <= 0) or args.num_vis < 0:
        ap.error('expected positive --max-pairs and nonnegative --num-vis')
    if any(not np.isfinite(v) or v < 0 for v in (args.penetration_tol, args.min_wall_thickness)):
        ap.error('expected finite nonnegative penetration tolerance and wall thickness')
    if args.portal_vis_mode != 'strict_order' and args.pose_mode == 'gt':
        ap.error('robust portal visibility modes require Pred Pose')
    return args


def create_run(base, smoke):
    from datetime import datetime, timedelta, timezone
    base.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    path = base / (('smoke_' if smoke else 'full_') + now)
    path.mkdir()
    return path


def main(argv=None):
    from portallayout.evaluation import p2_oracle_report as report

    start = perf_counter()
    args = cli(argv)
    if args.portal_vis_mode != 'strict_order':
        from tools.p2_pose_fix_comparison import run

        return run(args, sys.modules[__name__])
    root = (args.zind_root / 'data').resolve()
    partition_path = args.zind_root / 'zind_partition.json'
    partition = read(partition_path)
    houses = sorted(set(partition['val']))
    if len(houses) != len(partition['val']) or set(houses) & (set(partition['train']) | set(partition['test'])):
        raise ValueError('non-disjoint val split')
    out = create_run(args.output_dir, args.max_pairs is not None)
    print('产物目录', out, flush=True)
    pairs, issues, annotations, exclusions = inventory(root, houses, read(RELATION_CONFIG))
    degree = Counter(r.uid for pair in pairs for r in (pair.a, pair.b))
    if not pairs:
        raise ValueError('no positive room pairs in val')
    selected = pairs
    if args.max_pairs is not None:
        selected = sorted(pairs, key=lambda p: sha256(f'{SEED}:{p.uid}'.encode()).digest())[:args.max_pairs]
    modes = ('gt', 'pred') if args.pose_mode == 'both' else (args.pose_mode,)
    poses, pose_contract = pose_index(args.pose_cache, selected) if 'pred' in modes else ({}, {})
    depths = Depths(args.depth_cache, args.output_dir / 'single_room_depth_cache', root, args.device)
    audit(out, partition_path, depths.contract, pose_contract)
    write(out / 'manifest.json', {
        'split': 'val', 'val_houses': houses, 'annotation_sha256': annotations,
        'geometry_positive_pairs': [{'id': p.uid, 'a': p.a.key, 'b': p.b.key,
                                     'opening_types': [i[0] for i in p.openings],
                                     'expected_openings': p.expected_openings} for p in pairs],
        'selected_pairs': [p.uid for p in selected], 'excluded': exclusions,
        'issues': dict(issues), 'branch_contract': depths.contract, 'pose_contract': pose_contract,
        'test_data_accessed': False,
        'code_sha256': {name: digest(ROOT / name) for name in
                        ('tools/eval_p2_oracle_upper_bound.py', 'portallayout/evaluation/p2_oracle.py',
                         'portallayout/evaluation/p2_oracle_report.py',
                         'portallayout/datasets/zind_observable_pairs.py')}})
    rooms = {r.uid: r for pair in selected for r in (pair.a, pair.b)}
    predictions = {}
    missing = []
    for uid, room in sorted(rooms.items()):
        relative = room.image.relative_to(root).as_posix()
        if relative not in depths.from_cache:
            missing.append(uid)
        else:
            predictions[uid] = depths.obtain(room)
    print(f'单房深度缓存命中 {len(predictions)}/{len(rooms)}；待推理或读取本实验缓存 {len(missing)}', flush=True)
    for index, uid in enumerate(missing, 1):
        predictions[uid] = depths.obtain(rooms[uid])
        if index == 1 or index % 10 == 0 or index == len(missing):
            print(f'补齐进度 {index}/{len(missing)}，来源 {dict(depths.sources)}', flush=True)
    pair_rows, room_rows, plots = evaluate(selected, poses, predictions, modes, degree, args.num_vis)
    report.write_csv(out / 'per_pair_metrics.csv', pair_rows)
    report.write_csv(out / 'per_room_union_metrics.csv', room_rows)
    images = report.render(out / 'vis_sanity', report.select_plots(plots, args.num_vis))
    tables = {'有向房间对': pair_rows, '房间级并集': room_rows}
    comparisons = {k: report.pose_comparison(rs) for k, rs in tables.items()}
    summaries = {k: {mode: report.summary([r for r in rs if r['pose_mode'] == mode])
                     for mode in modes} for k, rs in tables.items()}
    room_gt = summaries['房间级并集'].get('gt')
    decision = (report.decision(room_gt, comparisons['房间级并集'], args.max_pairs is not None)
                if room_gt is not None else {'route': '该运行仅评测 Pred。', 'pose': '需要 GT 共同集。'})
    result = {
        'run': {'split': 'val', 'val_houses': len(houses), 'positive_pairs': len(pairs),
                'evaluated_pairs': len(selected), 'depth_sources': dict(depths.sources),
                'depth_failures': dict(Counter(v[1] for v in predictions.values() if v[0] is None)),
                'inventory_counts': dict(issues), 'elapsed_seconds': perf_counter() - start,
                'geometry_only_oracle': True, 'smoke': args.max_pairs is not None},
        'results': summaries, 'pose_comparison': comparisons, 'decision': decision, 'vis_sanity': images}
    write(out / 'summary.json', result)
    (out / 'summary.md').write_text(report.markdown(result))
    for label, stats in summaries.items():
        for mode, item in stats.items():
            print(label, mode, 'n=', item['geometry_n'], 'Vis median %',
                  report.fmt(item['coverage']['vis_column_pct']['median']),
                  'mean ΔIoU pp', {g: report.fmt(item['variants'][g]['iou_gain']['mean'])
                                  for g in GROUPS}, flush=True)
    print(f'耗时 {result["run"]["elapsed_seconds"]:.1f} 秒，报告 {out / "summary.md"}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
