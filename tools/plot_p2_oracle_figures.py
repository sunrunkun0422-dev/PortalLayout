#!/usr/bin/env python3
"""Render checked ZInD P2 Oracle figures from the frozen evaluation artifacts."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from os.path import relpath
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as PlotPolygon
from matplotlib.text import Text
import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from portallayout.evaluation.p2_oracle import coverage, directions, first_hits, merged_intervals
from portallayout.evaluation.p2_oracle_report import paired_ci
from tools import eval_p2_oracle_upper_bound as oracle
from tools.p2_pose_fix_comparison import DEPEN, GAIN, GT, MID, STRICT

BASE = ROOT / 'experiments/p2_oracle_upper_bound'
BLUE, GREEN, TEAL, VIOLET = '#2563EB', '#10B981', '#0891B2', '#7C3AED'
ORANGE, DARK, GRAY, RED = '#F97316', '#1F2937', '#9CA3AF', '#C14444'
WHITE, PALE_BLUE, LINE = '#FFFFFF', '#B3D5F5', '#CBD5E1'
HOST = 'Oracle-HostWall'
ADJ = 'Oracle-Host+AdjCorners'
GROUPS = (HOST, 'Oracle-PortalVis', 'Oracle-Host+PortalVis', ADJ)
COLORS = (BLUE, GREEN, TEAL, VIOLET)
COVERAGE = ('vis_column_pct', 'vis_perimeter_pct')
MODES = (GT, STRICT, MID, DEPEN)
POSE_COLORS = {STRICT: DARK, MID: TEAL, DEPEN: VIOLET, GT: BLUE}
POSE_LABELS = {STRICT: ('预测 · 严格判定', 'Pred · Strict'), MID: ('预测 · 中面容差', 'Pred · Mid-portal'),
               DEPEN: ('预测 · 法向解穿模', 'Pred · Depenetrated'), GT: ('GT 位姿参考', 'GT pose reference')}
DPI = 300


def open_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(value, expected, label):
    check(np.allclose(value, expected, rtol=0, atol=1e-8), f'{label}: {value} vs {expected}')


def section_rows(path, title):
    body = path.read_text(encoding='utf-8')
    section = re.search(r'^## ' + re.escape(title) + r'\s*\n(.*?)(?=^## |\Z)', body, re.M | re.S)
    check(section is not None, f'{path}: section {title!r} missing')
    result = {}
    for line in section[1].splitlines():
        if line.startswith('|'):
            fields = [value.strip() for value in line.strip('|').split('|')]
            result.setdefault(fields[0], fields[1:])
    return result


def require_ids(rows, label):
    ids = {r['sample_id'] for r in rows}
    check(len(ids) == len(rows) and None not in ids and '' not in ids, f'duplicate or missing ID in {label}')
    return ids


def gain(rows, group):
    result = []
    key = group + '__gain_iou_pct'
    for row in rows:
        value = float(row[group + '__iou_pct']) - float(row['Baseline__iou_pct'])
        same(value, float(row[key]), f'{row["sample_id"]}/{group}')
        result.append({'house': row['house'], 'gain': value})
    return paired_ci(result, 'gain')


def check_gain(actual, expected, markdown, label):
    same(actual['mean'], expected['mean'], label)
    same(actual['ci95'], expected['ci95'], label + ' CI')
    check(actual['n'] == expected['n'], f'{label}: different n')
    displayed = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?', markdown)]
    same([float(f'{v:.3f}') for v in [actual['mean'], *actual['ci95']]], displayed, label + ' Markdown')


def full_data(folder):
    summary = oracle.read(folder / 'summary.json')
    manifest = oracle.read(folder / 'manifest.json')
    run = summary['run']
    check(run['split'] == manifest['split'] == 'val' and not run['smoke'], 'expected frozen full val run')
    rows = [r for r in open_rows(folder / 'per_room_union_metrics.csv') if r['pose_mode'] == 'gt'
            and r['status'] == 'ok' and r['partial_sample'] == 'False'
            and r['eligible_neighbors'] == r['sampled_neighbors']]
    require_ids(rows, 'full GT rooms')
    pairs = [r for r in open_rows(folder / 'per_pair_metrics.csv')
             if r['pose_mode'] == 'gt' and r['status'] == 'ok']
    require_ids(pairs, 'full GT directions')
    counts = (len(manifest['val_houses']), len({r['pair_id'] for r in pairs}), len(pairs), len(rows))
    detail = summary['results']['房间级并集']['gt']
    check(counts == (run['val_houses'], run['positive_pairs'],
                     summary['results']['有向房间对']['gt']['geometry_n'], detail['geometry_n']),
          f'full data count mismatch {counts}')
    check(counts[1] == len(manifest['geometry_positive_pairs']), 'frozen positive count mismatch')
    md = section_rows(folder / 'summary.md', '房间级并集 · GT')
    columns = []
    for key in COVERAGE:
        values = np.asarray([float(r[key]) for r in rows])
        check(np.isfinite(values).all() and ((0 <= values) & (values <= 100)).all(), key)
        median = float(np.median(values))
        same(median, detail['coverage'][key]['median'], key)
        same(float(f'{median:.3f}'), float(md[key][2]), key + ' Markdown')
        check(len(values) == detail['coverage'][key]['n'] == int(md[key][0]), key + ' count')
        columns.append(values)
    stats = []
    for group in GROUPS:
        actual = gain(rows, group)
        check_gain(actual, detail['variants'][group]['iou_gain'], md[group][2], group)
        stats.append(actual)
    print('CSV = JSON = Markdown · coverage medians', *(f'{np.median(v):.2f}%' for v in columns),
          '· gains', *(f'{s["mean"]:+.2f} pp' for s in stats), flush=True)
    return rows, manifest, counts, columns, stats


def pose_directory(args):
    if args.pose_fix_dir:
        return args.pose_fix_dir.resolve()
    required = ('pred_pose_fix_summary.json', 'pred_pose_fix_comparison.md', 'per_room_union_metrics.csv')
    if args.figure_set != 'validation':
        required += ('per_pair_metrics.csv', 'pred_pose_failure_per_pair.csv')
    for folder in sorted(args.full_dir.parent.glob('pred_pose_fix_*'), reverse=True):
        if not all((folder / file).is_file() for file in required):
            continue
        summary = oracle.read(folder / required[0])
        compatible = summary['provenance']['reference_room_sha256'] == oracle.digest(
            args.full_dir / 'per_room_union_metrics.csv')
        if compatible and not summary['smoke'] and set(MODES) <= summary['groups']['all'].keys():
            return folder
    return None


def aligned_rooms(rows):
    """Pair by room identity. Legacy robust rows leave partial_sample blank."""
    result = {}
    for mode in MODES:
        mode_rows = [r for r in rows if r['comparison'] == mode]
        ids = require_ids(mode_rows, mode)
        check(ids and all(r['status'] == 'ok' and r['eligible_neighbors'] and r['partial_sample'] in ('', 'False')
                          and r['eligible_neighbors'] == r['sampled_neighbors'] for r in mode_rows),
              f'{mode}: missing or incomplete common rooms')
        result[mode] = sorted(mode_rows, key=lambda r: r['sample_id'])
    reference = result[GT]
    for mode, group in result.items():
        check([r['sample_id'] for r in group] == [r['sample_id'] for r in reference],
              f'{mode}: common room IDs differ')
        for r, gt in zip(group, reference):
            label = f"{mode}/{r['sample_id']}"
            check(r['house'] == gt['house'] and r['columns'] == gt['columns'],
                  f'{label}: house or panorama width differs')
            same(float(r['Baseline__iou_pct']), float(gt['Baseline__iou_pct']), label + ' baseline')
            same(float(r['gt_vis_column_pct']), float(gt['vis_column_pct']), label + ' GT visibility')
    return result


def read_pose_rooms(folder, full_dir):
    summary = oracle.read(folder / 'pred_pose_fix_summary.json')
    check(not summary['smoke'], 'pose-fix directory contains only a smoke run')
    check(summary['provenance']['reference_room_sha256'] == oracle.digest(full_dir / 'per_room_union_metrics.csv'),
          'pose-fix rooms do not match full results')
    room_groups = aligned_rooms(open_rows(folder / 'per_room_union_metrics.csv'))
    frozen = [r for r in open_rows(full_dir / 'per_room_union_metrics.csv')
              if r['pose_mode'] == 'pred' and r['status'] == 'ok']
    check(require_ids(frozen, 'frozen Pred rooms') == {r['sample_id'] for r in room_groups[STRICT]},
          'room IDs differ from the frozen Pred cohort')
    for r, old in zip(room_groups[STRICT], sorted(frozen, key=lambda x: x['sample_id'])):
        for field in ('Baseline__iou_pct', GAIN, 'vis_columns', 'gt_vis_column_pct', 'vis_mask_iou_to_gt'):
            label = f"strict parity: {r['sample_id']}/{field}"
            check(bool(r[field]) == bool(old[field]), label)
            if old[field]:
                same(float(r[field]), float(old[field]), label)
    md = section_rows(folder / 'pred_pose_fix_comparison.md', 'all')
    for mode, rows in room_groups.items():
        expected = summary['groups']['all'][mode]['rooms']
        check(len(rows) == expected['n'] == int(md[mode][1]), f'{mode}: room count mismatch')
        count = sum(int(r['vis_columns']) > 0 for r in rows)
        check(count == expected['nonempty'] == int(md[mode][2].split('/')[1]), f'{mode}: visible rooms')
        check(all(r['portal_types'] == 'door' for r in rows), f'{mode}: expected door-only comparison')
        check_gain(gain(rows, GROUPS[1]), expected['portal_iou_gain'], md[mode][4], mode + ' portal gain')
    return room_groups, summary, md


def pose_data(folder, full_dir, room_groups, summary, md):
    check(summary['provenance']['reference_pair_sha256'] == oracle.digest(full_dir / 'per_pair_metrics.csv'),
          'pose-fix directed pairs do not match full results')
    pairs = open_rows(folder / 'per_pair_metrics.csv')
    failures = open_rows(folder / 'pred_pose_failure_per_pair.csv')
    double = [r for r in failures if r['delta_d_max_m']]
    severe = sum(float(r['delta_d_max_m']) < -.30 for r in double)
    check(len(double) == summary['diagnosis']['double_hit_n']
          and severe == summary['diagnosis']['bins']['heavy_penetration'], 'pose failure count mismatch')
    stats, counts, hosts = [], [], []
    room_n = len(room_groups[GT])
    pair_ids = require_ids(failures, 'pose diagnosis')
    for mode in MODES:
        q = room_groups[mode]
        p = [r for r in pairs if r['comparison'] == mode and r['status'] == 'ok']
        check(require_ids(p, mode + ' directions') == pair_ids, f'{mode}: directed cohorts differ')
        expected = summary['groups']['all'][mode]
        check(len(p) == expected['directed']['n'] == int(md[mode][0]), f'{mode}: directed count mismatch')
        check(all(r['portal_types'] == 'door' for r in p), f'{mode}: expected door-only directions')
        combined = gain(q, GROUPS[2])
        check_gain(combined, expected['rooms']['combined_iou_gain'], md[mode][5], f'{mode}/{GROUPS[2]}')
        stats.append([expected['rooms']['portal_iou_gain'], combined])
        hosts.append(gain(q, HOST)['mean'])
        n = sum(int(r['vis_columns']) > 0 for r in p)
        check(n == expected['directed']['nonempty'] == int(md[mode][2].split('/')[0]), f'{mode}: visible count')
        counts.append(n)
    same(hosts, [hosts[0]] * len(hosts), 'host-only gain across pose modes')
    print('Pred Pose · paired rooms/directions', room_n, len(pair_ids), '· nonempty', counts,
          '· severe penetration', f'{severe}/{len(double)}', flush=True)
    return stats, counts, room_n, len(pair_ids), severe, len(double), hosts[0]


def house_ci(houses, values):
    return paired_ci([{'house': h, 'value': float(v)} for h, v in zip(houses, values)], 'value')


@dataclass
class AttainmentCurve:
    thresholds: np.ndarray
    counts: np.ndarray
    denominator: int
    ci95: np.ndarray

    @property
    def percent(self):
        return self.counts * 100.0 / self.denominator

    def count_at(self, threshold):
        i = self.thresholds.searchsorted(threshold)
        check(i < len(self.thresholds) and self.thresholds[i] == threshold,
              f'{threshold} is not an exported threshold')
        return int(self.counts[i])


def empirical_curve(values, houses, landmarks):
    """Inclusive thresholds. At the origin show the right-hand limit, P(value > 0)."""
    values = np.asarray(values, dtype=float)
    check(len(values) == len(houses) and len(values) > 0 and np.isfinite(values).all(),
          'expected one finite observation per room in the curve denominator')
    thresholds = np.unique(np.r_[0., landmarks, values[values > 0]])
    counts, intervals = [], []
    for threshold in thresholds:
        reached = values > 0 if threshold == 0 else values >= threshold
        count = int(reached.sum())
        # Nested thresholds with the same count select exactly the same rooms.
        if not counts or count != counts[-1]:
            interval = house_ci(houses, reached * 100)['ci95']
        counts.append(count)
        intervals.append(interval if interval is not None else (np.nan, np.nan))
    return AttainmentCurve(thresholds, np.array(counts), len(values), np.array(intervals))


def mask_overlap(row, gt_visible):
    pred_visible = int(row['vis_columns']) > 0
    raw = row['vis_mask_iou_to_gt']
    check(bool(raw) == (gt_visible or pred_visible), f"{row['sample_id']}: mask IoU/union disagree")
    if not raw:
        return np.nan
    value = float(raw)
    check(0 <= value <= 1 and ((gt_visible and pred_visible) or value == 0),
          f"{row['sample_id']}: invalid mask IoU {value}")
    return value


@dataclass
class ValidationResults:
    masks: dict
    gains: dict
    means: dict
    baseline: float
    changes: dict
    portal_types: Counter


def validation_results(groups, summary):
    reference = groups[GT]
    houses = np.array([r['house'] for r in reference])
    baseline = np.array([float(r['Baseline__iou_pct']) for r in reference])
    visible = np.array([int(r['vis_columns']) > 0 for r in reference])
    check(visible.any(), 'no rooms with a GT-visible portal')
    masks, overlaps, gains, means = {}, {}, {}, {}
    for mode, rows in groups.items():
        overlap = np.array([mask_overlap(r, gt) for r, gt in zip(rows, visible)])
        overlaps[mode] = overlap[visible]
        masks[mode] = empirical_curve(overlaps[mode], houses[visible], [.25, .5, .75, 1.])
        gains[mode] = np.array([float(r[GROUPS[1] + '__iou_pct']) for r in rows]) - baseline
        means[mode] = house_ci(houses, gains[mode])
        expected = summary['groups']['all'][mode]['rooms']['portal_iou_gain']
        same(means[mode]['mean'], expected['mean'], mode + ' baseline difference')
        same(means[mode]['ci95'], expected['ci95'], mode + ' house bootstrap')
    same(overlaps[GT], np.ones(visible.sum()), 'GT mask self-overlap')

    changes = {}
    for before in (STRICT, MID):
        delta = gains[DEPEN] - gains[before]
        improvement = house_ci(houses, delta)
        expected = (summary['groups']['all'][DEPEN]['vs_pred_strict'] if before == STRICT
                    else summary['depenetrated_vs_mid'])[GAIN]
        same(improvement['mean'], expected['mean'], before + ' paired change')
        same(improvement['ci95'], expected['ci95'], before + ' paired change CI')
        # Bootstrap the paired change in room attainment at the same mask threshold.
        reach_delta = (overlaps[DEPEN] >= .5).astype(int) - (overlaps[before] >= .5).astype(int)
        changes[before] = dict(gain=improvement, mask=house_ci(houses[visible], 100 * reach_delta),
                               wins=int(sum(delta > 0)), ties=int(sum(delta == 0)), losses=int(sum(delta < 0)))

    max_gain = max(np.max(values) for values in gains.values())
    tail_end = max(2., 5. * (np.floor(max_gain / 5.) + 1))
    curves = {m: empirical_curve(values, houses, [.25, .5, 1., 2., tail_end])
              for m, values in gains.items()}
    return ValidationResults(masks, curves, means, float(baseline.mean()), changes,
                             Counter(r['portal_types'] for r in reference))


def case_data(args, rows, manifest):
    median = np.median([float(r[COVERAGE[0]]) for r in rows])
    eligible = [r for r in rows if 14 <= float(r[COVERAGE[0]]) <= 22
                and min(float(r[g + '__gain_iou_pct']) for g in GROUPS[2:]) >= 1]
    if args.case_id:
        eligible = [r for r in rows if r['sample_id'] == args.case_id]
    check(bool(eligible), f'no eligible figure case for {args.case_id or "automatic selection"}')
    root = (args.zind_root / 'data').resolve()
    config = oracle.read(oracle.RELATION_CONFIG)
    candidates = []
    house_cache = {}
    for row in eligible:
        uid = tuple(row['sample_id'].split('/'))
        house = uid[0]
        if house not in house_cache:
            pairs, _, provenance, _ = oracle.inventory(root, [house], config)
            check(provenance.get(house) == manifest['annotation_sha256'].get(house),
                  f'{house}: case annotation differs from freeze')
            house_cache[house] = pairs
        links = [p for p in house_cache[house] if uid in (p.a.uid, p.b.uid)]
        check(len(links) == int(row['eligible_neighbors']) and links, f'{uid}: changed neighbourhood')
        p = links[0]
        room = p.a if p.a.uid == uid else p.b
        check(room.pano == row['pano'], f'{uid}: changed target camera')
        x0, y0, x1, y1 = room.shape.bounds
        from shapely.geometry import Point
        extents = (x1 - x0, y1 - y0)
        distance = max(room.shape.distance(Point(oracle.gt_pose(
            room, p.a if p.b.uid == uid else p.b)[:2, 2])) for p in links)
        compact = min(extents) >= .65 * max(extents) and distance <= .65 * max(extents)
        rank = (len(links) != 1, sum(len(p.openings) for p in links) != 1,
                bool(room.shape.interiors), room.walls.exterior_count, not compact,
                abs(float(row[COVERAGE[0]]) - median), row['sample_id'])
        candidates.append((rank, room, links, row))
    _, room, links, row = min(candidates, key=lambda c: c[0])
    store = oracle.Depths(args.depth_cache, args.full_dir.parent / 'single_room_depth_cache',
                          root, 'cpu', read_only=True)
    check(store.contract == manifest['branch_contract'], 'selected room depth does not match freeze')
    depth, _ = store.obtain(room)
    check(depth is not None, 'selected room is missing its frozen depth')
    grid = directions(oracle.WIDTH)
    radii, edges = first_hits(np.zeros(2), grid, room.walls)
    details = []
    for pair in links:
        reverse = pair.b.uid == room.uid
        source = pair.a if reverse else pair.b
        details.extend(oracle.regions(pair, reverse, oracle.gt_pose(room, source),
                                      {room.uid: (grid, radii, edges)}))
    _, area = coverage(details, edges, room.walls)
    for field in ('vis_column_pct', 'vis_perimeter_pct', 'host_columns', 'combined_columns'):
        same(area[field], float(row[field]), f'BEV {field}')
    prediction = depth[:, None] * grid
    from shapely.geometry import Polygon
    shape = Polygon(prediction)
    same(100 * shape.intersection(room.shape).area / shape.union(room.shape).area,
         float(row['Baseline__iou_pct']), 'BEV baseline')
    print('BEV case', row['sample_id'], '· GT mask and baseline verified', flush=True)
    return room, prediction, details, row


def tr(lang, zh, en):
    return zh if lang == 'zh' else en


def style(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(LINE)
    ax.tick_params(axis='both', length=0, pad=6, labelcolor=DARK, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRAY, linewidth=.65, alpha=.25)


def heading(ax, marker, title):
    ax.set_title(f'({marker})  {title}' if marker else title, loc='left', fontweight='bold', pad=15)


def bevel_segment(ax, segment, color, linewidth, zorder=4, **kwargs):
    ax.plot(*np.asarray(segment).T, color=color, lw=linewidth, zorder=zorder,
            solid_capstyle='round', **kwargs)


def bev(ax, data, lang, marker=''):
    room, pred, details, row = data
    heading(ax, marker, tr(lang, '门洞观测几何', 'Portal observation geometry'))
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    walls = room.walls
    coords = np.vstack((walls.starts, pred, [d['camera'] for d in details]))
    extent = max(np.ptp(coords, axis=0))
    pad = .12 * extent
    lo, hi = coords.min(axis=0) - pad, coords.max(axis=0) + pad
    hi[1] += .31 * extent
    box = ax.get_position(original=True)
    fw, fh = ax.figure.get_size_inches()
    ratio = box.width * fw / (box.height * fh)
    limits = hi - lo
    extra = np.maximum([limits[1] * ratio, limits[0] / ratio] - limits, 0.) / 2
    ax.set_xlim(lo[0] - extra[0], hi[0] + extra[0])
    ax.set_ylim(lo[1] - extra[1], hi[1] + extra[1])
    # Clip the illustrated cone to the target footprint; wall highlighting shows actual visibility.
    from shapely.geometry import Polygon
    for d in details:
        source = d['camera']
        aperture = d['portal']
        rays = aperture - source
        if np.min(np.linalg.norm(rays, axis=1)) > 0:
            far = source + rays / np.linalg.norm(rays, axis=1)[:, None] * (8 * extent)
            wedge = Polygon(np.vstack((source, far))).intersection(room.shape)
            shapes = getattr(wedge, 'geoms', (wedge,))
            for shape in shapes:
                if shape.geom_type == 'Polygon' and not shape.is_empty:
                    ax.add_patch(PlotPolygon(np.asarray(shape.exterior.coords), facecolor=PALE_BLUE,
                                              alpha=.15, edgecolor='none', zorder=0))
            for end in aperture:
                bevel_segment(ax, [source, end], '#82AED9', 1, zorder=1, linestyle='--')
    bevel_segment(ax, np.vstack([pred, pred[0]]), GRAY, 1.5, zorder=4, linestyle=(0, (4, 3)))
    host = set().union(*(d['host'] for d in details))
    adjacent = {(edge + offset) % walls.exterior_count for edge in host for offset in (-1, 1)} - host
    spans = defaultdict(list)
    for d in details:
        for edge, values in d['intervals'].items():
            if edge not in host:
                spans[edge] += values
    for edge, (a, b) in enumerate(zip(walls.starts, walls.ends)):
        bevel_segment(ax, [a, b], DARK, 1.7, zorder=2)
        if edge in host:
            bevel_segment(ax, [a, b], BLUE, 4, zorder=3)
        if edge in adjacent:
            bevel_segment(ax, [a, b], VIOLET, 3, zorder=3)
        delta = b - a
        if edge in spans:
            if edge in adjacent:
                # Offset adjacent-wall marks so green and purple remain visible on shared edges.
                normal = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
                outward = normal if room.shape.exterior.is_ccw else -normal
                bevel_segment(ax, [a + .025 * extent * outward, b + .025 * extent * outward],
                               VIOLET, 2.3, zorder=3)
            for start, stop in merged_intervals(spans[edge]):
                bevel_segment(ax, [a + start * delta, a + stop * delta], GREEN, 4, zorder=5)
    ax.scatter(0, 0, color=DARK, s=20, zorder=6)
    ax.annotate('A', (0, 0), xytext=(5, 4), textcoords='offset points', fontsize=9, color=DARK)
    unique_cameras = list(dict.fromkeys(tuple(d['camera']) for d in details))
    for index, source in enumerate(unique_cameras, 1):
        ax.scatter(*source, c=RED, s=29, edgecolor=WHITE, linewidth=.55, zorder=8)
        ax.annotate('B' if len(unique_cameras) == 1 else f'B{index}', source, xytext=(5, 4),
                    textcoords='offset points', fontsize=9, color=RED)
    for d in details:
        bevel_segment(ax, d['portal'], ORANGE, 4.6, zorder=7)
    scale = 1.0 if extent >= 1.8 else .5
    y = lo[1] + .025 * extent
    x = lo[0] + .05 * extent
    bevel_segment(ax, [[x, y], [x + scale, y]], DARK, 2, zorder=8)
    ax.annotate(f'{scale:g} m', (x + scale/2, y), xytext=(0, 5),
                textcoords='offset points', ha='center', fontsize=8, color=DARK)

    base = float(row['Baseline__iou_pct'])
    vis = float(row[COVERAGE[0]])
    gains = [float(row[g + '__gain_iou_pct']) for g in GROUPS[2:]]
    text = (tr(lang, '基线 IoU', 'Baseline IoU') + f'  {base:.2f}%   ' +
            tr(lang, '可见列', 'Visible columns') + f'  {vis:.2f}%\n' +
            tr(lang, '宿主 + 可见', 'Host + visible') + f'  {gains[0]:+.2f} pp   ' +
            tr(lang, '宿主 + 邻墙', 'Host + adjacent') + f'  {gains[1]:+.2f} pp')
    ax.text(.5, .99, text, transform=ax.transAxes, color=DARK, fontsize=9, ha='center', va='top',
            multialignment='center', linespacing=1.5,
            bbox=dict(boxstyle='round,pad=.45', fc='#F8FAFC', ec='#E2E8F0', lw=.65))
    labels = [tr(lang, '房间真值', 'Room GT'), tr(lang, '单房预测', 'Single-view'),
              tr(lang, '宿主墙', 'Host wall'), tr(lang, '可见墙', 'Visible wall'),
              tr(lang, '相邻墙', 'Adjacent wall'), tr(lang, '共享孔口', 'Shared portal')]
    handles = [Line2D([0], [0], color=c, lw=2.4, ls='--' if i == 1 else '-')
               for i, c in enumerate((DARK, GRAY, BLUE, GREEN, VIOLET, ORANGE))]
    ax.legend(handles, labels, ncol=3, frameon=False, loc='upper center',
              bbox_to_anchor=(.5, -.025), fontsize=9, borderaxespad=0, columnspacing=1.1)


def distribution_plot(ax, values, lang, marker=''):
    style(ax)
    heading(ax, marker, tr(lang, '门洞可见区覆盖', 'Portal-visible coverage'))
    cutoff, width = 60, 5
    bins = np.arange(0, cutoff + width, width)
    labels = (tr(lang, '全景列', 'Panorama columns'), tr(lang, '墙体周长', 'Wall perimeter'))
    summaries = []
    for index, (arr, name, color) in enumerate(zip(values, labels, (BLUE, GREEN))):
        hist, _ = np.histogram(arr, bins)
        ax.bar(bins[:-1], 100 * hist / len(arr), width=width, align='edge',
               color=color, alpha=.16, linewidth=.7, edgecolor=color, zorder=2)
        positive = arr[arr > 0]
        if len(positive) > 1 and np.ptp(positive) > 0:
            x = np.linspace(0, cutoff, 420)
            smooth = gaussian_kde(positive)
            y = smooth(x) + smooth(-x) + smooth(200 - x)
            ax.plot(x, y * 100 * width * len(positive) / len(arr), color=color, lw=1.8, zorder=3)
        median = np.median(arr)
        ax.axvline(median, color=color, linestyle=(0, (4, 3)), lw=1.25, alpha=.9, zorder=4)
        ax.annotate(f'{median:.2f}%', xy=(median, .88 - .125 * index), xycoords=('data', 'axes fraction'),
                    xytext=(5 if index == 0 else -5, 0), textcoords='offset points',
                    color=color, ha='left' if index == 0 else 'right', va='center',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=.20', fc=WHITE, ec='none', alpha=.9))
        summaries.append((100 * np.mean(arr == 0), 100 * np.mean(arr > cutoff)))
    ax.set(xlim=(0, cutoff), xticks=np.arange(0, cutoff + 1, 10),
           xlabel=tr(lang, '可见区占比（%）', 'Visible fraction (%)'),
           ylabel=tr(lang, '目标房间占比 / 5% 区间', 'Target rooms (% per 5 pp bin)'))
    handles = [Line2D([0], [0], color=c, lw=2) for c in (BLUE, GREEN)]
    ax.legend(handles, labels, frameon=False, fontsize=9, loc='upper right', borderaxespad=.65)
    z = ' / '.join(f'{x[0]:.1f}%' for x in summaries)
    t = ' / '.join(f'{x[1]:.1f}%' for x in summaries)
    note = tr(lang, f'零覆盖  {z}\n超过 60%  {t}', f'Zero coverage  {z}\nAbove 60%  {t}')
    ax.text(.975, .72, note, transform=ax.transAxes, ha='right', va='top',
            fontsize=8.5, color=DARK, linespacing=1.5,
            bbox=dict(boxstyle='round,pad=.3', fc=WHITE, ec='none', alpha=.95))


def errors(stats):
    return np.asarray([[max(0, s['mean']-s['ci95'][0]), max(0, s['ci95'][1]-s['mean'])]
                       for s in stats]).T


def gains_plot(ax, stats, lang, marker=''):
    style(ax)
    heading(ax, marker, tr(lang, 'Oracle 布局增益', 'Oracle layout gain'))
    mean = np.asarray([s['mean'] for s in stats])
    top = max(s['ci95'][1] for s in stats)
    indices = np.arange(len(stats))
    bars = ax.bar(indices, mean, width=.58, color=COLORS, alpha=.9, zorder=3,
                  yerr=errors(stats), error_kw=dict(ecolor=DARK, lw=1, capsize=3, capthick=1))
    bars[-1].set_edgecolor(VIOLET)
    bars[-1].set_linewidth(2.3)
    for i, s in enumerate(stats):
        ax.text(i, s['ci95'][1] + top*.038, f'{s["mean"]:+.2f} pp', ha='center', va='bottom',
                fontsize=10, color=DARK, fontweight='bold')
    ax.set_ylim(0, top * 1.31)
    ax.text(.98, .96, '95% CI', transform=ax.transAxes, ha='right', va='top',
            fontsize=8.5, color='#667085')
    ax.set_xticks(indices)
    ax.set_xticklabels([tr(lang, '宿主墙', 'Host wall'), tr(lang, '门洞\n可见区', 'Portal\nvisible'),
                        tr(lang, '宿主墙 +\n可见区', 'Host +\nvisible'),
                        tr(lang, '宿主墙 +\n相邻墙', 'Host +\nadjacent')])
    ax.set_ylabel(tr(lang, '平均 2D IoU 增益（pp）', 'Mean 2D IoU gain (pp)'))
    arithmetic = f'{mean[0]:.2f} + {mean[1]:.2f} ≈ {mean[2]:.2f} pp'
    ax.text(.03, .96, tr(lang, '双源均值近似相加', 'Approximate sum of means') + f'\n{arithmetic}',
            transform=ax.transAxes, va='top', fontsize=9, color=DARK,
            bbox=dict(boxstyle='round,pad=.35', fc='#F0F9FA', ec='#BBDDE3', lw=.65, ls='--'))


def pose_plot(axes, data, lang):
    stats, counts, rooms, directions_n, severe, double, host = data
    left, right = axes
    mode_labels = [tr(lang, 'GT\n严格', 'GT\nStrict'), tr(lang, '预测\n严格', 'Pred\nStrict'),
                   tr(lang, '预测\n中面容差', 'Pred\nMid'), tr(lang, '预测\n法向解穿模', 'Pred\nDepenetrated')]
    x = np.arange(len(mode_labels))
    for ax in axes:
        style(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(mode_labels)
    heading(left, 'a', tr(lang, '固定共同集上的 Oracle 增益', 'Oracle gain on the common set'))
    top = max(s['ci95'][1] for group in stats for s in group)
    for i, (color, name) in enumerate(zip((GREEN, TEAL), (tr(lang, '门洞可见区', 'Portal visible'),
                                                        tr(lang, '宿主墙 + 可见区', 'Host + visible')))):
        arr = [row[i] for row in stats]
        places = x + (i-.5)*.34
        left.bar(places, [s['mean'] for s in arr], width=.30, color=color, label=name,
                 yerr=errors(arr), error_kw=dict(ecolor=DARK, lw=.9, capsize=2.5), zorder=3)
        for j, (where, s) in enumerate(zip(places, arr)):
            precision = 4 if (j, i) == (1, 0) else 3
            left.text(where - (.045 if i == 0 else 0), s['ci95'][1]+top*.034, f'{s["mean"]:+.{precision}f}',
                      ha='center', va='bottom', fontsize=9, color=DARK, fontweight='bold', zorder=5)
    left.set(ylabel=tr(lang, '平均 2D IoU 增益（pp）', 'Mean 2D IoU gain (pp)'), ylim=(0, top*1.23))
    left.legend(frameon=False, loc='upper right', ncol=2, fontsize=9)
    heading(right, 'b', tr(lang, '可见有向对恢复', 'Recovery of visible directions'))
    right.bar(x, counts, width=.55, color=(BLUE, GRAY, TEAL, VIOLET), zorder=3)
    for i, count in enumerate(counts):
        right.text(i, count + .032 * directions_n, f'{count:,}', ha='center',
                   fontsize=11, color=DARK, fontweight='bold')
    right.set(ylim=(0, directions_n * 1.24),
              ylabel=tr(lang, '可见区非空的有向对', 'Directed pairs with nonempty visibility'))
    right.text(.98, .96, tr(lang, f'严重穿模  {severe}/{double}（{100*severe/double:.1f}%）',
                           f'Severe penetration  {severe}/{double} ({100*severe/double:.1f}%)'),
               transform=right.transAxes, ha='right', va='top', fontsize=9.5, color=DARK,
               bbox=dict(boxstyle='round,pad=.35', fc='#FFF5EB', ec='#FED7AA', lw=.65))
    return tr(lang, f'ZInD 验证集 · {rooms:,} 个共同房间，{directions_n:,} 个有向对'
                    f' · 仅门样本 · 宿主墙单独增益各组均为 {host:+.3f} pp',
              f'ZInD Val · {rooms:,} common rooms, {directions_n:,} directed pairs'
              f' · Door-only set · Host-only gain {host:+.3f} pp in every mode')


def draw_curve(ax, curve, mode, band=True):
    color = POSE_COLORS[mode]
    if band:
        ax.fill_between(curve.thresholds, *curve.ci95.T, step='pre', color=color, alpha=.105, lw=0)
    ax.step(curve.thresholds, curve.percent, where='pre', c=color,
            lw=(2.4 if mode == DEPEN else 1.6) if band else 1.05,
            ls='--' if mode == GT else '-', zorder=4 if mode == DEPEN else 3)


def mark_threshold(ax, curve, mode, threshold, offset, show_percent=False):
    n = curve.count_at(threshold)
    pct = 100 * n / curve.denominator
    label = f'{n}/{curve.denominator}'
    if show_percent:
        label += f'  ({pct:.1f}%)'
    ax.plot(threshold, pct, 'o', ms=5, mfc=WHITE, mec=POSE_COLORS[mode], mew=1.6, zorder=5)
    ax.annotate(label, (threshold, pct), xytext=offset, textcoords='offset points',
                va='bottom', ha='left', color=POSE_COLORS[mode], fontsize=9.3,
                fontweight='bold' if mode == DEPEN else 'normal', zorder=6,
                bbox=dict(boxstyle='round,pad=.12', fc=WHITE, ec='none', alpha=.9))


def validation_figure(data, lang):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 6.65))
    fig.subplots_adjust(left=.074, right=.975, bottom=.265, top=.732, wspace=.25)
    n = data.gains[DEPEN].denominator
    nv = data.masks[DEPEN].denominator
    h = data.means[DEPEN]['houses']
    fig.text(.071, .941, tr(lang, '位姿解穿模后的可见区定位与 Oracle 布局收益',
                            'Visible-region localization and Oracle gain after pose correction'),
             fontsize=20, fontweight='bold', color=DARK)
    fig.text(.072, .885, tr(lang, f'ZInD 验证集  ·  {h} 户，{n} 间共同房间  ·  仅门样本',
                            f'ZInD validation  ·  {h} houses, {n} paired target rooms  ·  Door portals only'),
             fontsize=11, color=DARK)
    modes = (STRICT, MID, DEPEN, GT)
    keys = [Line2D([], [], color=POSE_COLORS[m], ls='--' if m == GT else '-', lw=2.3) for m in modes]
    fig.legend(keys, [tr(lang, *POSE_LABELS[m]) for m in modes], loc='center left',
               bbox_to_anchor=(.071, .825), frameon=False, ncol=4, fontsize=10,
               borderaxespad=0, columnspacing=2.3, handlelength=2.8)
    for ax in (left, right):
        style(ax)
        ax.set_ylabel(tr(lang, '达标房间占比（%）', 'Rooms reaching threshold (%)'))
    heading(left, 'a', tr(lang, f'可见区定位（{nv} 间 GT 可见）',
                           f'Visible-region localization ({nv} GT-visible rooms)'))
    heading(right, 'b', tr(lang, f'门洞 Oracle 布局收益（全部 {n} 间）',
                            f'Portal Oracle layout gain (all {n} rooms)'))
    for m in modes:
        if m != GT:
            draw_curve(left, data.masks[m], m)
        draw_curve(right, data.gains[m], m)
    for ax, marks in ((left, (.5,)), (right, (.5, 1.))):
        for t in marks:
            ax.axvline(t, lw=.95, color=GRAY, ls=(0, (2, 3)), zorder=1)
    left_top = max(10., min(100., 10 * np.ceil(max(data.masks[m].ci95[:, 1].max()
                                                    for m in modes if m != GT) / 10)))
    left.set(xlim=(-.012, 1.015), ylim=(-.025 * left_top, left_top * 1.03),
             xlabel=tr(lang, '可见区与 GT 的掩码 IoU 阈值', 'Mask IoU threshold against GT visibility'))
    left.set_xticks([0, .25, .5, .75, 1], ['0+', '0.25', '0.50', '0.75', '1.00'])
    for m in (STRICT, MID, DEPEN):
        mark_threshold(left, data.masks[m], m, .5, (7, 3), show_percent=m == DEPEN)
    right.set(xlim=(-.024, 2.04), ylim=(-2.5, 103),
              xlabel=tr(lang, '相对单房基线的 2D IoU 增益阈值（pp）',
                        '2D IoU gain threshold over the single-room baseline (pp)'))
    right.set_xticks([0, .5, 1, 1.5, 2], ['0+', '0.5', '1.0', '1.5', '2.0'])
    for t in (.5, 1.):
        mark_threshold(right, data.gains[DEPEN], DEPEN, t, (6, 5), show_percent=True)

    inset = right.inset_axes([.605, .60, .365, .32], zorder=7)
    for m in modes:
        draw_curve(inset, data.gains[m], m, band=False)
    end = data.gains[GT].thresholds[-1]
    inset.set(xlim=(0, end), ylim=(-3, 103), xticks=[0, end / 2, end], yticks=[0, 50, 100])
    inset.set_xticklabels(['0+', f'{end / 2:g}', f'{end:g}'])
    inset.set_title(tr(lang, '完整增益范围（pp）', 'Full gain range (pp)'), fontsize=8.2, loc='left', pad=4)
    inset.tick_params(length=2, labelsize=7, colors=DARK, width=.6, pad=2)
    inset.spines[['right', 'top']].set_visible(False)
    for spine in ('left', 'bottom'):
        inset.spines[spine].set_color(LINE)
    gt = data.gains[GT]
    if gt.count_at(0):
        last = np.flatnonzero(gt.counts)[-1]
        xt, yt = gt.thresholds[last], gt.percent[last]
        inset.plot(xt, yt, marker='.', ms=3.5, color=BLUE)
        inset.annotate(f'{xt:.1f} pp', (xt, yt), xytext=(0, 5), textcoords='offset points',
                       ha='right', color=BLUE, fontsize=6.8)

    delta = data.changes[STRICT]['gain']
    lo, hi = delta['ci95']
    effect = f"{delta['mean']:+.4f} pp   (95% CI {lo:+.4f}, {hi:+.4f})"
    fig.text(.072, .135, tr(lang, '解穿模相对严格判定的逐房 Oracle 平均增益', 'Mean paired Oracle gain over Pred Strict')
             + '    ' + effect, fontsize=11, color=VIOLET, fontweight='bold')
    notes = tr(lang, '0+ 计严格正值。色带为按房屋聚类的逐点 95% 区间。可见区依据标注几何，门的实际开闭状态未知。',
               '0+ counts strictly positive values. Shading gives pointwise 95% house-bootstrap intervals.'
               ' Reference visibility uses annotated geometry. Door state is unknown.')
    oracle_note = tr(lang, '门洞 Oracle 在选中的全景列使用真值深度计算布局 IoU。',
                     'The portal Oracle uses ground-truth depth in the selected panorama columns.')
    fig.text(.073, .079, notes, fontsize=9, color=DARK)
    fig.text(.073, .043, oracle_note, fontsize=9, color=DARK)
    return fig


def validation_report(data, folder, directory):
    n = data.gains[DEPEN].denominator
    nv = data.masks[DEPEN].denominator
    depen = data.masks[DEPEN].count_at(.5)
    strict = data.masks[STRICT].count_at(.5)
    lines = ['# 门洞可见区定位与逐房间 Oracle 收益', '',
             f"ZInD 验证集，{data.means[DEPEN]['houses']} 户、{n} 间共同房间。单房基线平均 2D IoU "
             f"为 {data.baseline:.4f}%。其中 {nv} 间的 GT 几何可见区非空，另 {n - nv} 间仍计入布局收益分母。", '',
             f'**法向解穿模让可见区掩码 IoU 达到 0.5 的房间从 {strict}/{nv} 增至 {depen}/{nv}'
             f'（{100 * depen / nv:.1f}%）。** 在全部房间中，解穿模的门洞 Oracle 有 '
             f'{data.gains[DEPEN].count_at(.5)}/{n} 间比单房基线高至少 0.5 pp，'
             f'{data.gains[DEPEN].count_at(1.)}/{n} 间高至少 1 pp。', '',
             '| 模式 | 掩码 IoU ≥ 0.5 | 增益 > 0 pp | 增益 ≥ 0.5 pp | 增益 ≥ 1 pp | 平均 2D IoU'
             ' | 平均门洞 Oracle 增益 [95% CI]，pp |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m in (STRICT, MID, DEPEN, GT):
        c, stat = data.gains[m], data.means[m]
        lo, hi = stat['ci95']
        lines.append(f"| {POSE_LABELS[m][0]} | {data.masks[m].count_at(.5)}/{nv} | {c.count_at(0)}/{n}"
                     f" | {c.count_at(.5)}/{n} | {c.count_at(1.)}/{n} | {data.baseline + stat['mean']:.4f}%"
                     f" | {stat['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    lines += ['', '## 同一房间内的修复前后差值', '']
    for before in (STRICT, MID):
        change = data.changes[before]
        stat, mask = change['gain'], change['mask']
        lo, hi = stat['ci95']
        ml, mh = mask['ci95']
        lines.append(f"- 相对{POSE_LABELS[before][0].split(' · ')[-1]}，解穿模的门洞 Oracle 平均多得 "
                     f"**{stat['mean']:+.4f} pp**，95% CI [{lo:+.4f}, {hi:+.4f}]。"
                     f"{change['wins']} 间上升、{change['ties']} 间持平、{change['losses']} 间下降。"
                     f"掩码 IoU 达到 0.5 的房间占比提高 {mask['mean']:.2f} pp，95% CI [{ml:.2f}, {mh:.2f}]。")
    csv_link = relpath(folder / 'per_room_union_metrics.csv', directory)
    md_link = relpath(folder / 'pred_pose_fix_comparison.md', directory)
    lines += ['', '可见区定位以标注的墙和孔口为几何条件。门的实际开闭状态未知。门洞 Oracle 在选中的列使用'
              '真值深度，纯预测双房布局的最终 IoU 增益仍待验证。'
              f"本共同集有 {data.portal_types['door']} 间纯 door 房间、{data.portal_types['opening']} 间纯 opening 房间。", '',
              '阶梯取自逐房间观测。阈值 0+ 计严格正值，其余阈值包含等号。'
              '每个阈值的达标率和配对差值均按房屋聚类重采样 2,000 次，种子为 123。'
              f' [逐房间原始记录](<{csv_link}>) · [冻结对比报告](<{md_link}>) · '
              '[曲线逐点计数](validation_curve_points.csv)']
    return '\n'.join(lines) + '\n'


def write_validation(data, folder, directory):
    report = validation_report(data, folder, directory)
    with TemporaryDirectory(dir=directory) as work:
        path = Path(work) / 'validation_curve_points.csv'
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['metric', 'comparison', 'threshold', 'operator', 'rooms_at_threshold',
                             'eligible_rooms', 'rate_pct', 'ci95_low_pct', 'ci95_high_pct'])
            for metric, curves in (('vis_mask_iou_to_gt', data.masks), ('portal_oracle_gain_pp', data.gains)):
                for mode in MODES:
                    c = curves[mode]
                    for t, hits, pct, (lo, hi) in zip(c.thresholds, c.counts, c.percent, c.ci95):
                        writer.writerow([metric, mode, t, '>' if t == 0 else '>=', hits, c.denominator,
                                         pct, lo, hi])
        md = Path(work) / 'validation_results.md'
        md.write_text(report, encoding='utf-8')
        for file in (path, md):
            target = directory / file.name
            file.replace(target)
            print(target.resolve(), flush=True)
    print(report, flush=True)


def preferred_fonts(scratch):
    candidates = ('Noto Sans CJK SC', 'Source Han Sans SC', 'SimHei',
                  'WenQuanYi Micro Hei', 'Droid Sans Fallback')
    for family in candidates:
        styles = []
        for style_name in ('Regular', 'Bold'):
            if shutil.which('fc-match'):
                result = subprocess.run(['fc-match', '-f', '%{family}|%{file}|%{index}',
                                         f'{family}:style={style_name}'],
                                        text=True, capture_output=True, check=True).stdout
                names, path, index = result.split('|')
                if family not in names.split(','):
                    break
                chosen = Path(path)
                if chosen.suffix.lower() in ('.ttc', '.otc'):
                    from fontTools.ttLib import TTFont
                    with TTFont(chosen, fontNumber=int(index)) as font:
                        suffix = '.otf' if 'CFF ' in font else '.ttf'
                        chosen = scratch / f'{family.replace(" ", "_")}_{style_name}{suffix}'
                        font.save(chosen)
            else:
                try:
                    prop = font_manager.FontProperties(family=family, weight=style_name.lower()
                                                       if style_name == 'Bold' else 'normal')
                    chosen = Path(font_manager.findfont(prop, fallback_to_default=False))
                except ValueError:
                    break
            styles.append(chosen)
        if len(styles) == 2:
            yield tuple(styles), family


def fonts_for_language(lang, scratch):
    if lang == 'en':
        return preferred_fonts_en(), 'DejaVu Sans'
    for fonts, family in preferred_fonts(scratch):
        from io import BytesIO
        probe = plt.figure()
        try:
            for i, path in enumerate(fonts):
                sample = '门洞可见区 · -1.2% ≈ 2 pp'
                path = quadratic_font(path, set(range(32, 127)) | {ord(c) for c in sample},
                                      scratch / f'probe_{i}.ttf')
                probe.text(.2, .4+.2*i, sample, fontproperties=font_manager.FontProperties(fname=path))
            with warnings.catch_warnings():
                warnings.filterwarnings('error', message='.*Glyph .*missing.*')
                probe.savefig(BytesIO(), format='pdf')
            return fonts, family
        except (RuntimeError, ValueError, NotImplementedError, UserWarning) as exc:
            print(f'Font probe rejected {family}: {exc}', file=sys.stderr)
        finally:
            plt.close(probe)
    raise ValueError('no suitable Chinese font for rendering and vector PDF export')


def preferred_fonts_en():
    return tuple(Path(font_manager.findfont(font_manager.FontProperties(
        family='DejaVu Sans', weight=w))) for w in ('normal', 'bold'))


def quadratic_font(path, characters, output):
    # Matplotlib's PDF Type 42 backend declares a TrueType descendant.
    # Convert only the used CFF glyphs to quadratic outlines for correct embedding.
    if path.suffix.lower() != '.otf':
        return path
    from fontTools import subset
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    with TTFont(path) as source:
        if 'CFF ' not in source:
            return path
        font_subset = subset.Subsetter()
        font_subset.populate(unicodes=characters)
        font_subset.subset(source)
        cmap = source.getBestCmap()
        glyphset = source.getGlyphSet()
        names = source['name']
        order = source.getGlyphOrder()
        builder = FontBuilder(source['head'].unitsPerEm, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(cmap)
        glyphs = {}
        for glyph_name in order:
            pen = TTGlyphPen(glyphset)
            glyphset[glyph_name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
            glyphs[glyph_name] = pen.glyph()
        builder.setupGlyf(glyphs)
        builder.setupHorizontalMetrics({name: source['hmtx'][name] for name in order})
        hhea = source['hhea']
        builder.setupHorizontalHeader(ascent=hhea.ascent, descent=hhea.descent, lineGap=hhea.lineGap)
        builder.setupNameTable({key: names.getDebugName(i) for key, i in
                                (('familyName', 1), ('styleName', 2), ('fullName', 4), ('psName', 6))
                                if names.getDebugName(i)})
        os2 = source['OS/2']
        builder.setupOS2(sTypoAscender=os2.sTypoAscender, sTypoDescender=os2.sTypoDescender,
                         sTypoLineGap=os2.sTypoLineGap, usWinAscent=os2.usWinAscent,
                         usWinDescent=os2.usWinDescent, usWeightClass=os2.usWeightClass)
        builder.setupPost()
        builder.save(output)
    return output


def enforce_fonts(fig, paths, name):
    text = fig.findobj(Text)
    characters = set(range(32, 127))
    characters.update(ord(c) for item in text for c in item.get_text() if not c.isspace())
    paths = tuple(quadratic_font(path, characters, path.parent / f'{name}_face_{i}.ttf')
                  for i, path in enumerate(paths))
    for item in text:
        current = item.get_fontproperties().copy()
        weight = current.get_weight()
        current.set_file(paths[int(weight in ('bold', 'heavy', 'semibold', 600, 700, 800, 900))])
        item.set_fontproperties(current)
    # Matplotlib may create additional tick artists during the first render.
    fig.canvas.draw()
    for item in fig.findobj(Text):
        if item.get_fontproperties().get_file() is None:
            prop = item.get_fontproperties().copy()
            prop.set_file(paths[0])
            item.set_fontproperties(prop)
    fig.canvas.draw()


def verify_text(fig, name):
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for item in fig.findobj(Text):
        if not item.get_visible() or not item.get_text():
            continue
        box = item.get_window_extent(renderer=renderer)
        if box.width and box.height and (box.x0 < bounds.x0-1 or box.y0 < bounds.y0-1
                                         or box.x1 > bounds.x1+1 or box.y1 > bounds.y1+1):
            raise ValueError(f'{name}: text clipped: {item.get_text()!r} {box.extents} / {bounds.extents}')


def save(fig, directory, name, lang, fonts):
    name = f'{name}_{lang}'
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter('always')
        enforce_fonts(fig, fonts, name)
        verify_text(fig, name)
        png = (directory / f'{name}.png').resolve()
        pdf = (directory / f'{name}.pdf').resolve()
        fig.savefig(png, dpi=DPI, facecolor=WHITE)
        fig.savefig(pdf, facecolor=WHITE)
    for warning in logs:
        message = str(warning.message)
        if 'Glyph' in message or 'findfont' in message:
            raise RuntimeError(f'{name}: font warning: {message}')
    with Image.open(png) as im:
        w, h = im.size
        check(np.allclose(im.info['dpi'], [DPI, DPI], rtol=0, atol=.02), f'{name}: incorrect PNG dpi')
    raw = pdf.read_bytes()
    check(b'/Subtype /Image' not in raw, f'{name}: unexpected raster image in PDF')
    page_w, page_h = fig.get_size_inches() * 72
    print(f'{png}  {w} × {h} px · {DPI} DPI')
    print(f'{pdf}  {page_w:g} × {page_h:g} pt · vector')
    plt.close(fig)


def figures(args, data, case, pose, fonts):
    _, _, counts, values, gains = data
    lang = args.lang
    args.output_dir.mkdir(parents=True, exist_ok=True)
    charts = ((bev, case, 'fig1a_bev_case', (6.2, 5.2)),
              (distribution_plot, values, 'fig1b_visibility_dist', (6.7, 4.95)),
              (gains_plot, gains, 'fig1c_oracle_iou_gain', (6.6, 4.95)))
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 6.05), gridspec_kw={'width_ratios': [1.06, 1, 1.06]})
    fig.subplots_adjust(left=.035, right=.983, bottom=.19, top=.748, wspace=.39)
    title = tr(lang, '跨房间互补观测的 Oracle 可行性', 'Oracle feasibility of cross-room observations')
    fig.suptitle(title, fontsize=20, fontweight='bold', y=.963, color=DARK)
    n, p, d, r = counts
    footer = f'ZInD Val ({n:,} houses, {p:,} positive pairs, {d:,} directed pairs, {r:,} target rooms)'
    fig.text(.5, .047, footer, ha='center', fontsize=10, color='#667085')
    for marker, ax, (fn, value, _, _) in zip('abc', axes, charts):
        fn(ax, value, lang, marker)
    save(fig, args.output_dir, 'fig1_oracle_feasibility_overview', lang, fonts)
    for fn, value, name, size in charts:
        fig, ax = plt.subplots(figsize=size)
        if fn is bev:
            fig.subplots_adjust(left=.07, right=.93, bottom=.18, top=.75)
        else:
            fig.subplots_adjust(left=.15, right=.96, bottom=.17 if fn is gains_plot else .15, top=.86)
        fn(ax, value, lang)
        save(fig, args.output_dir, name, lang, fonts)
    if pose:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.35))
        fig.subplots_adjust(left=.08, right=.97, bottom=.22, top=.78, wspace=.31)
        fig.suptitle(tr(lang, '粗位姿下的门洞可见性', 'Portal visibility under coarse pose'),
                     fontsize=19, fontweight='bold', y=.955, color=DARK)
        footer = pose_plot(axes, pose, lang)
        fig.text(.5, .055, footer, ha='center', fontsize=9.5, color='#667085')
        save(fig, args.output_dir, 'fig2_pred_pose_diagnosis', lang, fonts)


def arguments(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lang', choices=('zh', 'en'), default='zh')
    ap.add_argument('--figure-set', choices=('all', 'feasibility', 'validation'), default='all',
                    help='validation plots paired room measurements using only frozen result files')
    ap.add_argument('--case-id', help='room sample_id as house/floor/complete_room')
    ap.add_argument('--full-dir', type=Path, default=BASE / 'full_20261126_152202_473218')
    ap.add_argument('--pose-fix-dir', type=Path)
    ap.add_argument('--output-dir', type=Path, default=BASE / 'figures_feasibility')
    ap.add_argument('--zind-root', type=Path, default=oracle.ZIND)
    ap.add_argument('--depth-cache', type=Path, default=oracle.CACHE)
    return ap.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    plt.rcParams.update({'axes.unicode_minus': False, 'pdf.fonttype': 42, 'axes.labelsize': 10,
                         'axes.titlesize': 13, 'text.color': DARK, 'axes.labelcolor': DARK})
    p_dir = pose_directory(args)
    pose, validation = None, None
    if p_dir is not None:
        rooms, summary, md = read_pose_rooms(p_dir, args.full_dir)
        if args.figure_set != 'validation':
            pose = pose_data(p_dir, args.full_dir, rooms, summary, md)
        if args.figure_set != 'feasibility':
            validation = validation_results(rooms, summary)
    else:
        check(args.figure_set != 'validation', 'validation requires a compatible completed Pred Pose comparison')
        print('No compatible completed Pred Pose comparison. Skipping pose figures.')
    if args.figure_set != 'validation':
        data = full_data(args.full_dir)
        case = case_data(args, *data[:2])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='portallayout-figure-font-') as work:
        fonts, fontname = fonts_for_language(args.lang, Path(work))
        print('Figure font', fontname, flush=True)
        if args.figure_set != 'validation':
            figures(args, data, case, pose, fonts)
        if validation is not None:
            fig = validation_figure(validation, args.lang)
            save(fig, args.output_dir, 'fig_validation_gain_curves', args.lang, fonts)
            write_validation(validation, p_dir, args.output_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
