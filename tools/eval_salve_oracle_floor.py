"""Evaluate SALVe's oracle-pose, predicted-layout Table 4 control on ZInD."""
import argparse
import collections
import concurrent.futures
import contextlib
import hashlib
import json
import os
import runpy
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union


PIXEL_METERS = 0.1


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floor_inputs(raw_root, building, floor):
    data = load_json(raw_root / building / 'zind_data.json')
    entries = [p for room in data['merger'][floor].values()
               for partial in room.values() for p in partial.values()]
    return data, sorted(entries, key=lambda p: p['image_path'])


def get_scale(data, floor):
    from salve.common.posegraph2d import ZIND_AVERAGE_SCALE_METERS_PER_COORDINATE
    scales = data['scale_meters_per_coordinate']
    if scales[floor] is not None:
        return scales[floor], 'annotation'
    other = [scale for scale in scales.values() if scale is not None]
    if other:
        return float(np.mean(other)), 'building_mean'
    return ZIND_AVERAGE_SCALE_METERS_PER_COORDINATE, 'dataset_constant'


def rasterize(fused, gt_vertices, scale):
    # Match official BEVParams 500 + 1, 0.1 m, nearest integer sample. Extend
    # the same grid when needed so the full floor still enters the denominator.
    polys = [fused] if fused.geom_type == 'Polygon' else list(fused.geoms)
    rings = [np.asarray(p.exterior.coords) for p in polys]
    points = np.vstack(rings + gt_vertices) * scale / PIXEL_METERS
    low = np.minimum(np.floor(points.min(axis=0)).astype(int) - 1, -250)
    high = np.maximum(np.ceil(points.max(axis=0)).astype(int) + 1, 250)
    size = (high - low + 1)[::-1]
    if size.prod() > 50_000_000:
        raise ValueError(f'implausible floor raster size {size}')
    pred = np.zeros(size, np.uint8)
    gt = np.zeros_like(pred)

    def pixels(xy):
        return (np.rint(np.asarray(xy) * scale / PIXEL_METERS + 250) - (low + 250)).astype(np.int32)

    for poly in polys:
        contours = [pixels(poly.exterior.coords)] + [pixels(h.coords) for h in poly.interiors]
        region = np.zeros_like(pred)
        cv2.fillPoly(region, contours, 1)
        pred |= region
    for vertices in gt_vertices:
        cv2.fillPoly(gt, [pixels(vertices)], 1)
    return pred, gt, low


def fuse_predicted_contours(building, pred_root, transforms, *, repair_invalid_corners=False):
    """Fuse published shapes using {image stem: (center xy, CCW angle, floor-unit height)}.

    Coordinates must be in the SALVe right-handed floor frame. No GT file is read.
    Return the unioned polygonal geometry, room groups, and skipped image stems.
    """
    from salve.stitching import shape, transform
    from salve.stitching.constants import DEFAULT_CAMERA_HEIGHT
    from salve.stitching.models.locations import Pose, Point2d

    dense, corners, confidences, locations = {}, {}, {}, {}
    skipped = []
    for stem, (center, rotation_ccw, height) in sorted(transforms.items()):
        pred = load_json(pred_root / 'horizon_net' / building / (stem + '.json'))['predictions']['room_shape']
        if len(pred['corners_in_uv']) < 3:
            skipped.append(stem)
            continue  # official stitching example does the same; GT still includes this view
        native = pred['raw_predictions']
        contour, uncertainty = shape.generate_dense_shape(native['floor_boundary'], native['floor_boundary_uncertainty'])
        corner = shape.load_room_shape_polygon_from_predictions(pred['corners_in_uv'])
        ratio = height / DEFAULT_CAMERA_HEIGHT
        dense[stem] = affinity.scale(contour, xfact=ratio, yfact=ratio, origin=(0, 0))
        corners[stem] = affinity.scale(corner, xfact=ratio, yfact=ratio, origin=(0, 0))
        confidences[stem] = np.asarray(uncertainty) * ratio
        # SALVe's stitching Pose rotates clockwise; its Sim2 rotates counter-clockwise.
        locations[stem] = Pose(Point2d(*center), -rotation_ccw)
    if not dense:
        raise ValueError('floor has no usable predicted outlines')
    if repair_invalid_corners and any(not polygon.is_valid for polygon in corners.values()):
        # The upstream grouper accepts only simple Polygon boundaries. For this
        # separately labeled sensitivity run, keep all polygon parts produced
        # by make_valid when computing its same two pairwise overlap tests.
        groups = group_with_valid_corners(corners, locations)
    else:
        groups = shape.group_panos_by_room(corners, locations)
    # The upstream wrapper also draws a 300 dpi figure per floor. Reuse its
    # actual confidence fusion function and polygon union without those figures.
    group_polygons = []
    for group in groups:
        room_shapes = []
        for stem in sorted(group):
            pts, _ = shape.refine_shape_group_start_with(sorted(group), stem, dense, confidences, locations)
            pts = [transform.transform_xy_by_pose(p, locations[stem]) for p in pts]
            room_shapes.append(Polygon([(p.x, p.y) for p in pts]))
        group_polygons.append(unary_union(room_shapes))
    return unary_union(group_polygons), groups, skipped


def group_with_valid_corners(corners, locations):
    import networkx as nx
    from shapely.validation import make_valid
    from salve.stitching import shape

    graph = nx.Graph()
    graph.add_nodes_from(corners)
    polygons = {}
    for stem, polygon in corners.items():
        pose = locations[stem]
        # Form the polygon in the common floor frame before validating it.
        projected = affinity.rotate(polygon, -pose.rotation, origin=(0, 0))
        projected = affinity.translate(projected, pose.position.x, pose.position.y)
        if not projected.is_valid:
            projected = make_valid(projected)
        polygons[stem] = projected
    for i, first in enumerate(polygons):
        for second in list(polygons)[i+1:]:
            left, right = polygons[first], polygons[second]
            inter = left.intersection(right).area
            if (inter / left.union(right).area > shape.MIN_LAYOUT_OVERLAP_IOU or
                    inter / left.area > shape.MIN_LAYOUT_OVERLAP_RATIO or
                    inter / right.area > shape.MIN_LAYOUT_OVERLAP_RATIO):
                graph.add_edge(first, second)
    return [sorted(group) for group in nx.connected_components(graph)]


def evaluate(building, floor, entries, data, pred_root, repair_invalid_corners=False):
    from salve.common.pano_data import generate_Sim2_from_floorplan_transform

    gt_vertices, transforms = [], {}
    for pano in entries:
        stem = Path(pano['image_path']).stem
        tr = pano['floor_plan_transformation']
        sim = generate_Sim2_from_floorplan_transform(tr)
        raw_xy = np.asarray(pano['layout_raw']['vertices'], dtype=float) * [-1., 1.]
        gt_vertices.append(sim.transform_from(raw_xy))
        center = sim.transform_from(np.zeros((1, 2)))[0]
        height = float(pano['camera_height']) * float(tr['scale'])
        transforms[stem] = (center, sim.theta_deg, height)
    fused, groups, skipped = fuse_predicted_contours(
        building, pred_root, transforms, repair_invalid_corners=repair_invalid_corners)
    heights = [value[2] for stem, value in transforms.items() if stem not in skipped]
    scale, source = get_scale(data, floor)
    pred, gt, low = rasterize(fused, gt_vertices, scale)
    intersection = int((pred & gt).sum())
    union = int((pred | gt).sum())
    if not union:
        raise ValueError('empty floor occupancy')
    info = dict(status='ok', panorama_count=len(entries), predicted_panorama_count=len(heights),
                no_corner_predictions=skipped, room_group_count=len(groups), groups=[sorted(g) for g in groups],
                scale_meters_per_coordinate=scale, scale_source=source, camera_heights_floor_range=[min(heights),max(heights)],
                prediction_pixels=int(pred.sum()), gt_pixels=int(gt.sum()), intersection_pixels=intersection,
                union_pixels=union, iou=intersection / union, grid_extended=pred.shape != (501,501))
    return info, dict(pred=pred, gt=gt, origin_m=low * PIXEL_METERS, meters_per_pixel=PIXEL_METERS)


def run_floor(job):
    building, floor, raw, pred_root, out, code_sig, repair = job
    ident = building + '_' + floor
    result = out / 'floors' / (ident + '.json')
    mask_path = out / 'masks' / (ident + '.npz')
    data, entries = floor_inputs(raw, building, floor)
    sig = hashlib.sha256(code_sig.encode())
    for path in ([raw / building / 'zind_data.json'] + [pred_root / 'horizon_net' / building /
                    (Path(p['image_path']).stem + '.json') for p in entries]):
        stat = path.stat() if path.is_file() else None
        sig.update(str((str(path.resolve()), stat.st_size if stat else None, stat.st_mtime_ns if stat else None)).encode())
    result_sig = sig.hexdigest()
    if result.exists() and mask_path.exists():
        old = load_json(result)
        if old.get('input_signature') == result_sig and old['status'] == 'ok':
            return old
    record = dict(building=building, floor=floor, panorama_count=len(entries), input_signature=result_sig)
    try:
        with open(os.devnull, 'w') as devnull, contextlib.redirect_stdout(devnull):
            info, masks = evaluate(building, floor, entries, data, pred_root, repair)
        tmp = mask_path.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, **masks)
        tmp.replace(mask_path)
        record.update(info, mask=str(mask_path.relative_to(out)))
    except Exception as exc:
        record.update(status='evaluation_failure', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    write_json(result, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--salve-root', type=Path, default=Path('../salve'))
    p.add_argument('--raw-root', type=Path, default=Path('../zind/data'))
    p.add_argument('--predictions-root', type=Path, default=Path('../salve/data/ZInD_HorizonNet_predictions'))
    p.add_argument('--split', required=True, choices=['val', 'test'])
    p.add_argument('--building', action='append')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--repair-invalid-corners', action='store_true', help='separate GEOS make_valid sensitivity run')
    args = p.parse_args()
    sys.path.insert(0, str(args.salve_root.resolve()))
    if args.workers < 1:
        p.error('--workers must be positive')
    split_file = args.salve_root / 'salve/dataset/zind_partition.py'
    split = runpy.run_path(str(split_file))['DATASET_SPLITS'][args.split]
    buildings = sorted(args.building or split)
    if not set(buildings).issubset(split):
        p.error('selected building outside requested split')
    for name in ['masks', 'floors']:
        (args.output / name).mkdir(parents=True, exist_ok=True)
    source_files = [Path(__file__), split_file] + [args.salve_root / 'salve' / n for n in (
        'common/pano_data.py', 'common/posegraph2d.py', 'stitching/shape.py', 'stitching/transform.py', 'stitching/constants.py')]
    sources = {str(path): file_sha(path) for path in source_files}
    code_sig = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    code_sig += f'_repair_{args.repair_invalid_corners}'
    jobs = [(b, f, args.raw_root, args.predictions_root, args.output, code_sig, args.repair_invalid_corners) for b in buildings
            for f in sorted(load_json(args.raw_root / b / 'zind_data.json')['merger'])]
    records = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        pending = [pool.submit(run_floor, j) for j in jobs]
        for fut in concurrent.futures.as_completed(pending):
            rec = fut.result()
            records.append(rec)
            print(len(records), '/', len(jobs), rec['building'], rec['floor'], rec['status'], rec.get('iou', rec.get('error')), flush=True)
    valid = [r for r in records if r['status'] == 'ok']
    values = [r['iou'] for r in valid]
    summary = dict(split=args.split, repair_invalid_corners=args.repair_invalid_corners, building_count=len(buildings), requested_floors=len(jobs),
                   evaluated_floors=len(values), status_counts=dict(collections.Counter(r['status'] for r in records)),
                   expected_panoramas=sum(r['panorama_count'] for r in records),
                   predicted_panoramas_in_scored_floors=sum(r['predicted_panorama_count'] for r in valid),
                   iou_mean=float(np.mean(values)) if values else None,
                   iou_median=float(np.median(values)) if values else None,
                   scale_sources=dict(collections.Counter(r['scale_source'] for r in valid)),
                   floors_grid_extended=sum(r['grid_extended'] for r in valid), pixel_meters=PIXEL_METERS,
                   gt='union of all merger.layout_raw polygons transformed with GT poses',
                   predictions='published MHNet corners for grouping, dense floor boundaries and uncertainty for fusion',
                   oracle='GT rotation, center and declared height times local-to-floor scale for every panorama',
                   reference=dict(table='Table 4, oracle pose + predicted layout', mean=0.94, median=0.95),
                   sources_sha256=sources)
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
