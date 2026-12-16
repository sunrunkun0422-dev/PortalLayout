"""Frozen two-station ZInD test manifest and calibrated panorama views."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import mapbox_earcut
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT / 'data/ZInD'
POLY = PROJECT.parent / 'PolyLayout'
RUN = HERE / 'run'
MVR = PROJECT.parent / 'MultiViewRoomLayout'
SIZE = 1024
YAWS = (0, 90, 180, 270)
K = np.array([[512., 0, 512.], [0, 512., 512.], [0, 0, 1.]])
MIRROR = np.array([-1., 1.])
PILOT = ('0025', 'floor_02', ('complete_room_03', 'complete_room_08'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def positive(x):
    return isinstance(x, (float, int)) and math.isfinite(x) and x > 0


def observations(parts):
    return [(pr, pn, p) for pr, ps in sorted(parts.items()) for pn, p in sorted(ps.items())]


def usable(house, p):
    t = p.get('floor_plan_transformation') or {}
    xy = t.get('translation') or []
    return (p.get('is_inside') is True and len(xy) == 2 and np.isfinite(xy).all()
            and positive(t.get('scale')) and np.isfinite(t.get('rotation', np.nan))
            and positive(p.get('camera_height')) and bool(p.get('image_path'))
            and (DATA / house / p['image_path']).is_file())


def station(p, scale):
    t = p['floor_plan_transformation']
    center = np.r_[np.asarray(t['translation']) * scale * MIRROR,
                   p['camera_height'] * scale * t['scale']]
    return dict(image=p['image_path'], center=center.tolist(), angle=t['rotation'])


def world_xy(p, scale):
    t = p['floor_plan_transformation']
    a = math.radians(t['rotation'])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    vertices = np.asarray(p['layout_complete']['vertices'])
    return ((vertices @ rot.T * t['scale'] + t['translation']) * scale) * MIRROR


def pose(st, yaw):
    a = math.radians(st['angle'] + yaw)
    R = np.array([[math.cos(a), -math.sin(a), 0], [0., 0., -1.], [math.sin(a), math.cos(a), 0]])
    return R, -R @ st['center']


def build(split):
    randomizer = random.Random(1)
    houses = read(DATA / 'zind_partition.json')['val' if split == 'pilot' else 'test']
    floors, inventory = [], []
    for house in sorted(houses):
        if split == 'pilot' and house != PILOT[0]:
            continue
        ann = read(DATA / house / 'zind_data.json')
        for floor, groups in sorted(ann['merger'].items()):
            if split == 'pilot' and floor != PILOT[1]:
                continue
            scale = ann['scale_meters_per_coordinate'].get(floor)
            rooms, reasons = {}, {}
            for room, parts in sorted(groups.items()):
                if split == 'pilot' and room not in PILOT[2]:
                    continue
                if not positive(scale):
                    reasons[room] = 'missing_metric_scale'
                    continue
                candidates = [p for _, _, p in observations(parts) if usable(house, p)]
                pairs = [(p, q) for p, q in combinations(candidates, 2)
                         if not np.allclose(p['floor_plan_transformation']['translation'],
                                            q['floor_plan_transformation']['translation'], rtol=0, atol=1e-8)]
                if not pairs:
                    reasons[room] = 'fewer_than_two_distinct_usable_centers'
                    continue
                rooms[room] = [station(p, scale) for p in randomizer.choice(pairs)]
            entry = dict(house=house, floor=floor, rooms=rooms)
            if len(rooms) >= 2:
                floors.append(entry)
            inventory.append(dict(house=house, floor=floor, eligible_rooms=list(rooms),
                                  excluded=reasons, included=len(rooms) >= 2))
    manifest = dict(split=split, seed=1, floors=floors, inventory=inventory)
    path = RUN / split / 'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError(f'Manifest differs from frozen {path}')
    save(path, manifest)
    print(split, len(floors), sum(len(f['rooms']) for f in floors), flush=True)


@lru_cache(maxsize=12)
def sampling_map(w, h, yaw):
    y, x = np.mgrid[:SIZE, :SIZE]
    x = (x + 0.5 - K[0, 2]) / K[0, 0]
    y = (y + 0.5 - K[1, 2]) / K[1, 1]
    lon = (np.arctan(x) + np.deg2rad(yaw) + np.pi) % (2*np.pi)
    latitude = -np.arctan2(y, np.sqrt(1 + x*x))
    return ((lon / (2*np.pi) * (w-1)).astype('f'),
            ((0.5 - latitude / np.pi) * (h-1)).astype('f'))


def view_name(st, yaw):
    return f"{Path(st['image']).stem}_yaw{yaw}.jpg"


def extract_images(f, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for stations in f['rooms'].values():
        for st in stations:
            img = cv2.imread(str(DATA / f['house'] / st['image']))
            if img is None:
                raise ValueError('Unreadable ' + st['image'])
            h, w = img.shape[:2]
            if w != 2*h:
                raise ValueError('Expected full 2:1 panorama')
            for yaw in YAWS:
                dest = folder / view_name(st, yaw)
                face = cv2.remap(img, *sampling_map(w,h,yaw), cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_WRAP)
                tmp = dest.with_suffix('.tmp.jpg')
                if not cv2.imwrite(str(tmp), face):
                    raise OSError(dest)
                tmp.replace(dest)


def reference(parts, scale):
    sources = sorted(observations(parts), key=lambda x: (not x[2].get('is_primary'), x[0], x[1]))
    polys, heights, flat = [], [], True
    for _, _, p in sources:
        try:
            geom = Polygon(world_xy(p, scale))
            if not geom.is_valid or geom.area <= 0:
                continue
            polys.append(geom)
            heights.append(float(p['ceiling_height']) * p['floor_plan_transformation']['scale'] * scale)
            flat &= p.get('is_ceiling_flat') is True
        except (KeyError, ValueError, TypeError):
            continue
    if not polys:
        return dict(status='missing_footprint')
    g = orient(polys[0], sign=1.)
    if any(g.intersection(x).area/g.union(x).area < .95 for x in polys):
        return dict(status='inconsistent_footprint')
    xy = np.asarray(g.exterior.coords[:-1])
    result = dict(footprint=xy.tolist(), status='footprint_only')
    if flat and all(positive(h) for h in heights) and max(heights)-min(heights) <= .10:
        faces2d = mapbox_earcut.triangulate_float64(xy, np.array([len(xy)], np.uint32)).reshape(-1,3)
        n = len(xy)
        verts = np.vstack([np.c_[xy,np.zeros(n)], np.c_[xy,np.full(n,heights[0])]])
        faces = faces2d[:,::-1].tolist() + (faces2d+n).tolist()
        for i in range(n):
            j = (i+1)%n
            faces.extend([[i,j,i+n],[j,j+n,i+n]])
        result.update(status='metric_3d', mesh=dict(verts=verts.tolist(), faces=faces))
    return result


def references(f):
    ann = read(DATA / f['house'] / 'zind_data.json')
    rooms = ann['merger'][f['floor']]
    return {r:reference(rooms[r], ann['scale_meters_per_coordinate'][f['floor']]) for r in f['rooms']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['pilot','test'])
    build(parser.parse_args().split)
