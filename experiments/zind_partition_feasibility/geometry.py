from itertools import combinations
from math import hypot

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from common import CFG


def polygon(xy):
    if xy is None or len(xy) < 3:
        return None
    p = Polygon(xy)
    return p if p.is_valid and p.area > 0 else None


def diagonal(p):
    x, y, u, v = p.bounds
    return hypot(u-x, v-y)


def iou(a, b):
    common = a.intersection(b).area
    return common / (a.area + b.area - common)


def corners(p):
    pts = np.asarray(orient(p).exterior.coords[:-1])
    tol = diagonal(p) * CFG['collinear_diagonal']
    while len(pts) > 3:
        u, v = pts-np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)-pts
        turn = np.degrees(np.arctan2(np.abs(np.cross(u, v)), (u*v).sum(1)))
        distance = np.abs(np.cross(u, v)) / np.maximum(np.linalg.norm(u+v, axis=1), 1e-20)
        remove = np.where((turn <= CFG['collinear_deg']) & (distance <= tol))[0]
        if not len(remove):
            break
        pts = np.delete(pts, remove[0], axis=0)
    return pts


def shape_stats(p, metric):
    pts = corners(p)
    u = pts - np.roll(pts, 1, axis=0)
    turns = np.cross(u, np.roll(u, -1, axis=0))
    neck = []
    for radius in CFG['neck_radii']:
        inner = p.buffer(-radius*np.sqrt(p.area))
        neck.append(sum(q.area >= CFG['neck_min_area_fraction']*p.area
                        for q in getattr(inner, 'geoms', [inner])))
    hull, rect = p.convex_hull.area, p.minimum_rotated_rectangle.area
    n = int((turns < 0).sum())
    return dict(corner_count=len(pts), raw_corner_count=len(p.exterior.coords)-1,
                wall_count=len(pts), raw_wall_count=len(p.exterior.coords)-1,
                concave_corner_count=n, convex_corner_count=len(pts)-n,
                room_area=p.area if metric else None, perimeter=p.length if metric else None,
                hull_area=hull if metric else None, rectangle_area=rect if metric else None,
                hull_ratio=p.area/hull, rectangle_ratio=p.area/rect, erosion_components=neck,
                narrow_connection=max(neck)>1, multiple_wings_proxy=max(neck)>1,
                complex=len(pts)>=CFG['complex_corners'] or n>=CFG['complex_concave'])


def angles(p):
    edges = np.diff(np.asarray(p.exterior.coords), axis=0)
    w = np.linalg.norm(edges, axis=1)
    return np.degrees(np.arctan2(edges[:,1], edges[:,0]))[w>0] % 90, w[w>0]


def fractions(ang, weights, candidates, tol):
    delta = abs((candidates[:,None]-ang+45)%90-45)
    return ((delta <= tol+1e-9)*weights).sum(1)/weights.sum()


def manhattan(g, regions):
    geoms = dict(regions, whole=g)
    walls = {k:angles(p) for k,p in geoms.items() if p is not None}
    directions = {k:float(np.degrees(np.angle(np.sum(w*np.exp(4j*np.radians(a)))))/4 % 90)
                  for k,(a,w) in walls.items()}
    records = {}
    for tol in CFG['manhattan_degrees']:
        if not walls:
            continue
        all_angles = np.concatenate([a for a,w in walls.values()])
        cand = np.unique(np.r_[all_angles-tol, all_angles, all_angles+tol] % 90)
        rates = {k:fractions(a,w,cand,tol) for k,(a,w) in walls.items()}
        locals_ = [rates[k] for k in regions if k in rates]
        for req in CFG['manhattan_requirements']:
            eligible = [v.max() >= req-1e-9 for v in locals_]
            shared = (np.min(locals_, axis=0) if locals_ else np.zeros(len(cand)))
            kind = 'M5'
            if len(eligible)==len(regions) and eligible and g is not None:
                kind = ('M1' if shared.max()>=req-1e-9 else 'M2' if all(eligible)
                        else 'M3' if any(eligible) else 'M4')
            records[f'{tol}/{req}'] = dict(kind=kind, whole=float(rates['whole'].max()) if 'whole' in rates else None,
                local={k:float(rates[k].max()) for k in regions if k in rates},
                shared_direction=float(cand[shared.argmax()]) if kind=='M1' else None)
    return directions, records


def segment_info(a, b):
    a, b = np.asarray(a), np.asarray(b)
    u, v = a[1]-a[0], b[1]-b[0]
    m,n = np.linalg.norm(u),np.linalg.norm(v)
    direction = u/m
    d = min(np.linalg.norm(a-b,axis=1).max(),np.linalg.norm(a-b[::-1],axis=1).max())
    theta = np.degrees(np.arccos(np.clip(abs(direction @ v/n),0,1)))
    proj = sorted((b-a[0]) @ direction)
    overlap = max(0,min(m,proj[1])-max(0,proj[0]))/min(m,n)
    return float(d),float(theta),float(overlap),float(min(m,n))


def matching(a,b,metric_tol=None):
    d,theta,overlap,w = segment_info(a,b)
    tol = CFG['endpoint_width_fraction']*w if metric_tol is None else metric_tol
    return d<=tol and theta<=CFG['opening_angle_deg'] and overlap>=CFG['opening_overlap']


def side_support(coords,p):
    if p is None:
        return None, None
    xy = np.asarray(coords)
    v = xy[1]-xy[0]
    w = np.linalg.norm(v)
    wall_tol = CFG['wall_distance_width_fraction']*w
    # Choose a supporting wall by distance of both endpoints to the finite segment.
    poly = np.asarray(orient(p).exterior.coords)
    walls = [LineString(pair) for pair in zip(poly[:-1],poly[1:])]
    distances = [max(wall.distance(Point(pt)) for pt in xy) for wall in walls]
    idx = int(np.argmin(distances))
    if distances[idx] > wall_tol:
        return None,None
    wall = poly[idx+1]-poly[idx]
    return np.array([-wall[1],wall[0]])/np.linalg.norm(wall), walls[idx].length


def components(nodes,edges,drop=()):
    remaining = set(nodes)
    groups = []
    while remaining:
        seen = {min(remaining)}
        stack = list(seen)
        while stack:
            u = stack.pop()
            for idx,(a,b) in enumerate(edges):
                if idx in drop or u not in (a,b):
                    continue
                v = b if u==a else a
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        groups.append(sorted(seen))
        remaining -= seen
    return groups


def opening_graph(regions, observations, g, metric):
    sides = []
    for ob in observations:
        found = [s for s in sides if s['region']==ob['region'] and ob['pano'] not in s['panos']
                 and all(matching(q,ob['xy']) for q in s['observations'])]
        if len(found)==1:
            found[0]['panos'].append(ob['pano'])
            found[0]['observations'].append(ob['xy'])
        else:
            sides.append(dict(region=ob['region'],xy=ob['xy'],panos=[ob['pano']],
                              observations=[ob['xy']],ambiguous=len(found)>1))
    normals=[]
    for s in sides:
        normal,wall = side_support(s['xy'],regions[s['region']])
        normals.append(normal)
        w=LineString(s['xy']).length
        s.update(width=w if metric else None,wall_fraction=w/wall if wall else None)
    pairs = []
    sensitivity = {str(t):0 for t in CFG['metric_match_m']}
    for i,j in combinations(range(len(sides)),2):
        a,b = sides[i],sides[j]
        if a['region']==b['region'] or normals[i] is None or normals[j] is None:
            continue
        if normals[i] @ normals[j] >= 0 or a['ambiguous'] or b['ambiguous']:
            continue
        if metric:
            for tol in CFG['metric_match_m']:
                sensitivity[str(tol)] += int(matching(a['xy'],b['xy'],tol))
        if matching(a['xy'],b['xy']):
            pairs.append((i,j))
    partners = [sum(i in pair for pair in pairs) for i in range(len(sides))]
    pairs = [(i,j) for i,j in pairs if partners[i]==partners[j]==1]
    for i,s in enumerate(sides):
        s['status'] = ('matched' if any(i in pair for pair in pairs) else
                       'ambiguous' if s['ambiguous'] or partners[i] else 'unpaired')
    edges = [(sides[i]['region'],sides[j]['region']) for i,j in pairs]
    groups = components(regions,edges)
    connected = len(groups)==1
    cuts=[]
    full = g is not None and bool(regions) and all(p is not None for p in regions.values())
    consistency = iou(g,unary_union(list(regions.values()))) if full else None
    def add(ids, halves):
        overlap=None
        if full:
            a,b = [unary_union([regions[k] for k in half]) for half in halves]
            overlap = a.intersection(b).area/g.area
        cuts.append(dict(edge_ids=ids,sides=halves,overlap=overlap,
            valid=bool(full and consistency>=CFG['partition_iou'] and overlap<=CFG['max_overlap'])))
    if connected and len(regions)>1:
        for i in range(len(edges)):
            halves=components(regions,edges,[i])
            if len(halves)==2:
                add([i],halves)
        # Every connected bipartition with multiple crossing edges is a joint cut.
        if len(edges)>=len(regions):
            nodes=sorted(regions)
            for size in range(len(nodes)-1):
                for extra in combinations(nodes[1:],size):
                    left={nodes[0],*extra}
                    ids=[i for i,(a,b) in enumerate(edges) if (a in left)!=(b in left)]
                    if len(ids)>1:
                        halves=components(nodes,edges,ids)
                        if len(halves)==2:
                            add(ids,halves)
    simple = set(tuple(sorted(e)) for e in edges)
    degree = [sum(k in edge for edge in simple) for k in regions]
    return dict(side_openings=sides,pairs=pairs,edges=edges,cuts=cuts,union_iou=consistency,
        metric_sensitivity=sensitivity if metric else None,connected=connected,
        parallel=len(simple)<len(edges),cycle=len(simple)>len(regions)-len(groups),
        branch=max(degree,default=0)>=3,chain=connected and len(regions)>2 and len(simple)==len(regions)-1 and max(degree)==2)

