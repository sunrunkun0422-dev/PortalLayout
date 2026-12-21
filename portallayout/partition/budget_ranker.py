"""Within-pool ridge regression. No reference data enters the representation."""
import numpy as np
from shapely import wkt

FEATURES = ("cost", "passage", "log_area", "log_perimeter", "log_vertices",
            "concavity", "disagreement")
ALPHA = 10.


def pool_features(row, arm):
    """Only candidates accessible within this arm may affect any feature."""
    if arm not in ("hybrid", "matched"):
        raise ValueError("Unsupported arm")
    info = row["arms"][arm]
    if info["calls"] != row["budget"]:
        raise ValueError("Budget mismatch")
    keys, shapes, stats = [], [], []
    for k in info["eligible"]:
        a = row["pool"][k]
        if a["cost"] is None or (arm == "hybrid" and a["components"] != 1):
            continue
        p = wkt.loads(a["wkt"])
        if (p.is_empty or not p.is_valid or p.area <= 0 or p.geom_type != "Polygon"
                or a["components"] != 1):
            raise ValueError("Unexpected geometry")
        vertices = sum(len(r.coords) - 1 for r in (p.exterior, *p.interiors))
        stats.append([a["cost"], a["passage"], np.log(p.area), np.log(p.length),
                      np.log(vertices), 1. - p.area / p.convex_hull.area, 0.])
        keys.append(k)
        shapes.append(p)
    if len(set(keys)) != len(keys) or (keys and info["choice"] not in keys):
        raise ValueError("Control choice mismatch")
    for i, p in enumerate(shapes):
        for j in range(i):
            q = shapes[j]
            inter = p.intersection(q).area
            dist = (1. - inter / (p.area + q.area - inter)) / (len(keys) - 1)
            stats[i][-1] += dist
            stats[j][-1] += dist
    x = np.asarray(stats, float).reshape(-1, len(FEATURES))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite geometry")
    return keys, x - x.mean(axis=0) if len(x) else x


def fit(pairs):
    x, y, weights = [], [], []
    for features, labels in pairs:
        if len(features) != len(labels):
            raise ValueError("Unpaired labels")
        if len(labels) < 2:
            continue
        x.append(features)
        y.extend(np.asarray(labels) - np.mean(labels))
        weights.extend([1. / len(labels)] * len(labels))
    rows = np.vstack(x)
    w = np.asarray(weights)
    scale = np.sqrt(np.average(rows ** 2, axis=0, weights=w))
    scale[scale < 1e-8] = 1.
    z = rows / scale
    beta = np.linalg.solve(z.T @ (w[:, None] * z) + ALPHA * np.eye(len(scale)), z.T @ (w * y))
    return dict(features=list(FEATURES), scale=scale.tolist(), beta=beta.tolist(),
                alpha=ALPHA, rooms=len(x), candidates=len(y))


def choose(row, arm, model):
    if model["features"] != list(FEATURES):
        raise ValueError("Wrong feature order")
    keys, x = pool_features(row, arm)
    scores = (x / model["scale"]) @ model["beta"]
    return dict(choice=keys[int(np.argmax(scores))] if keys else None,
                scores=dict(zip(keys, scores.tolist())), calls=row["arms"][arm]["calls"])
