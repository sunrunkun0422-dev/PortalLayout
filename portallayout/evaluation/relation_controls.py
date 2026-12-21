"""Offline controls on a frozen feasible-edge graph.

Only oracle and oracle_positions accept label information. Their results must
stay separate from deployment predictions and from selection/calibration.
"""

from collections import defaultdict
import random

import numpy as np
import torch
from shapely.geometry import Point, Polygon


def _portal_assignment(g, pred, weights, direction):
    """Materialize a one-to-one intervention. All unused mass goes to No Match."""
    pairs = g["portal_pairs"]
    selected = weights > 0
    used = pairs[selected].flatten()
    if len(used.unique()) != len(used) or not torch.all(direction[selected] > 0.5):
        raise ValueError("Expected reciprocal, one-to-one accepted opening matches")
    dust = weights.new_ones(len(g["portals"]))
    dust[used] -= direction[selected].flatten()
    return dict(
        pred, portal_prob=weights, portal_score=weights, portal_direction=direction, no_match=dust
    )


def oracle(graph, pred, targets, truth, kind):
    """Substitute association only, leaving all continuous predictions intact.

    Labels are supplied in graph order. Portal positives are geometric proxies,
    not verified open-door identities. Unknown, absent and ambiguous links
    contribute no force. Use oracle_positions separately for location diagnostics.
    """
    if kind not in ("wall", "portal"):
        raise ValueError(kind)
    key = kind + "_prob"
    positive = targets[key].to(pred[key].device) == 1
    pairs = graph[kind + "_pairs"]
    if len(positive) != len(pairs):
        raise ValueError("Misaligned association labels")
    if kind == "wall":
        return graph, dict(pred, wall_prob=positive.to(pred[key]))
    count = torch.bincount(pairs[positive].flatten(), minlength=len(graph["portals"]))
    weights = (positive & (count[pairs] == 1).all(1)).to(pred[key])
    direction = weights[:, None].expand(-1, 2).clone()
    return graph, _portal_assignment(graph, pred, weights, direction)


def _cycle(start, partner, choices, blocked):
    """Find an alternating cycle, without assuming the graph is bipartite."""
    path = []
    used = {start, partner[start]}

    def visit(a):
        for b, edge in choices[a]:
            if b in blocked:
                continue
            if b == partner[start] and path:
                return path + [(a, b, edge)]
            if b in used:
                continue
            c = partner[b]
            used.update((b, c))
            path.append((a, b, edge))
            result = visit(c)
            if result:
                return result
            used.difference_update((b, c))
            path.pop()
        return None

    return visit(start)


def _portal_shuffle(g, pred, rng):
    """Exchange partners on disjoint cycles among originally accepted endpoints."""
    pairs = g["portal_pairs"].tolist()
    weights = pred["portal_prob"]
    active = (weights > 0).nonzero(as_tuple=True)[0].tolist()
    partner, edge_of = {}, {}
    for edge in active:
        a, b = pairs[edge]
        if a == b or a in partner or b in partner:
            raise ValueError("Predicted opening matches must be one-to-one")
        partner[a], partner[b] = b, a
        edge_of[a] = edge_of[b] = edge
    choices = defaultdict(list)
    for e, (a, b) in enumerate(pairs):
        if a in partner and b in partner and b != partner[a]:
            choices[a].append((b, e))
            choices[b].append((a, e))
    starts = list(choices)
    rng.shuffle(starts)
    for edges in choices.values():
        rng.shuffle(edges)
    blocked, moves = set(), []
    for start in starts:
        if start in blocked:
            continue
        cycle = _cycle(start, partner, choices, blocked)
        if cycle:
            for a, b, e in cycle:
                blocked.update((a, b))
                moves.append((edge_of[a], e, (a == pairs[edge_of[a]][0]) != (a == pairs[e][0])))
    if not moves:
        return g, pred, 0
    direction = pred.get("portal_direction", weights[:, None].expand(-1, 2))
    src, dst, flip = zip(*moves)
    new = weights.clone()
    new[list(src)] = 0
    new[list(dst)] = weights[list(src)]
    d = torch.zeros_like(direction)
    d[active] = direction[active]
    d[list(src)] = 0
    old = direction[list(src)]
    d[list(dst)] = torch.where(torch.tensor(flip, device=old.device)[:, None], old.flip(1), old)
    return g, _portal_assignment(g, pred, new, d), len(moves)


def shuffle(g, pred, kind, seed):
    """Move learned constraints to other feasible edges. No labels are used.

    Returns the number of active constraints changed at their destination.
    A zero-change floor is still in the main denominator and provides no
    evidence in a changed-only sensitivity analysis.
    """
    rng = random.Random(int(seed))
    if kind == "portal":
        return _portal_shuffle(g, pred, rng)
    if kind != "wall":
        raise ValueError(kind)
    n = len(g["wall_pairs"])
    if n < 2:
        return g, pred, 0
    keys = ("wall_prob", "thickness", "wall_sigma")
    # A cycle in a random order permutes the entire learned payload, leaving
    # all candidate endpoints fixed. No pair can receive its original index.
    order = list(range(n))
    rng.shuffle(order)
    src = torch.arange(n, device=pred["wall_prob"].device)
    src[order] = torch.tensor(order[1:] + order[:1], device=src.device)
    out = dict(pred)
    changed = torch.zeros(n, dtype=torch.bool, device=src.device)
    for key in keys:
        out[key] = pred[key][src]
        changed |= out[key] != pred[key]
    return g, out, int((changed & (out["wall_prob"] > 0)).sum())


def oracle_positions(g, truth):
    """Project unambiguous GT wall midpoints onto the predicted wall sequence.

    This is a diagnostic, not a guaranteed upper bound. Original normals, wall
    count, unmatched supporting lines and single-view shapes stay fixed. Steps
    are shortened to retain polygon validity and previously covered cameras.
    """
    from portallayout.datasets.floor_relation_labels import _match_walls
    from portallayout.datasets.floor_relations import frame, ring

    xy = g["xy"].detach().cpu().numpy().astype(float)
    room = g["room"].cpu().numpy()
    centers = g["centers"].detach().cpu().numpy()
    camera_room = g["camera_room"].cpu().numpy()
    for i, key in enumerate(g["keys"]):
        label = truth.get(key)
        if g["single"][i] or not label or label.get("xy") is None:
            continue
        target = ring(label["xy"])
        if target is None:
            continue
        indices = room == i
        points = xy[indices]
        _, normal, _ = frame(points)
        offsets = np.zeros(len(points))
        for a, b, _ in _match_walls(points, target):
            middle = 0.5 * (target[b] + target[(b + 1) % len(target)])
            offsets[a] = (middle - points[a]) @ normal[a]
        system = np.stack((np.roll(normal, 1, axis=0), normal), axis=1)
        if not offsets.any() or (abs(np.linalg.det(system)) < 1e-6).any():
            continue
        rhs = np.stack((np.roll(offsets, 1), offsets), axis=1)
        delta = np.linalg.solve(system, rhs[..., None])[..., 0]
        original = Polygon(points)
        cameras = [Point(p) for p in centers[camera_room == i] if original.covers(Point(p))]
        for scale in (1.0, 0.5, 0.25, 0.125):
            result = points + scale * delta
            shape = Polygon(result)
            if (
                shape.is_valid
                and shape.area > 1e-8
                and shape.exterior.is_ccw
                and all(shape.covers(c) for c in cameras)
            ):
                xy[indices] = result
                break
    return g["xy"].new_tensor(xy)
