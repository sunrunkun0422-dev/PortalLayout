"""Differentiable fixed-topology refinement of posed floor plans in metres.

Each nonsingleton wall moves along its original outward normal. Adjacent
supporting lines determine the new corners. A dense one-camera footprint has
only two translation variables. Candidate identities are supplied by the
predictor. Visibility, closest segments and backtracking are discrete choices.
"""

import torch
from shapely.geometry import Point, Polygon


def _dot(a, b):
    return (a * b).sum(-1)


def _turn(v):
    return torch.stack((-v[..., 1], v[..., 0]), -1)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _project(v, jac):
    return (v[..., None] * jac).sum(-2)


class _State:
    """Affine wall displacements followed by an optional shared yaw change."""

    def __init__(self, graph, release_angle):
        self.xy = xy = graph["xy"]
        self.room = r = graph["room"]
        self.next = graph["next"]
        prev = graph["prev"]
        self.single = single = graph["single"]
        self.multi = multi = ~single[r]
        n = self.normal = -_turn(_unit(xy[self.next] - xy))
        self.n_wall = m = int(multi.sum())
        self.n_single = s = int(single.sum())
        self.angle = bool(release_angle and m)
        self.size = d = m + 2 * s + int(self.angle)
        # Derivative of every signed world-space line offset w.r.t. the state.
        offsets = xy.new_zeros(len(xy), d)
        offsets[multi, torch.arange(m, device=xy.device)] = 1
        if s:
            i = (~multi).nonzero(as_tuple=True)[0]
            j = m + 2 * (single.long().cumsum(0)[r[i]] - 1)
            offsets[i, j] = n[i, 0]
            offsets[i, j + 1] = n[i, 1]
        self.offsets = offsets
        # Duals of the two outer normals give exact line intersections, also
        # at re-entrant corners. No intersection is needed for a single view.
        self.basis = b = xy.new_zeros(len(xy), 2, d)
        i = multi.nonzero(as_tuple=True)[0]
        j = prev[i]
        a = _turn(n[j])
        det = _dot(a, n[i])
        b[i] = (a[..., None] * offsets[i, None] - _turn(n[i])[..., None] * offsets[j, None]) / det[
            :, None, None
        ]
        if s:
            i = (~multi).nonzero(as_tuple=True)[0]
            j = m + 2 * (single.long().cumsum(0)[r[i]] - 1)
            b[i, 0, j] = b[i, 1, j + 1] = 1
        if self.angle:
            center = xy.new_zeros(len(single), 2).index_add(0, r, xy)
            self.origin = (center / torch.bincount(r, minlength=len(single))[:, None].clamp_min(1))[r]

    def geometry(self, x):
        shift = self.basis @ x
        if not self.angle:
            return self.xy + shift, self.normal, self.basis
        angle = self.multi.to(x.dtype) * x[-1]
        c, s = angle.cos(), angle.sin()
        rotation = torch.stack((c, -s, s, c), -1).view(-1, 2, 2)
        centered = self.xy + shift - self.origin
        moved = (rotation @ centered[..., None]).squeeze(-1)
        n = (rotation @ self.normal[..., None]).squeeze(-1)
        j = torch.cat(
            ((rotation @ self.basis)[..., :-1], (_turn(moved) * self.multi[:, None])[..., None]), -1
        )
        return self.xy + shift + (moved - centered), n, j

    def limit(self, x, delta):
        m, end = self.n_wall, self.n_wall + 2 * self.n_single
        u = delta[:m].clamp(-0.2, 0.2)
        t = (x[m:end] + delta[m:end]).view(-1, 2)
        t = t * (0.2 / t.norm(dim=1, keepdim=True).clamp_min(0.2))
        return torch.cat((u, t.flatten() - x[m:end], delta[end:].clamp(-0.05, 0.05)))


class _Feasible:
    """Retain every initially covered camera, reporting pre-existing misses."""

    def __init__(self, g):
        xy, centers = (g[k].detach().cpu().numpy() for k in ("xy", "centers"))
        rooms, camera = (g[k].cpu().numpy() for k in ("room", "camera_room"))
        self.groups = []
        self.misses = 0
        for r in range(len(g["single"])):
            indices = (rooms == r).nonzero()[0]
            polygon = Polygon(xy[indices])
            covered = []
            for c in centers[camera == r]:
                point = Point(c)
                if polygon.covers(point):
                    covered.append(point)
                else:
                    self.misses += 1
            self.groups.append((indices, covered))

    def __call__(self, xy):
        points = xy.detach().cpu().numpy()
        for indices, cameras in self.groups:
            p = Polygon(points[indices])
            if not p.is_valid or p.area <= 1e-8 or not p.exterior.is_ccw:
                return False
            if any(not p.covers(c) for c in cameras):
                return False
        return True


def _wall(state, g, pred, xy, n, jac):
    i, j = g["wall_pairs"].unbind(-1)
    # Use the bisector so reversing a pair leaves the signed gap unchanged.
    normal = _unit(n[i] - n[j])
    mid = (xy + xy[state.next]) * 0.5
    jm = (jac + jac[state.next]) * 0.5
    gap = _dot(mid[j] - mid[i], normal)
    row = _project(normal, jm[j] - jm[i])
    if state.angle:
        dn = _turn(n) * state.multi[:, None]
        rot = _dot(_turn(normal), dn[i] - dn[j]) / (n[i] - n[j]).norm(dim=-1).clamp_min(1e-8)
        row = row.clone()
        row[:, -1] += rot * _dot(mid[j] - mid[i], _turn(normal))
    sigma = pred["wall_sigma"].clamp_min(1e-4)
    return (gap - pred["thickness"]) / sigma, row / sigma[:, None], pred["wall_prob"] / len(i)


def _portal(state, g, pred, xy, n, jac):
    host, rays, origin = g["portals"], g["rays"], g["origins"]
    a, b, normal = xy[host], xy[state.next[host]], n[host]
    cos = _dot(rays, normal[:, None])
    safe = cos.clamp_min(1e-5)
    distance = _dot(a - origin, normal)[:, None] / safe
    ends = origin[:, None] + distance[..., None] * rays
    loc = _dot(ends - a[:, None], _unit(b - a)[:, None])
    valid = (
        (cos > 1e-5) & (distance > 0) & (loc >= -1e-5) & (loc <= (b - a).norm(dim=-1)[:, None] + 1e-5)
    ).all(-1)
    left, right = g["portal_pairs"].unbind(-1)
    keep = valid[left] & valid[right] & (pred["portal_prob"] > 0)
    i, j = left[keep], right[keep]
    if not len(i):
        return None
    # Re-intersect both endpoint rays at every step. The wall moves, the
    # camera does not. Both endpoint coordinates use the same tangent.
    tangent = _turn(_unit(normal[i] - normal[j]))
    base = (origin[i] + origin[j]) * 0.5
    diff = ends - origin[:, None]
    jd = _project(normal, jac[host])[:, None] / safe[..., None]
    if state.angle:
        dn = _turn(normal) * state.multi[host, None]
        jd = jd.clone()
        jd[..., -1] += _dot(a[:, None] - ends, dn[:, None]) / safe
        rot = _dot(tangent, dn[i] - dn[j]) / (normal[i] - normal[j]).norm(dim=-1).clamp_min(1e-8)

    def side(k):
        points = origin[k, None] - base[:, None] + diff[k]
        uv = _dot(points, tangent[:, None])
        duv = _dot(rays[k], tangent[:, None])[..., None] * jd[k]
        if state.angle:
            duv[..., -1] += rot[:, None] * _dot(points, _turn(tangent)[:, None])
        width = uv[:, 1] - uv[:, 0]
        values = torch.stack((uv.mean(1), width.abs()), 1)
        rows = torch.stack((duv.mean(1), width.sign()[:, None] * (duv[:, 1] - duv[:, 0])), 1)
        return values, rows

    vi, ri = side(i)
    vj, rj = side(j)
    return (
        (vi - vj).flatten() / 0.10,
        (ri - rj).flatten(0, 1) / 0.10,
        pred["portal_prob"][keep].repeat_interleave(2) / len(i),
    )


@torch.no_grad()
def _contacts(state, pairs, xy):
    """Select interior samples and their closest finite segments by parity."""
    rooms, nxt = state.room, state.next
    before, after = pairs.unbind(-1)
    source = torch.cat((before, after))
    target = torch.cat((after, before))
    side, wall = (source[:, None] == rooms).nonzero(as_tuple=True)
    length = (xy[nxt[wall]] - xy[wall]).norm(dim=1)
    counts = (length / 0.10 - 1e-5).ceil().long().clamp_min(1)
    k = torch.arange(len(wall), device=xy.device).repeat_interleave(counts)
    starts = counts.cumsum(0) - counts
    fraction = (torch.arange(len(k), device=xy.device, dtype=xy.dtype) - starts[k] + 0.5) / counts[k]
    side, wall = side[k], wall[k]
    p = torch.lerp(xy[wall], xy[nxt[wall]], fraction[:, None].to(xy.dtype))
    count = torch.bincount(rooms, minlength=len(state.single))
    first = count.cumsum(0) - count
    ordered = rooms.argsort()
    result = []
    # Grouping by target representation avoids padding all Manhattan rings
    # to the 256 segments used by single-view stars.
    for group in (False, True):
        query = (state.single[target[side]] == group).nonzero(as_tuple=True)[0]
        if not len(query):
            continue
        cols = torch.arange(count[target[side[query]]].max(), device=p.device)
        for ids in query.split(max(1, 262144 // len(cols))):
            r = target[side[ids]]
            valid = cols < count[r, None]
            index = ordered[first[r, None] + cols * valid]
            a, b = xy[index], xy[nxt[index]]
            v, w = b - a, p[ids, None] - a
            # Crossing of a rightward horizontal ray, using a half-open y interval.
            cross = v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]
            crossing = (a[..., 1] > p[ids, None, 1]) != (b[..., 1] > p[ids, None, 1])
            inside = ((crossing & (cross * v[..., 1] > 0) & valid).sum(1) % 2).bool()
            t = (_dot(w, v) / _dot(v, v).clamp_min(1e-12)).clamp(0, 1)
            d2 = (w - t[..., None] * v).square().sum(-1).masked_fill(~valid, float("inf"))
            near, col = d2.min(1)
            ok = inside & (near > 0.03**2)
            result.append((ids[ok], index[ok, col[ok]]))
    if not result:
        return None
    ids, opposite = (torch.cat(arr) for arr in zip(*result))
    if not len(ids):
        return None
    return side[ids], wall[ids], fraction[ids].to(xy.dtype), opposite


def _overlap(state, g, pred, xy, jac):
    pairs = g["room_pairs"]
    selected = _contacts(state, pairs, xy)
    if selected is None:
        return None
    side, i, s, j = selected
    k = side % len(pairs)
    # Recompute the active point-to-segment distances with gradients. For
    # interior projections the tangential part of dq/dt cancels exactly.
    nxt = state.next
    p = torch.lerp(xy[i], xy[nxt[i]], s[:, None])
    edge = xy[nxt[j]] - xy[j]
    u = (_dot(p - xy[j], edge) / _dot(edge, edge).clamp_min(1e-12)).clamp(0, 1)
    q = xy[j] + u[:, None] * edge
    direction = _unit(p - q)
    distance = ((p - q).norm(dim=1) - 0.03) / 0.10
    jp = _project(direction, torch.lerp(jac[i], jac[nxt[i]], s[:, None, None])) / 0.10
    jq = -_project(direction, torch.lerp(jac[j], jac[nxt[j]], u[:, None, None])) / 0.10
    # The two block updates allocate the correction to the responsible room.
    # Identical full Jacobians here would cancel the learned share entirely.
    share = pred["share"][k]
    own = torch.where(side < len(pairs), share, 1.0 - share)
    weight = pred["conflict"][k] / len(k)
    return (distance.repeat(2), torch.cat((jp, jq)), torch.cat((weight * own, weight * (1.0 - own))))


def refine(graph, pred, steps=5, active="WPO", detach=False, release_angle=False):
    """Unroll damped robust normal equations with frozen direction by default.

    W, P and O select world-space wall gaps, portal alignment and overlap.
    The observation graph has CCW rings, one offset per multi-camera wall and
    a rigid translation per single-camera room. All lengths are in metres.
    """
    if detach:
        with torch.no_grad():
            return refine(graph, pred, steps, active, False, release_angle)
    xy = graph["xy"]
    terms = [
        fn
        for tag, field, fn in (
            ("W", "wall_pairs", _wall),
            ("P", "portal_pairs", _portal),
            ("O", "room_pairs", _overlap),
        )
        if tag in active and len(graph[field])
    ]
    if not terms or not steps:
        return dict(xy=xy, rejected=0, camera_misses=0)
    state = _State(graph, release_angle)
    feasible = _Feasible(graph)
    x = xy.new_zeros(state.size)
    sigma = pred["reliability"].clamp_min(1e-4)
    anchor = state.offsets / sigma[:, None]
    weight = xy.new_full((len(xy),), 1.0 / len(xy))
    damping = torch.eye(state.size, device=xy.device, dtype=xy.dtype) * 0.001
    rejected = 0
    for _ in range(steps):
        xy, n, jac = state.geometry(x)
        rows = [(anchor @ x, anchor, weight)]
        if _wall in terms:
            rows.append(_wall(state, graph, pred, xy, n, jac))
        if _portal in terms:
            rows.append(_portal(state, graph, pred, xy, n, jac))
        overlap = _overlap(state, graph, pred, xy, jac) if _overlap in terms else None
        rows.append(overlap)
        blocks = [b for b in rows if b is not None]
        if len(blocks) == 1 and not x.requires_grad and not bool(x.any()):
            break
        error, design, weights = [torch.cat(items) for items in zip(*blocks)]
        # IRLS for unit Huber transition. The residual and Jacobian both
        # remain differentiable through the five linear solves.
        w = weights / error.abs().clamp_min(1.0)
        jt = design.T * w
        delta = torch.linalg.solve(jt @ design + damping, -(jt @ error))
        delta = state.limit(x, delta)
        # The two ownership blocks each see the same physical depth. Test
        # their combined displacement before accepting a step. Otherwise the
        # two rooms can both correct the full penetration and oscillate.
        with torch.no_grad():
            shift = design @ delta
            if overlap is not None:
                size = len(overlap[0])
                both = shift[-size:].reshape(2, -1).sum(0)
                shift[-size:] = both.repeat(2)
            slope = (w * error) @ shift
            curvature = w @ shift.square()
        for fraction in (1.0, 0.5, 0.25, 0.125):
            if slope + 0.5 * fraction * curvature > 1e-8:
                continue
            candidate = x + fraction * delta
            trial = state.geometry(candidate)[0]
            if feasible(trial):
                x = candidate
                break
        else:
            rejected += 1
            break
    return dict(xy=state.geometry(x)[0], rejected=rejected, camera_misses=feasible.misses)
