"""Fixed-topology metric wall refinement from frozen panoramic predictions.

A room has a rotation about its camera centroid and one offset per finite
Manhattan segment. Reassign returns and visible edge samples every iteration.
The normal equations stay room-local even for an area with a shared azimuth.
"""
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from portallayout.continuation import inputs, verify

PI = np.pi
SAMPLES = 32


@lru_cache(maxsize=1)
def _height_prior():
    path = inputs.dataset.PROJECT / "experiments/unified_evaluation_protocol/config/protocol.json"
    return inputs.read(path)["height_m"]


def prepare(obs, rgb, cameras):
    """Grayscale ERP images and world-to-camera matrices in observation order.

    Positive camera X points right, Y points down and Z points forward.
    Stanford poses use their published rotation after undoing mirrored world X.
    """
    gray = np.stack([cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY) for image in rgb])
    if "camera_rt_matrix" in cameras[0]:
        rotation = np.asarray([c["camera_rt_matrix"] for c in cameras], float)[:, :3, :3]
        rotation = rotation * [-1., 1., 1.]
        return dict(gray=gray, rotation=rotation, u0=np.full(len(cameras), .5),
                    z=np.asarray([c["center_xyz_m"][2] for c in cameras]))
    rays = np.asarray(obs["rays"], float)
    sign = np.sign(np.linalg.det(rays[:, :2]))
    forward = rays[:, 0] / np.linalg.norm(rays[:, 0], axis=1, keepdims=True)
    rotation = np.zeros((len(cameras), 3, 3))
    rotation[:, 0, :2] = forward[:, ::-1] * sign[:, None] * [-1., 1.]
    rotation[:, 1, 2] = -1.
    rotation[:, 2, :2] = forward
    return dict(gray=gray, rotation=rotation, u0=np.full(len(cameras), .5/rays.shape[1]),
                height=np.asarray([c["camera_height_m"] for c in cameras], float))


def _project(edges, view, delta, shift=False):
    """Return ERP pixel-centre coordinates and d(pixel)/d(world)."""
    h, w = edges["gray"].shape[1:]
    rotation = edges["rotation"][view]
    x, y, z = np.einsum("nij,nj->ni", rotation, delta).T
    h2 = np.maximum(x*x + z*z, 1e-14)
    radius = np.sqrt(h2)
    u = (edges["u0"][view] + np.arctan2(x, z)/(2*PI) + (.25 if shift else 0.)) * w - .5
    v = (.5 + np.arctan2(y, radius)/PI) * h - .5
    du = (z[:, None]*rotation[:, 0] - x[:, None]*rotation[:, 2]) * (w/(2*PI*h2))[:, None]
    dv = (h2[:, None]*rotation[:, 1] -
          (x[:, None]*rotation[:, 0] + z[:, None]*rotation[:, 2])*y[:, None])
    dv *= (h/(PI*radius*(h2+y*y)))[:, None]
    return u, v, du, dv


def _pixels(images, view, u, v):
    """Periodic bilinear interpolation with exact local image derivatives."""
    h, w = images.shape[1:]
    left = np.floor(u).astype(int)
    row = np.clip(v, 0, h-1)
    top = np.minimum(row.astype(int), h-2)
    a, b = u-left, row-top
    right, left = (left+1) % w, left % w
    aa = images[view, top, left].astype(float)
    ab = images[view, top, right].astype(float)
    ba = images[view, top+1, left].astype(float)
    bb = images[view, top+1, right].astype(float)
    horizontal = (ab-aa)*(1-b) + (bb-ba)*b
    vertical = ((ba-aa)*(1-a) + (bb-ab)*a) * (row == v)
    return (aa*(1-b) + ba*b + a*horizontal)/255., horizontal/255., vertical/255.


def _visible(centers, points, normals, offsets):
    """A target is visible if no finite segment hits its bearing strictly earlier."""
    delta = points[None, :, :] - centers[:, None, :]
    a, b = np.roll(offsets, 1), np.roll(offsets, -1)
    # Work one axis at a time so the dense temporary never spans all walls.
    visible = np.ones(delta.shape[:2], dtype=bool)
    for j in (0, 1):
        ids = np.flatnonzero(normals == j)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (offsets[ids] - centers[:, None, j, None]) / delta[:, :, j, None]
            side = centers[:, None, 1-j, None] + t * delta[:, :, 1-j, None]
        block = ((t > 0.) & (t < 1.-1e-7) & (side >= np.minimum(a[ids], b[ids])-1e-8)
                 & (side <= np.maximum(a[ids], b[ids])+1e-8))
        visible &= ~block.any(-1)
    return visible


def _edge_system(room, shift):
    """Linearise the sampled edge contrast with frozen local projected normals."""
    x, normals, edges = room.x, room.normals, room.edges
    rot = verify.radial._basis(x[0])
    offsets = x[1:1+len(normals)]
    ring = verify.radial._ring(normals, offsets)
    s = (np.arange(SAMPLES)+.5)/SAMPLES
    points = (ring[:, None] + (np.roll(ring,-1,axis=0)-ring)[:, None]*s[None, :, None]).reshape(-1,2)
    visible = _visible(room.centers @ rot, points, normals, offsets)
    view, idx = np.nonzero(visible)
    if not len(idx):
        return None
    # Give equal mass to visible walls, then views, then samples on a wall.
    count = visible.reshape(len(room.centers), -1, SAMPLES).sum(2)
    cameras = (count > 0).sum(0)
    usable = np.count_nonzero(cameras)
    wall = idx//SAMPLES
    weight = 1./(2*usable*cameras[wall]*count[view, wall])
    idx, view, wall, weight = [np.tile(v, 2) for v in (idx, view, wall, weight)]
    upper = np.arange(len(idx)) >= len(idx)//2
    xy = points[idx] @ rot.T
    height = x[-1] if room.height_fit else room.height
    delta = np.column_stack((xy-room.centers[view], height*upper-room.cam_z[view]))
    u, v, du, dv = _project(edges, view, delta, shift)
    # Project the local wall tangent. Its perpendicular in ERP pixel coordinates
    # defines the direction in which to compare dark and light sides.
    normal = normals[wall]
    tangent = rot.T[1-normal]
    ox = -np.einsum("ij,ij->i", dv[:, :2], tangent)
    oy = np.einsum("ij,ij->i", du[:, :2], tangent)
    scale = 2./np.maximum(np.hypot(ox,oy), 1e-12)
    ox *= scale
    oy *= scale
    plus, pu, pv = _pixels(edges["gray"], view, u+ox, v+oy)
    minus, mu, mv = _pixels(edges["gray"], view, u-ox, v-oy)
    diff = plus-minus
    # r²/2 = 1 - |I(+2px) - I(-2px)|, per sample.
    residual = np.sqrt(2*np.maximum(1.-np.abs(diff),1e-12))
    g = (pu-mu)[:, None]*du + (pv-mv)[:, None]*dv
    g *= (-np.sign(diff)/residual)[:, None]
    local = g[:, :2] @ rot
    row = np.arange(len(idx))
    jac = np.zeros((len(idx),len(x)))
    jac[:, 0] = g[:, 1]*xy[:, 0]-g[:, 0]*xy[:, 1]
    jac[row, 1+wall] = local[row,normal]
    t = s[idx % SAMPLES]
    jac[row, 1+(wall-1)%len(normals)] = (1-t)*local[row,1-normal]
    jac[row, 1+(wall+1)%len(normals)] = t*local[row,1-normal]
    if room.height_fit:
        jac[:, -1] = g[:, 2]*upper
    return jac.T @ (weight[:, None]*jac), jac.T @ (weight*residual)


def _mixture_gradient(d, log_mass, support, sigma):
    """d(-log mixture)/d(distance), using a stable responsibility normalizer."""
    delta = d[:, None] - support
    logits = log_mass - (.5/(sigma*sigma))*delta**2
    logits -= logits.max(axis=1, keepdims=True)
    gamma = np.exp(logits)
    return np.einsum("ij,ij->i", gamma, delta) / (gamma.sum(1)*sigma**2)


def _result(polygon, height, diagnostics):
    p = polygon.tolist()
    part = dict(polygon=p, floor_m=0., ceiling_m=height, height_m=height)
    return dict(status="ok", parts=[part], polygons=[p], diagnostics=diagnostics, **part)


class _Room:
    def __init__(self, item, mode, edge, sigma, height_fit):
        obs, initial = item["obs"], item["initial"]
        centers = np.asarray(obs["centers"],float)
        self.origin = centers.mean(0)
        self.centers = centers-self.origin
        self.stations = [Point(p) for p in self.centers]
        xy = np.asarray(initial["polygon"],float) - self.origin
        direction = np.roll(xy,-1,axis=0)-xy
        angle = np.arctan2(*direction[0, ::-1])
        rotation = verify.radial._basis(angle)
        normals = np.argmin(np.abs(direction @ rotation),axis=1)
        # Segment i joins vertex i to vertex i+1.
        offsets = (xy @ rotation)[np.arange(len(xy)), normals]
        self.normals = normals
        self.height = initial.get("height_m")
        self.edges = item.get("edges") if edge != "off" else None
        usable = self.height is not None and np.isfinite(self.height) and self.height>0.
        self.height_fit = height_fit and usable
        self.x0 = np.r_[angle, offsets, [self.height] if self.height_fit else []]
        self.x = self.x0.copy()
        self.reg = np.r_[.1, np.full(len(self.x)-1,.15)]**2
        self.edge = edge
        if edge != "off":
            if self.edges is None or not usable:
                raise ValueError("Missing images or initial height for edge refinement")
            if "z" in self.edges:
                z = self.edges["z"]
                self.cam_z = z-np.median(z)+_height_prior()
            else:
                self.cam_z = self.edges["height"]
        self.mode, self.sigma = mode, sigma
        self.depth = np.asarray(item["depth"],float).ravel()
        self.rays = np.asarray(obs["rays"],float).reshape(-1,2)
        self.camera = np.repeat(self.centers, obs["rays"].shape[1], axis=0)
        self.cap = 3*self.depth.max()+max(.4,.5*np.median(self.depth))
        if mode in ("full", "gaussian", "roll"):
            mass = np.asarray(item["mass"])
            support = np.asarray(item["support"])
            if mode == "roll":
                mass = np.roll(mass, mass.shape[1]//4, axis=1)
                support = np.roll(support, support.shape[1]//4, axis=1)
            support = support.reshape(len(self.depth),-1)
            mass = mass.reshape(support.shape)
            if mode == "gaussian":
                self.var = sigma**2 + np.sum(mass*(support-self.depth[:,None])**2, axis=1)
            else:
                self.support = support
                with np.errstate(divide="ignore"):
                    self.log_mass = np.log(mass.astype(float))

    def system(self, edge_weight):
        n = len(self.normals)
        hit, jac = verify.geometry._first_returns(self.x[:1+n],self.normals,
                                                 self.camera,self.rays,self.cap)
        if self.height_fit:
            jac = np.pad(jac,((0,0),(0,1)))
        err = hit - self.depth
        if self.mode in ("full","roll"):
            grad = _mixture_gradient(hit, self.log_mass, self.support, self.sigma)
            # Quadratic majorizer of the mixture at current responsibilities.
            precision = 1./self.sigma**2
        else:
            if self.mode == "point":
                precision = 1./(.2**2*np.hypot(1.,err/.2))
            elif self.mode == "single":
                precision = 1./self.sigma**2
            else:
                precision = 1./self.var
            grad = err*precision
        h = jac.T @ (jac*precision if np.isscalar(precision) else jac*precision[:,None])/len(err)
        g = jac.T @ grad/len(err)
        if self.edges is not None and edge_weight:
            edge_system = _edge_system(self,self.edge=="shift")
            if edge_system is not None:
                dh, dg = edge_system
                h += edge_weight*dh
                g += edge_weight*dg
        h.flat[::len(g)+1] += self.reg
        g += self.reg*(self.x-self.x0)
        return h,g

    def ring(self, x):
        return (verify.radial._ring(self.normals,x[1:1+len(self.normals)]) @
                verify.radial._basis(x[0]).T)

    def valid(self, x):
        if self.height_fit and x[-1] <= 0.:
            return False
        p = Polygon(self.ring(x))
        return p.is_valid and p.area>.01 and all(p.covers(c) for c in self.stations)

    def update(self, delta, hard):
        # Backtrack only for geometric feasibility. Keep the hard direction equal
        # even if one room cannot take the full wall-offset update.
        for alpha in (1.,.5,.25,.125):
            proposal = self.x + alpha*delta
            if hard:
                proposal[0] = self.x[0]+delta[0]
            if self.valid(proposal):
                self.x = proposal
                return
        if hard:
            self.x[0] += delta[0]


def _shared(rooms):
    return np.angle(np.mean([np.exp(4j*r.x[0]) for r in rooms]))/4.


def _hard_updates(systems):
    """Eliminate each room's offsets before solving for the single shared angle."""
    local = [np.linalg.solve(h[1:,1:], np.column_stack((g[1:],h[1:,0]))) for h,g in systems]
    curvature = sum(h[0,0]-h[0,1:] @ inv[:,1] for (h,_),inv in zip(systems,local))
    grad = sum(g[0]-h[0,1:] @ inv[:,0] for (h,g),inv in zip(systems,local))
    turn = -grad/curvature
    return [np.r_[turn, -inv[:,0]-inv[:,1]*turn] for inv in local]


def refine_group(items, mode="full", edge="off", axis="off", sigma=.2, edge_weight=.03,
                 axis_weight=.03, steps=5, optimize_height=False):
    """Refine fixed input rings together. Results preserve item order, including failures."""
    if mode not in ("point", "single", "gaussian", "full", "roll") or sigma<=0:
        raise ValueError("Invalid depth model")
    if edge not in ("off","real","shift") or axis not in ("off","soft","hard"):
        raise ValueError("Invalid image or direction mode")
    rooms, indices = [],[]
    out = [dict(status="refinement_failed", reason="Invalid geometry", polygons=[], parts=[])
           for _ in items]
    for i,item in enumerate(items):
        if item["initial"].get("status")!="ok":
            out[i] = item["initial"]
            continue
        try:
            room = _Room(item, mode, edge, sigma, optimize_height)
        except ValueError as error:
            out[i]["reason"] = str(error)
            continue
        rooms.append(room)
        indices.append(i)
    if not rooms:
        return out
    if axis == "hard":
        shared = _shared(rooms)
        for room in rooms:
            aligned = shared + np.rint((room.x[0]-shared)/(PI/2)) * (PI/2)
            room.x[0] = aligned
    for _ in range(steps):
        shared = _shared(rooms) if axis=="soft" else None
        systems = []
        for room in rooms:
            h,g = room.system(edge_weight)
            if axis == "soft":
                a = 2*(room.x[0]-shared)
                h[0,0] += 16*axis_weight*np.cos(a)**2
                g[0] += 4*axis_weight*np.sin(2*a)
            h.flat[::len(g)+1] *= 1.01
            systems.append((h,g))
        changes = (_hard_updates(systems) if axis=="hard" else
                   [np.linalg.solve(h,-g) for h,g in systems])
        for room,delta in zip(rooms,changes):
            room.update(delta, axis=="hard")
    for i,room in zip(indices,rooms):
        if room.valid(room.x):
            height = float(room.x[-1]) if room.height_fit else room.height
            out[i] = _result(room.ring(room.x)+room.origin, height,
                             dict(steps=steps,axes_deg=[float(np.degrees(room.x[0]))],
                                  edge=edge,axis=axis,mode=mode))
    return out


def rectangle(obs, depth):
    """One four-wall candidate from the union bounds in the observed Manhattan frame."""
    rays = np.asarray(obs["rays"],float)
    centers = np.asarray(obs["centers"],float)
    depth = np.asarray(depth,float)
    views = [dict(c=c,r=r,near=d) for c,r,d in zip(centers,rays,depth)]
    try:
        angle = np.angle(verify.radial._axes(views))/4.
    except ValueError as error:
        return dict(status="refinement_failed",reason=str(error),polygons=[],parts=[])
    rotation = verify.radial._basis(angle)
    q = (centers[:,None]+rays*depth[...,None]) @ rotation
    lo, hi = q.min(axis=(0,1)), q.max(axis=(0,1))
    xy = verify.radial._ring(np.array([0,1,0,1]),np.r_[lo,hi]) @ rotation.T
    ceiling = np.asarray(obs.get("ceiling",[]),float)
    good = ceiling[np.isfinite(ceiling) & (ceiling>0)]
    initial = _result(xy,float(np.median(good)) if len(good) else None,{})
    item = dict(obs=obs,depth=depth,initial=initial)
    return refine_group([item],mode="point",steps=18)[0]
