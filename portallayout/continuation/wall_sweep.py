"""Training-free RGB evidence for vertical layout hypotheses on level ZInD ERPs."""
import cv2
import numpy as np

GRID = np.arange(1, 65) * .25
HEIGHTS = {"narrow": np.linspace(1.3, 1.5, 5), "wide": np.linspace(.4, 2.4, 5)}


def project(points, center, rays, camera_height, heights, shape):
    """Project world XY and absolute height into ERP pixel-centre coordinates."""
    h, w = shape[:2]
    vec = points - center
    a, b = rays[:2]
    phi = np.arctan2(a[0]*vec[..., 1] - a[1]*vec[..., 0], vec @ a)
    col = .5/len(rays) + np.sign(np.linalg.det([a, b])) * phi/(2*np.pi)
    dist = np.linalg.norm(vec, axis=-1)
    angle = np.arctan2(heights-camera_height, dist[..., None])
    return ((col % 1)*w - .5).astype(np.float32), ((.5-angle/np.pi)*h - .5).astype(np.float32)


def sample(image, x, y, shift=0):
    x = np.broadcast_to(x[..., None]+shift, y.shape)
    # Horizontal wrap only. Elevation is clamped at the top and bottom pixels.
    return cv2.remap(image, x.reshape(len(x), -1),
                     y.clip(0, len(image)-1).reshape(len(y), -1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).reshape(*y.shape, 3)


def hypotheses(images, centers, rays, camera_heights):
    """Minimise mean absolute RGB difference, with identical budgets in all arms."""
    views, width = rays.shape[:2]
    heights = np.concatenate(list(HEIGHTS.values()))
    out = {k: [] for k in (*HEIGHTS, "wide_shift")}
    for i in range(views):
        xy = centers[i] + rays[i, :, None] * GRID[:, None]
        maps = [project(xy, centers[j], rays[j], camera_heights[j], heights, img.shape)
                for j, img in enumerate(images)]
        anchor = sample(images[i], *maps[i])
        costs = {k: np.zeros((width, len(GRID))) for k in out}
        for j, image in enumerate(images):
            if i == j:
                continue
            x, y = maps[j]
            other = sample(image, x, y)
            shifted = sample(image, x, y[..., 5:], image.shape[1]//4)
            diff = abs(other-anchor)
            costs["narrow"] += diff[..., :5, :].mean(axis=(-1, -2))
            costs["wide"] += diff[..., 5:, :].mean(axis=(-1, -2))
            costs["wide_shift"] += abs(shifted-anchor[..., 5:, :]).mean(axis=(-1, -2))
        for key in out:
            out[key].append(GRID[costs[key].argmin(axis=1)])
    return {k: np.stack(v) for k, v in out.items()}


def score(uid, predictions, data):
    views = len(predictions["wide"])
    gt = data["gt"][:views]
    valid = data["valid"][:views] & np.isfinite(gt) & (gt > 0)
    near, far = data["near"][:views], data["far"][:views]
    hard = valid & (abs(near-gt) > .25) & (abs(far-gt) > .25)
    for name, mask in (("valid", valid), ("both_wrong", hard),
                       ("both_wrong_small_gap", hard & (far-near < .5))):
        hits = {key: int(((abs(d-gt) <= .25) & mask).sum()) for key, d in predictions.items()}
        yield dict(uid=uid, views=views, group=name, n=int(mask.sum()), **hits)
