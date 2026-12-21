"""Additional frozen RGB descriptors for the visual graph ablation."""

import numpy as np
import torch

from portallayout.datasets.floor_relations import _hits, frame


def augment(graph, views):
    """Pool each distinct camera once, in graph order, without altering graph.

    Wall channels 0:32 average visible column descriptors. Channels 32:34
    measure the mean and peak of the periodic descriptor gradient (RMS across
    channels), an edge proxy distinct from the solver's RGB reprojection cost.
    """
    xy = graph["xy"].detach().cpu().numpy().astype(float)
    rooms = graph["room"].detach().cpu().numpy()
    wall_visual = np.zeros((len(xy), 34))
    room_visual = np.zeros((len(graph["keys"]), 32))
    counts = np.zeros(len(xy))
    for r, key in enumerate(graph["keys"]):
        idx = np.flatnonzero(rooms == r)
        t, n, length = frame(xy[idx])
        seen = set()
        for view in views.get(key, ()):
            oid = view["observation_id"]
            if oid in seen:
                raise ValueError("Repeated observation_id in visual input")
            seen.add(oid)
            columns = np.asarray(view["visual"], np.float32)
            room_visual[r] += columns.mean(axis=0)
            delta = columns - np.roll(columns, 1, axis=0)
            grad = np.sqrt(np.mean(delta**2, axis=1))
            host, _ = _hits(
                xy[idx],
                t,
                n,
                length,
                np.asarray(view["center"], float),
                np.asarray(view["rays"], float),
            )
            valid = host >= 0
            ids = idx[host[valid]]
            np.add.at(wall_visual[:, :32], ids, columns[valid])
            np.add.at(wall_visual[:, 32], ids, grad[valid])
            np.maximum.at(wall_visual[:, 33], ids, grad[valid])
            np.add.at(counts, ids, 1.0)
        if seen:
            room_visual[r] /= len(seen)
    wall_visual[:, :33] /= np.maximum(1.0, counts[:, None])
    return dict(
        graph,
        wall_visual=torch.as_tensor(wall_visual, device=graph["xy"].device, dtype=torch.float32),
        room_visual=torch.as_tensor(room_visual, device=graph["xy"].device, dtype=torch.float32),
    )
