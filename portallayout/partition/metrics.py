"""Partition metrics on labelled rooms only. One correspondence per room."""
import numpy as np
import torch


def scores(pred, batch):
    """The mask-optimal permutation breaks ties by station accuracy.

    Camera-only permutation invariance is reported separately. Never use GT to
    change predictions, trigger a split, or remove unbalanced four-view draws.
    """
    if not batch["supervised"].all():
        raise ValueError("Partition quality needs verified two-region truth")
    logits = pred["region"].float()
    truth = batch["region"].bool()
    fg = logits.max(1).values > 0
    winner = logits.argmax(1)
    region = torch.stack([fg & (winner == i) for i in range(2)], 1)
    valid = batch["valid"] & (batch["membership"] >= 0)
    assignment = pred["camera"].argmax(-1)
    a, b = [], []
    for flip in (False, True):
        masks = region.flip(1) if flip else region
        inter = (masks & truth).sum((2, 3))
        union = (masks | truth).sum((2, 3))
        a.append((inter.float() / union.clamp_min(1)).mean(1))
        correct = ((assignment ^ int(flip)) == batch["membership"]) & valid
        b.append(correct.sum(1).float() / valid.sum(1).clamp_min(1))
    same = (a[0] > a[1]) | ((a[0] == a[1]) & (b[0] >= b[1]))
    camera = torch.where(same, b[0], b[1])
    exact = camera == 1
    errors = []
    for order in ((0, 1), (1, 0)):
        delta = pred["endpoints"][:, order] - batch["endpoints"]
        errors.append(delta.norm(dim=2).max(1).values)
    endpoint = torch.minimum(*errors)
    balanced = torch.stack([((batch["membership"] == i) & valid).sum(1) >= 2
                            for i in range(2)]).all(0)
    return dict(miou=torch.maximum(*a), camera=camera, exact=exact.float(),
                camera_only=torch.maximum(*b), endpoint_m=endpoint,
                balanced=balanced.float(), joint=(exact & (endpoint <= .25) & balanced).float())


def summarize(records):
    if not records:
        return {}
    result = {k: float(np.mean([row[k] for row in records])) for k in records[0]}
    result["median_endpoint_m"] = float(np.median([row["endpoint_m"] for row in records]))
    result["n"] = len(records)
    return result
