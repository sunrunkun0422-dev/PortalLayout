"""Sparse typed graph attention and constraints in metres. No label inputs."""

import math
import torch
from torch import nn
from portallayout.datasets.floor_relations import DIMS

TYPES = ("room", "wall", "portal")


def mlp(n, out, hidden=128):
    return nn.Sequential(nn.Linear(n, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, out))


def _sum(values, ids, size):
    return values.new_zeros((size, *values.shape[1:])).index_add(0, ids, values)


class Attention(nn.Module):
    """Sparse attention normalised over incident edges for each destination."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(128, 384)
        self.edge = nn.Linear(64, 132)
        self.out = nn.Sequential(nn.Linear(128, 128), nn.Dropout(0.1))
        self.norm = nn.LayerNorm(128)

    def forward(self, x, links, attr):
        if not links.numel():
            return x
        src, dst = links.T
        q, k, v = self.qkv(x).view(len(x), 3, 4, 32).unbind(1)
        edge = self.edge(attr)
        logits = (q[dst] * k[src]).sum(-1) / math.sqrt(32.0) + edge[:, :4]
        w = logits.clamp(-12, 12).exp()
        w = w / _sum(w, dst, len(x))[dst]
        msg = w[..., None] * (v[src] + edge[:, 4:].reshape(-1, 4, 32))
        updated = self.norm(x + self.out(_sum(msg, dst, len(x)).reshape_as(x)))
        received = _sum(w, dst, len(x)).sum(-1) > 0
        return torch.where(received[:, None], updated, x)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ff = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128)
        )

    def forward(self, x, inside, cross, propagate):
        if propagate:
            x = self.attn(x, *inside)
            x = self.attn(x, *cross)
            x = self.attn(x, inside[0].flip(-1), inside[1])
        return x + self.ff(x)


def symmetric(g, t):
    e = g[t + "_pair_features"]
    if t == "wall":
        return e[:, [0, 1, 2, 4, 3, 6, 5]]
    if t == "room":
        return e[:, [0, 1, 3, 2, 4]]
    return e


def portal_distribution(g, logits, dust):
    """Bidirectional assignment with a learned null alternative per opening."""
    pairs = g["portal_pairs"]
    weight = logits.clamp(-15, 15).exp()
    null = dust.clamp(-15, 15).exp()
    denom = null + _sum(weight.repeat_interleave(2), pairs.flatten(), len(null))
    prob = weight[:, None] / denom[pairs]
    # The CUDA 11 / torch 1.12 prod reduction attempts an unsupported JIT
    # target on Ada GPUs. Every candidate has exactly two directions.
    score = (prob[:, 0] * prob[:, 1]).clamp_min(1.0e-30).sqrt()
    return dict(
        portal_score=score,
        portal_direction=prob,
        no_match=null / denom,
        portal_prob=torch.where((prob > 0.5).all(1), score, torch.zeros_like(score)),
    )


class FloorRelations(nn.Module):
    def __init__(self, propagate=True):
        super().__init__()
        self.propagate = propagate
        self.nodes = nn.ModuleDict({t: mlp(DIMS[t + "_features"], 128) for t in TYPES})
        self.edges = nn.ModuleDict({t: mlp(DIMS[t + "_pair_features"], 64, 64) for t in TYPES})
        self.visual = nn.ModuleDict(
            {t: nn.Linear(n, 128, bias=False) for t, n in (("room", 32), ("wall", 34))}
        )
        self.local = nn.Parameter(torch.zeros(2, 64))
        self.layers = nn.ModuleList([Layer() for _ in range(3)])
        self.heads = nn.ModuleDict({t: mlp(320, n) for t, n in zip(TYPES, (2, 3, 1))})
        self.dust = nn.Linear(128, 1)
        self.reliability = nn.Linear(128, 1)

    def forward(self, g):
        chunks = [self.nodes[t](g[t + "_features"].asinh()) for t in TYPES]
        for i, t in enumerate(("room", "wall")):
            if t + "_visual" in g:
                chunks[i] = chunks[i] + self.visual[t](g[t + "_visual"].asinh())
        r, w, p = map(len, chunks)
        x = torch.cat(chunks)
        walls = torch.stack((torch.arange(w, device=x.device) + r, g["room"]), 1)
        portals = torch.stack((torch.arange(p, device=x.device) + r + w, g["portals"] + r), 1)
        inside = (
            torch.cat((portals, walls)),
            torch.cat((self.local[0].expand(p, -1), self.local[1].expand(w, -1))),
        )
        links, enc, attrs = [], {}, []
        for t, offset in zip(TYPES, (0, r, r + w)):
            pair = g[t + "_pairs"] + offset
            enc[t] = (
                self.edges[t](g[t + "_pair_features"].asinh()),
                self.edges[t](symmetric(g, t).asinh()),
            )
            links.extend((pair, pair.flip(1)))
            attrs.extend(enc[t])
        cross = torch.cat(links), torch.cat(attrs)
        for layer in self.layers:
            x = layer(x, inside, cross, self.propagate)
        scores = {}
        for t, features in zip(TYPES, x.split((r, w, p))):
            a, b = g[t + "_pairs"].T
            left, right = features[a], features[b]
            ab = self.heads[t](torch.cat((left, right, enc[t][0]), 1))
            ba = self.heads[t](torch.cat((right, left, enc[t][1]), 1))
            scores[t] = 0.5 * (ab + ba)
            if t == "room":
                share = ((ab[:, 1] - ba[:, 1]) * 0.5).sigmoid()
        wall = scores["wall"]
        result = dict(
            reliability=0.02 + 0.48 * self.reliability(x[r : r + w]).flatten().sigmoid(),
            wall_prob=wall[:, 0].sigmoid(),
            thickness=0.5 * wall[:, 1].sigmoid(),
            wall_sigma=0.02 + 0.48 * wall[:, 2].sigmoid(),
            conflict=scores["room"][:, 0].sigmoid(),
            share=share,
        )
        result.update(
            portal_distribution(g, scores["portal"].flatten(), self.dust(x[r + w :]).flatten())
        )
        return result


def constraints(g, pred, mode="learned", thickness=0.12):
    """All arms use the same candidate sets. Fixed gates have no label dependency."""
    if mode == "learned":
        return pred
    out = pred.copy()
    fixed = mode == "fixed"
    if fixed or mode == "weights":
        gap = g["wall_pair_features"][:, 0]
        out["wall_prob"] = ((gap >= -0.4) & (gap <= 0.5)).to(gap.dtype)
        out["conflict"] = (g["room_pair_features"][:, 1] > 0).to(gap.dtype)
        d, c, w = g["portal_pair_features"][:, :3].T
        out.update(
            portal_distribution(g, 3.0 - (d + c + w) / 0.35, torch.zeros_like(g["origins"][:, 0]))
        )
    if fixed or mode == "relations":
        for key, value in [
            ("thickness", thickness),
            ("wall_sigma", 0.1),
            ("share", 0.5),
            ("reliability", 0.1),
        ]:
            out[key] = torch.full_like(out[key], value)
    if mode in ("equal", "half"):
        key, val = ("share", 0.5) if mode == "half" else ("reliability", 0.1)
        out[key] = torch.full_like(out[key], val)
    if mode not in ("fixed", "weights", "relations", "equal", "half"):
        raise ValueError(mode)
    return out
