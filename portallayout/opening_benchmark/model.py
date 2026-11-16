"""Controlled visual-only head and ignore-aware opening supervision."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .circular import CircularInterval, overlap_length
from .semantics import closed_door, target_instance, unknown_target


class VisualOnlyOpeningHead(nn.Module):
    """Same feature/context pathway as A, without explicit depth or prior."""
    def __init__(self, feature_dim, hidden_dim=128, kernel_size=5):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd integer")
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.input_projection = nn.Conv1d(feature_dim, hidden_dim, kernel_size=1)
        self.context = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=0)
        self.output = nn.Conv1d(hidden_dim, 2, kernel_size=1)
        self.kernel_padding = kernel_size // 2
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, enclosed_depth=None, extended_depth=None):
        if features.ndim != 3:
            raise ValueError("features must have shape [B, N, C]")
        x = self.feature_norm(features).transpose(1, 2)
        x = F.gelu(self.input_projection(x))
        x = F.pad(x, (self.kernel_padding, self.kernel_padding), mode="circular")
        x = F.gelu(self.context(x))
        logits = self.output(x)[:, 0]
        return {"opening_logits": logits, "opening_probability": torch.sigmoid(logits)}


def _covered_tokens(interval, n):
    # Any positive overlap prevents very narrow labeled instances disappearing.
    result = np.zeros(n, dtype=bool)
    for token in range(n):
        cell = CircularInterval.from_tokens(token, token, n)
        result[token] = overlap_length(interval, cell) > 1e-12
    return result


def supervised_tokens(label, token_count):
    """Return union target and valid mask without inventing negative labels."""
    if type(token_count) is not int or token_count < 2:
        raise ValueError("token_count must be an integer >= 2")
    target = np.zeros(token_count, dtype=np.float32)
    valid = np.full(token_count, label.get("annotation_complete") == "confirmed", dtype=bool)
    unknown = np.zeros(token_count, dtype=bool)
    positive = np.zeros(token_count, dtype=bool)
    known_closed = np.zeros(token_count, dtype=bool)
    for item in label.get("instances", []):
        if item.get("review_status") == "rejected":
            continue
        mask = _covered_tokens(CircularInterval.from_record(item), token_count)
        if target_instance(item):
            positive |= mask
        elif closed_door(item):
            known_closed |= mask
        elif unknown_target(item):
            unknown |= mask
    valid[known_closed] = True
    valid[unknown] = False
    valid[positive] = True
    target[positive] = 1.0
    return target, valid


def raw_zind_supervised_tokens(label, token_count):
    """Use projected ZInD doors/openings, without changing review state."""
    if label.get("label_source") != "zind_layout_raw_projected_not_human_verified" or label.get("source_issues"):
        raise ValueError("raw ZInD supervision requires valid projected annotation")
    if type(token_count) is not int or token_count < 2:
        raise ValueError("invalid token count")
    target = np.zeros(token_count, dtype=np.float32)
    starts = np.arange(token_count, dtype=np.float64) / token_count
    ends = (np.arange(token_count, dtype=np.float64) + 1) / token_count
    for item in label.get("instances", []):
        if item.get("category") not in ("door", "opening"):
            continue
        interval = CircularInterval.from_record(item)
        for start, end in interval.pieces():
            target[np.minimum(ends, end) - np.maximum(starts, start) > 1e-12] = 1.0
    return target, np.ones(token_count, dtype=bool)


def masked_opening_loss(logits, target, valid, pos_weight=2.5, tversky_weight=0.5,
                        tversky_alpha=0.3, tversky_beta=0.7, eps=1e-6):
    if logits.ndim != 2 or target.shape != logits.shape or valid.shape != logits.shape:
        raise ValueError("logits, target and valid must have shape [B, N]")
    if not torch.isfinite(logits).all() or not torch.isfinite(target).all():
        raise ValueError("nonfinite logits or target")
    if ((target < 0) | (target > 1)).any():
        raise ValueError("target must be in [0, 1]")
    if min(pos_weight, tversky_alpha, tversky_beta, eps) <= 0 or tversky_weight < 0:
        raise ValueError("invalid loss parameters")
    mask = valid.to(device=logits.device, dtype=logits.dtype)
    count = mask.sum()
    if count.item() == 0:
        raise ValueError("batch contains no confirmed supervision")
    target = target.to(device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none",
                    pos_weight=logits.new_tensor(float(pos_weight)))
    bce = (bce * mask).sum() / count
    p = torch.sigmoid(logits)
    tp = (p * target * mask).sum(dim=1)
    fp = (p * (1 - target) * mask).sum(dim=1)
    fn = ((1 - p) * target * mask).sum(dim=1)
    sample_valid = mask.sum(dim=1) > 0
    tversky = (1 - (tp + eps) / (tp + tversky_alpha * fp + tversky_beta * fn + eps))[sample_valid].mean()
    return {"loss_total": bce + tversky_weight * tversky, "loss_bce": bce,
            "loss_tversky": tversky, "supervised_tokens": int(count.item())}
