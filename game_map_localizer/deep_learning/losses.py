from __future__ import annotations
import torch
import torch.nn.functional as F


def focal_ce(logits, target, weight, gamma=2.0):
    valid = (target != 255) & (weight > 0)
    if not valid.any(): return logits.sum() * 0
    safe = target.clamp(0, 1).long()
    ce = F.cross_entropy(logits, safe, reduction="none")
    pt = torch.exp(-ce)
    return (((1 - pt) ** gamma) * ce * weight)[valid].mean()


def tversky_bg(logits, target, weight, alpha=0.8, beta=0.2):
    valid = (target != 255) & (weight > 0)
    if not valid.any(): return logits.sum() * 0
    p = torch.softmax(logits, dim=1)[:, 1]
    y = (target == 1).float()
    w = weight.float() * valid.float()
    tp = (p * y * w).sum(); fp = (p * (1-y) * w).sum(); fn = ((1-p) * y * w).sum()
    return 1 - tp / (tp + alpha * fp + beta * fn + 1e-6)


def combined_loss(logits, target, weight):
    return 0.60 * focal_ce(logits, target, weight) + 0.40 * tversky_bg(logits, target, weight)
