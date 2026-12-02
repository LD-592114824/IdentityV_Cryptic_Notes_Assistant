from __future__ import annotations

import torch
import torch.nn.functional as F

from deep_learning.models.multitask_common import MultitaskSegformerOutput, known_bg_probability


def focal_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    pixel_weight: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
    ignore_index: int = 255,
) -> torch.Tensor:
    valid = (target != ignore_index) & (pixel_weight > 0)
    if not valid.any():
        return logits.sum() * 0.0

    safe_target = target.clamp(min=0, max=logits.shape[1] - 1)
    ce = F.cross_entropy(logits, safe_target, weight=class_weights, reduction="none")
    pt = torch.exp(-ce).clamp(0.0, 1.0)
    loss = ((1.0 - pt) ** gamma) * ce
    weights = pixel_weight.float() / 255.0
    return (loss[valid] * weights[valid]).sum() / weights[valid].sum().clamp_min(1.0)


def known_bg_tversky_loss(
    semantic_logits: torch.Tensor,
    visibility_logits: torch.Tensor,
    semantic_target: torch.Tensor,
    visibility_target: torch.Tensor,
    semantic_weight: torch.Tensor,
    visibility_weight: torch.Tensor,
    ignore_index: int = 255,
    alpha: float = 0.85,
    beta: float = 0.15,
) -> torch.Tensor:
    valid = (
        (semantic_target != ignore_index)
        & (visibility_target != ignore_index)
        & (semantic_weight > 0)
        & (visibility_weight > 0)
    )
    if not valid.any():
        return semantic_logits.sum() * 0.0

    prob = known_bg_probability(semantic_logits, visibility_logits)
    target = ((semantic_target == 0) & (visibility_target == 0)).float()
    weights = torch.minimum(semantic_weight, visibility_weight).float() / 255.0

    p = prob[valid]
    y = target[valid]
    w = weights[valid]
    tp = (p * y * w).sum()
    fp = (p * (1.0 - y) * w).sum()
    fn = ((1.0 - p) * y * w).sum()
    score = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    return 1.0 - score


def negative_focal(q: torch.Tensor, gamma: float = 2.0, eps: float = 1e-7) -> torch.Tensor:
    return -(q.clamp(0.0, 1.0) ** gamma) * torch.log((1.0 - q).clamp_min(eps))


def _weighted_mean(loss: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return loss.sum() * 0.0
    w = weight.float() / 255.0
    return (loss[mask] * w[mask]).sum() / w[mask].sum().clamp_min(1.0)


def known_bg_gated_risk_loss(
    semantic_logits: torch.Tensor,
    visibility_logits: torch.Tensor,
    semantic_target: torch.Tensor,
    visibility_target: torch.Tensor,
    semantic_weight: torch.Tensor,
    visibility_weight: torch.Tensor,
    ignore_index: int = 255,
    negative_gamma: float = 2.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    sem_prob = torch.softmax(semantic_logits, dim=1)
    vis_prob = torch.softmax(visibility_logits, dim=1)
    p_bg = sem_prob[:, 0]
    p_clear = vis_prob[:, 0]

    pos = (
        (semantic_target == 0)
        & (visibility_target == 0)
        & (semantic_weight > 0)
        & (visibility_weight > 0)
    )
    structure_neg = (semantic_target == 1) & (semantic_weight > 0)
    fog_neg = (visibility_target == 2) & (visibility_weight > 0)
    transition_neg = (visibility_target == 1) & (visibility_weight > 0)

    q_pos = p_bg * p_clear
    pos_loss = -torch.log(q_pos.clamp_min(eps))
    pos_weight = torch.minimum(semantic_weight, visibility_weight)

    q_structure = p_bg * p_clear.detach()
    structure_loss = negative_focal(q_structure, negative_gamma, eps)

    q_fog = p_bg.detach() * p_clear
    fog_loss = negative_focal(q_fog, negative_gamma, eps)

    q_transition = p_bg.detach() * p_clear
    transition_loss = negative_focal(q_transition, negative_gamma, eps)

    return (
        0.25 * _weighted_mean(pos_loss, pos, pos_weight)
        + 0.25 * _weighted_mean(structure_loss, structure_neg, semantic_weight)
        + 0.35 * _weighted_mean(fog_loss, fog_neg, visibility_weight)
        + 0.15 * _weighted_mean(transition_loss, transition_neg, visibility_weight)
    )


def clear_nonclear_loss(
    visibility_logits: torch.Tensor,
    visibility_target: torch.Tensor,
    visibility_weight: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
    valid = (visibility_target != ignore_index) & (visibility_weight > 0)
    if not valid.any():
        return visibility_logits.sum() * 0.0
    clear_logit = visibility_logits[:, 0] - torch.logsumexp(visibility_logits[:, 1:], dim=1)
    target = (visibility_target == 0).float()
    bce = F.binary_cross_entropy_with_logits(clear_logit, target, reduction="none")
    return _weighted_mean(bce, valid, visibility_weight)


def multitask_loss(
    outputs: MultitaskSegformerOutput,
    batch: dict[str, torch.Tensor],
    semantic_class_weights: list[float] | tuple[float, ...] = (1.0, 1.0),
    visibility_class_weights: list[float] | tuple[float, ...] = (1.0, 1.5, 1.0),
    semantic_focal_gamma: float = 2.0,
    visibility_focal_gamma: float = 2.0,
    semantic_loss_weight: float = 0.35,
    visibility_loss_weight: float = 0.35,
    known_bg_weight: float = 0.30,
    known_bg_loss_type: str = "tversky",
    known_bg_negative_gamma: float = 2.0,
    clear_nonclear_loss_weight: float = 0.0,
    known_bg_tversky_alpha: float = 0.85,
    known_bg_tversky_beta: float = 0.15,
    ignore_index: int = 255,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = outputs.semantic_logits.device
    sem_weights = torch.tensor(semantic_class_weights, device=device, dtype=torch.float32)
    vis_weights = torch.tensor(visibility_class_weights, device=device, dtype=torch.float32)
    semantic = focal_cross_entropy(
        outputs.semantic_logits,
        batch["semantic_label"].long(),
        batch["semantic_weight"],
        sem_weights,
        semantic_focal_gamma,
        ignore_index,
    )
    visibility = focal_cross_entropy(
        outputs.visibility_logits,
        batch["visibility_label"].long(),
        batch["visibility_weight"],
        vis_weights,
        visibility_focal_gamma,
        ignore_index,
    )
    if known_bg_loss_type == "gated_risk":
        known_bg = known_bg_gated_risk_loss(
            outputs.semantic_logits,
            outputs.visibility_logits,
            batch["semantic_label"].long(),
            batch["visibility_label"].long(),
            batch["semantic_weight"],
            batch["visibility_weight"],
            ignore_index,
            float(known_bg_negative_gamma),
        )
    else:
        known_bg = known_bg_tversky_loss(
            outputs.semantic_logits,
            outputs.visibility_logits,
            batch["semantic_label"].long(),
            batch["visibility_label"].long(),
            batch["semantic_weight"],
            batch["visibility_weight"],
            ignore_index,
            float(known_bg_tversky_alpha),
            float(known_bg_tversky_beta),
        )
    clear_nonclear = clear_nonclear_loss(
        outputs.visibility_logits,
        batch["visibility_label"].long(),
        batch["visibility_weight"],
        ignore_index,
    )
    total = (
        float(semantic_loss_weight) * semantic
        + float(visibility_loss_weight) * visibility
        + float(known_bg_weight) * known_bg
        + float(clear_nonclear_loss_weight) * clear_nonclear
    )
    parts = {
        "loss": float(total.detach().cpu()),
        "semantic_loss": float(semantic.detach().cpu()),
        "visibility_loss": float(visibility.detach().cpu()),
        "known_bg_loss": float(known_bg.detach().cpu()),
        "clear_nonclear_loss": float(clear_nonclear.detach().cpu()),
    }
    return total, parts
