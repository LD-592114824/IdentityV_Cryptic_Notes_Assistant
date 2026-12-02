from __future__ import annotations

import numpy as np
import torch

from deep_learning.models.multitask_common import known_bg_probability


def _confusion(pred: np.ndarray, target: np.ndarray, valid: np.ndarray, classes: int) -> np.ndarray:
    conf = np.zeros((classes, classes), dtype=np.int64)
    if valid.any():
        encoded = target[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
        conf += np.bincount(encoded, minlength=classes * classes).reshape(classes, classes)
    return conf


def class_metrics_from_confusion(conf: np.ndarray) -> dict[str, float]:
    tp = np.diag(conf).astype(np.float64)
    pred = conf.sum(axis=0).astype(np.float64)
    target = conf.sum(axis=1).astype(np.float64)
    denom_iou = pred + target - tp
    iou = np.divide(tp, denom_iou, out=np.zeros_like(tp), where=denom_iou > 0)
    recall = np.divide(tp, target, out=np.zeros_like(tp), where=target > 0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    return {
        "miou": float(np.mean(iou)),
        "mean_recall": float(np.mean(recall)),
        "mean_precision": float(np.mean(precision)),
    }


def update_multitask_confusions(outputs, batch, semantic_conf: np.ndarray, visibility_conf: np.ndarray) -> None:
    sem_pred = outputs.semantic_logits.argmax(dim=1).detach().cpu().numpy().astype(np.uint8)
    vis_pred = outputs.visibility_logits.argmax(dim=1).detach().cpu().numpy().astype(np.uint8)
    sem_target = batch["semantic_label"].detach().cpu().numpy().astype(np.uint8)
    vis_target = batch["visibility_label"].detach().cpu().numpy().astype(np.uint8)
    sem_valid = (sem_target != 255) & (batch["semantic_weight"].detach().cpu().numpy() > 0)
    vis_valid = (vis_target != 255) & (batch["visibility_weight"].detach().cpu().numpy() > 0)
    semantic_conf += _confusion(sem_pred, sem_target, sem_valid, semantic_conf.shape[0])
    visibility_conf += _confusion(vis_pred, vis_target, vis_valid, visibility_conf.shape[0])


def known_bg_binary_metrics(outputs, batch, threshold: float = 0.5) -> dict[str, float]:
    prob = known_bg_probability(outputs.semantic_logits, outputs.visibility_logits).detach().cpu().numpy()
    sem = batch["semantic_label"].detach().cpu().numpy()
    vis = batch["visibility_label"].detach().cpu().numpy()
    sw = batch["semantic_weight"].detach().cpu().numpy()
    vw = batch["visibility_weight"].detach().cpu().numpy()
    target = (sem == 0) & (vis == 0) & (sw > 0) & (vw > 0)
    structure_neg = (sem == 1) & (sw > 0)
    fog_neg = (vis == 2) & (vw > 0)
    transition_neg = (vis == 1) & (vw > 0)
    valid = target | structure_neg | fog_neg | transition_neg
    if not valid.any():
        return {"known_bg_iou": 0.0, "known_bg_precision": 0.0, "known_bg_recall": 0.0, "known_bg_fpr": 0.0}
    pred = prob >= threshold
    tp = int((pred & target & valid).sum())
    fp = int((pred & ~target & valid).sum())
    fn = int((~pred & target & valid).sum())
    tn = int((~pred & ~target & valid).sum())
    return {
        "known_bg_iou": float(tp / max(tp + fp + fn, 1)),
        "known_bg_precision": float(tp / max(tp + fp, 1)),
        "known_bg_recall": float(tp / max(tp + fn, 1)),
        "known_bg_fpr": float(fp / max(fp + tn, 1)),
    }
