from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from deep_learning.models.segformer_multitask_5ch import (
    MultitaskSegformerOutput,
    adapt_first_patch_conv_to_5ch,
    known_bg_probability,
)
from deep_learning.multitask_losses import known_bg_gated_risk_loss, known_bg_tversky_loss, multitask_loss
from deep_learning.multitask_metrics import known_bg_binary_metrics


def test_patch_embedding_adaptation_preserves_rgb_and_initializes_extra_channels() -> None:
    conv = nn.Conv2d(3, 4, kernel_size=3, stride=2, padding=1, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.arange(conv.weight.numel()).reshape_as(conv.weight).float())
        conv.bias.copy_(torch.arange(4).float())
    segformer = SimpleNamespace(stages=[SimpleNamespace(patch_embeddings=SimpleNamespace(proj=conv))])

    old = conv.weight.detach().clone()
    adapt_first_patch_conv_to_5ch(segformer)
    new = segformer.stages[0].patch_embeddings.proj

    assert new.in_channels == 5
    torch.testing.assert_close(new.weight[:, :3], old)
    torch.testing.assert_close(new.weight[:, 3], old.mean(dim=1) * 0.1)
    torch.testing.assert_close(new.weight[:, 4], old.mean(dim=1) * 0.1)
    torch.testing.assert_close(new.bias, conv.bias)


def test_known_bg_probability_multiplies_bg_and_clear() -> None:
    sem_logits = torch.tensor([[[[2.0]], [[0.0]]]])
    vis_logits = torch.tensor([[[[3.0]], [[0.0]], [[0.0]]]])
    prob = known_bg_probability(sem_logits, vis_logits)
    expected = torch.softmax(sem_logits, dim=1)[:, 0] * torch.softmax(vis_logits, dim=1)[:, 0]
    torch.testing.assert_close(prob, expected)


def test_multitask_loss_ignores_255_pixels() -> None:
    outputs = MultitaskSegformerOutput(
        semantic_logits=torch.randn(1, 2, 2, 2, requires_grad=True),
        visibility_logits=torch.randn(1, 3, 2, 2, requires_grad=True),
    )
    batch = {
        "semantic_label": torch.tensor([[[0, 1], [255, 255]]]),
        "semantic_weight": torch.tensor([[[255.0, 255.0], [0.0, 0.0]]]),
        "visibility_label": torch.tensor([[[0, 2], [1, 255]]]),
        "visibility_weight": torch.tensor([[[255.0, 255.0], [180.0, 0.0]]]),
    }
    loss, parts = multitask_loss(outputs, batch)
    assert loss.requires_grad
    assert parts["semantic_loss"] >= 0.0
    assert parts["visibility_loss"] >= 0.0
    assert parts["known_bg_loss"] >= 0.0


def test_known_bg_loss_returns_zero_without_valid_pixels() -> None:
    sem_logits = torch.randn(1, 2, 2, 2, requires_grad=True)
    vis_logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    label = torch.full((1, 2, 2), 255)
    weight = torch.zeros((1, 2, 2))
    loss = known_bg_tversky_loss(sem_logits, vis_logits, label, label, weight, weight)
    assert loss.item() == 0.0


def test_gated_known_bg_loss_uses_fog_and_transition_as_negatives() -> None:
    sem_logits = torch.tensor([[[[3.0, 3.0]], [[-3.0, -3.0]]]], requires_grad=True)
    vis_logits = torch.tensor([[[[3.0, 3.0]], [[-3.0, -3.0]], [[-3.0, -3.0]]]], requires_grad=True)
    sem = torch.full((1, 1, 2), 255)
    vis = torch.tensor([[[2, 1]]])
    sem_w = torch.zeros((1, 1, 2))
    vis_w = torch.full((1, 1, 2), 255.0)

    loss = known_bg_gated_risk_loss(sem_logits, vis_logits, sem, vis, sem_w, vis_w)
    loss.backward()

    assert loss.item() > 0.0
    assert vis_logits.grad is not None
    assert vis_logits.grad.abs().sum() > 0.0
    assert sem_logits.grad is not None
    assert sem_logits.grad.abs().sum() == 0.0


def test_known_bg_metrics_count_fog_transition_negatives_with_semantic_ignore() -> None:
    outputs = MultitaskSegformerOutput(
        semantic_logits=torch.tensor([[[[5.0, 5.0, 5.0]], [[0.0, 0.0, 0.0]]]]),
        visibility_logits=torch.tensor([[[[5.0, 5.0, 5.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]]),
    )
    batch = {
        "semantic_label": torch.tensor([[[0, 255, 255]]]),
        "semantic_weight": torch.tensor([[[255.0, 0.0, 0.0]]]),
        "visibility_label": torch.tensor([[[0, 2, 1]]]),
        "visibility_weight": torch.tensor([[[255.0, 255.0, 255.0]]]),
    }

    metrics = known_bg_binary_metrics(outputs, batch, threshold=0.5)

    assert metrics["known_bg_recall"] == 1.0
    assert metrics["known_bg_precision"] == 1.0 / 3.0
    assert metrics["known_bg_fpr"] == 1.0
