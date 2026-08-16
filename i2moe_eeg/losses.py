"""Task and weakly supervised interaction losses for EEG I2MoE."""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .regions import EXPERT_NAMES, NUM_INTERACTION_EXPERTS, NUM_REGIONS, REGION_NAMES


class MulticlassFocalLoss(nn.Module):
    """Two-class focal loss using the current seizure class weighting."""

    def __init__(self, positive_alpha: float = 0.85, gamma: float = 2.0) -> None:
        super().__init__()
        if not 0 <= positive_alpha <= 1:
            raise ValueError("positive_alpha must be in [0,1].")
        if gamma < 0:
            raise ValueError("gamma must be non-negative.")
        self.positive_alpha = float(positive_alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Expected two-class logits [B,2], got {tuple(logits.shape)}")
        targets = targets.long()
        log_probabilities = F.log_softmax(logits, dim=1)
        log_p_t = log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = log_p_t.exp()
        alpha_t = torch.where(
            targets == 1,
            torch.as_tensor(self.positive_alpha, device=logits.device, dtype=logits.dtype),
            torch.as_tensor(1.0 - self.positive_alpha, device=logits.device, dtype=logits.dtype),
        )
        return (-alpha_t * (1.0 - p_t).pow(self.gamma) * log_p_t).mean()


def task_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    kind: str,
    focal: MulticlassFocalLoss,
) -> torch.Tensor:
    if kind == "focal":
        return focal(logits, targets)
    if kind == "cross_entropy":
        return F.cross_entropy(logits, targets.long())
    raise ValueError(f"Unknown task loss: {kind!r}")


def interaction_losses(
    view_logits: torch.Tensor,
    triplet_margin: float = 1.0,
) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    """Compute the official classification interaction losses.

    Args:
        view_logits: ``[B, 7, 6, 2]``. View 0 is intact; view ``j+1``
            replaces region ``j`` with a random latent tensor.
        triplet_margin: Margin for each uniqueness expert.
    """

    expected_tail = (NUM_INTERACTION_EXPERTS, NUM_REGIONS + 1, 2)
    if view_logits.ndim != 4 or tuple(view_logits.shape[1:]) != expected_tail:
        raise ValueError(
            f"Expected view logits [B,{expected_tail[0]},{expected_tail[1]},2], "
            f"got {tuple(view_logits.shape)}."
        )
    if triplet_margin <= 0:
        raise ValueError("triplet_margin must be positive.")

    components: dict[str, torch.Tensor] = {}
    expert_losses: list[torch.Tensor] = []
    for expert_index, region_name in enumerate(REGION_NAMES):
        anchor = view_logits[:, expert_index, 0, :]
        negative = view_logits[:, expert_index, expert_index + 1, :]
        positive_losses = []
        for masked_region in range(NUM_REGIONS):
            if masked_region == expert_index:
                continue
            positive = view_logits[:, expert_index, masked_region + 1, :]
            positive_losses.append(
                F.triplet_margin_loss(
                    anchor,
                    positive,
                    negative,
                    margin=triplet_margin,
                    p=2,
                    eps=1e-7,
                    reduction="mean",
                )
            )
        uniqueness = torch.stack(positive_losses).mean()
        components[f"unique_{region_name}"] = uniqueness
        expert_losses.append(uniqueness)

    synergy_index = NUM_REGIONS
    synergy_anchor = view_logits[:, synergy_index, 0, :]
    synergy = torch.stack(
        [
            F.cosine_similarity(
                synergy_anchor,
                view_logits[:, synergy_index, masked_region + 1, :],
                dim=1,
                eps=1e-8,
            ).mean()
            for masked_region in range(NUM_REGIONS)
        ]
    ).mean()
    components[EXPERT_NAMES[synergy_index]] = synergy
    expert_losses.append(synergy)

    redundancy_index = NUM_REGIONS + 1
    redundancy_anchor = view_logits[:, redundancy_index, 0, :]
    redundancy = torch.stack(
        [
            (
                1.0
                - F.cosine_similarity(
                    redundancy_anchor,
                    view_logits[:, redundancy_index, masked_region + 1, :],
                    dim=1,
                    eps=1e-8,
                )
            ).mean()
            for masked_region in range(NUM_REGIONS)
        ]
    ).mean()
    components[EXPERT_NAMES[redundancy_index]] = redundancy
    expert_losses.append(redundancy)

    total = torch.stack(expert_losses).mean()
    return total, components


def router_statistics(weights: torch.Tensor) -> dict[str, torch.Tensor]:
    if weights.ndim != 2 or weights.shape[1] != NUM_INTERACTION_EXPERTS:
        raise ValueError(
            f"Expected router weights [B,{NUM_INTERACTION_EXPERTS}], got {tuple(weights.shape)}"
        )
    safe = weights.clamp_min(torch.finfo(weights.dtype).tiny)
    entropy = -(safe * safe.log()).sum(dim=1).mean()
    return {
        "entropy": entropy,
        "maximum_weight": weights.max(dim=1).values.mean(),
        "minimum_weight": weights.min(dim=1).values.mean(),
    }
