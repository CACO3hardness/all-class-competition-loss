from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from diagnostic.pointnet2 import PointNet2SSG


class ConfusionClusterClassifier(nn.Module):
    """PointNet++ with a disjoint coarse-to-fine class decomposition.

    The original class logits provide the within-group softmax. A small group
    head predicts which confusion cluster contains the sample. The final
    posterior is factorized as:

        P(class | x) = P(cluster | x) * P(class | cluster, x)

    Groups are derived without the official test split. Classes not involved
    in a stable confusion edge remain singleton clusters.
    """

    def __init__(
        self,
        num_classes: int,
        groups: list[list[int]],
        dropout: float = 0.5,
        ball_query_mode: str = "nearest",
        width_preset: str = "base",
        output_blend: float = 1.0,
    ) -> None:
        super().__init__()
        if not groups:
            raise ValueError("At least one hierarchy group is required.")
        covered = [index for group in groups for index in group]
        if sorted(covered) != list(range(num_classes)):
            raise ValueError(
                "Hierarchy groups must form a disjoint partition of classes."
            )

        self.backbone = PointNet2SSG(
            num_classes=num_classes,
            dropout=dropout,
            ball_query_mode=ball_query_mode,
            width_preset=width_preset,
        )
        feature_dim = self.backbone.width_channels["head"][1]
        self.group_head = nn.Linear(feature_dim, len(groups))
        if not 0.0 <= output_blend <= 1.0:
            raise ValueError("output_blend must be in [0, 1].")
        self.output_blend = float(output_blend)
        class_to_group = torch.empty(num_classes, dtype=torch.long)
        group_membership = torch.zeros(
            len(groups),
            num_classes,
            dtype=torch.bool,
        )
        for group_index, group in enumerate(groups):
            class_to_group[group] = group_index
            group_membership[group_index, group] = True
        self.register_buffer("class_to_group", class_to_group)
        self.register_buffer("group_membership", group_membership)
        self.groups = [list(group) for group in groups]

    def forward_components(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        base_logits, class_features = self.backbone(
            points,
            fps1,
            fps2,
            return_features=True,
        )
        group_logits = self.group_head(class_features)

        grouped_logits = base_logits.unsqueeze(1).masked_fill(
            ~self.group_membership.unsqueeze(0),
            -torch.inf,
        )
        group_log_normalizer = torch.logsumexp(grouped_logits, dim=-1)
        class_group_normalizer = group_log_normalizer.gather(
            1,
            self.class_to_group.unsqueeze(0).expand(base_logits.shape[0], -1),
        )
        class_group_logits = group_logits.gather(
            1,
            self.class_to_group.unsqueeze(0).expand(base_logits.shape[0], -1),
        )
        conditioned_logits = (
            class_group_logits
            + base_logits
            - class_group_normalizer
        )
        blended_probabilities = (
            (1.0 - self.output_blend)
            * base_logits.float().softmax(dim=-1)
            + self.output_blend
            * conditioned_logits.float().softmax(dim=-1)
        )
        output_logits = blended_probabilities.clamp_min(1e-8).log()
        return {
            "logits": output_logits,
            "base_logits": base_logits,
            "conditioned_logits": conditioned_logits,
            "group_logits": group_logits,
            "features": class_features,
        }

    def forward(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_components(points, fps1, fps2)["logits"]

    def hierarchy_loss(
        self,
        components: dict[str, torch.Tensor],
        targets: torch.Tensor,
        base_weight: float = 0.5,
        conditioned_weight: float = 1.0,
        group_weight: float = 0.1,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target_groups = self.class_to_group[targets]
        base_loss = F.cross_entropy(components["base_logits"], targets)
        conditioned_loss = F.cross_entropy(components["logits"], targets)
        group_loss = F.cross_entropy(
            components["group_logits"],
            target_groups,
        )
        loss = (
            base_weight * base_loss
            + conditioned_weight * conditioned_loss
            + group_weight * group_loss
        )
        return loss, {
            "base_loss": base_loss,
            "conditioned_loss": conditioned_loss,
            "group_loss": group_loss,
        }
