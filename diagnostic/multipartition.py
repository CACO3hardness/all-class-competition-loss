from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from diagnostic.pointnet2 import PointNet2SSG


class MultiPartitionClassifier(nn.Module):
    """Shared PointNet++ backbone with several conditional class partitions."""

    def __init__(
        self,
        num_classes: int,
        partitions: list[list[list[int]]],
        dropout: float = 0.5,
        ball_query_mode: str = "nearest",
        width_preset: str = "base",
    ) -> None:
        super().__init__()
        if not partitions:
            raise ValueError("At least one class partition is required.")
        self.backbone = PointNet2SSG(
            num_classes=num_classes,
            dropout=dropout,
            ball_query_mode=ball_query_mode,
            width_preset=width_preset,
        )
        feature_dim = self.backbone.width_channels["head"][1]
        self.group_heads = nn.ModuleList(
            nn.Linear(feature_dim, len(partition))
            for partition in partitions
        )
        for index, partition in enumerate(partitions):
            covered = [class_index for group in partition for class_index in group]
            if sorted(covered) != list(range(num_classes)):
                raise ValueError(
                    f"Partition {index} is not a disjoint class cover."
                )
            class_to_group = torch.empty(num_classes, dtype=torch.long)
            membership = torch.zeros(
                len(partition),
                num_classes,
                dtype=torch.bool,
            )
            for group_index, group in enumerate(partition):
                class_to_group[group] = group_index
                membership[group_index, group] = True
            self.register_buffer(
                f"class_to_group_{index}",
                class_to_group,
            )
            self.register_buffer(
                f"membership_{index}",
                membership,
            )
        self.partitions = [list(partition) for partition in partitions]

    def forward_components(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        base_logits, features = self.backbone(
            points,
            fps1,
            fps2,
            return_features=True,
        )
        conditioned_logits = []
        group_logits = []
        for index, group_head in enumerate(self.group_heads):
            head_logits = group_head(features)
            group_logits.append(head_logits)
            membership = getattr(self, f"membership_{index}")
            class_to_group = getattr(self, f"class_to_group_{index}")
            grouped = base_logits.unsqueeze(1).masked_fill(
                ~membership.unsqueeze(0),
                -torch.inf,
            )
            normalizers = torch.logsumexp(grouped, dim=-1).gather(
                1,
                class_to_group.unsqueeze(0).expand(
                    base_logits.shape[0],
                    -1,
                ),
            )
            class_group_logits = head_logits.gather(
                1,
                class_to_group.unsqueeze(0).expand(
                    base_logits.shape[0],
                    -1,
                ),
            )
            conditioned_logits.append(
                class_group_logits + base_logits - normalizers
            )
        probabilities = [base_logits.float().softmax(dim=-1)]
        probabilities.extend(
            logits.float().softmax(dim=-1)
            for logits in conditioned_logits
        )
        ensemble_logits = torch.stack(probabilities, dim=0).mean(
            dim=0
        ).clamp_min(1e-8).log()
        return {
            "logits": ensemble_logits,
            "base_logits": base_logits,
            "conditioned_logits": conditioned_logits,
            "group_logits": group_logits,
            "features": features,
        }

    def forward(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_components(
            points,
            fps1,
            fps2,
        )["logits"]  # type: ignore[return-value]

    def multipartition_loss(
        self,
        components: dict[str, torch.Tensor | list[torch.Tensor]],
        targets: torch.Tensor,
        base_weight: float = 0.5,
        conditioned_weight: float = 1.0,
        group_weight: float = 0.1,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        base_loss = F.cross_entropy(components["base_logits"], targets)
        conditioned_losses = [
            F.cross_entropy(logits, targets)
            for logits in components["conditioned_logits"]
        ]
        group_losses = []
        for index, logits in enumerate(components["group_logits"]):
            class_to_group = getattr(self, f"class_to_group_{index}")
            group_losses.append(
                F.cross_entropy(logits, class_to_group[targets])
            )
        conditioned_loss = torch.stack(conditioned_losses).mean()
        group_loss = torch.stack(group_losses).mean()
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
