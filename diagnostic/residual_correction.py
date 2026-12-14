from __future__ import annotations

import torch
from torch import nn

from diagnostic.pointnet2 import PointNet2SSG


class ResidualCorrectionClassifier(nn.Module):
    """PointNet++ plus a tiny zero-initialized logit correction head."""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.5,
        ball_query_mode: str = "nearest",
        width_preset: str = "base",
        correction_classes: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = PointNet2SSG(
            num_classes=num_classes,
            dropout=dropout,
            ball_query_mode=ball_query_mode,
            width_preset=width_preset,
        )
        feature_dim = self.backbone.width_channels["head"][1]
        self.residual_head = nn.Linear(feature_dim, num_classes)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        if correction_classes is None:
            correction_classes = list(range(num_classes))
        self.register_buffer(
            "correction_classes",
            torch.as_tensor(correction_classes, dtype=torch.long),
        )

    def forward_components(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        base_logits, features = self.backbone(
            points,
            fps1,
            fps2,
            return_features=True,
        )
        residual_logits = self.residual_head(features)
        route_mask = torch.isin(
            base_logits.argmax(dim=-1),
            self.correction_classes,
        )
        return {
            "logits": (
                base_logits
                + route_mask.unsqueeze(-1) * residual_logits
            ),
            "base_logits": base_logits,
            "residual_logits": residual_logits,
            "features": features,
            "route_mask": route_mask,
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
        )["logits"]
