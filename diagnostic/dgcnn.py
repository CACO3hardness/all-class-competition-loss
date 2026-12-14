from __future__ import annotations

import torch
from torch import nn

from diagnostic.pointnet2 import index_points, square_distance


class EdgeConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Apply a dynamic kNN edge convolution.

        Args:
            points: Tensor with shape [B, N, C].
        Returns:
            Tensor with shape [B, out_channels, N].
        """
        dist = square_distance(points, points)
        neighbor_idx = torch.topk(
            dist, k=min(self.k + 1, points.shape[1]), dim=-1, largest=False
        ).indices[:, :, 1:]
        neighbors = index_points(points, neighbor_idx)
        central = points.unsqueeze(2).expand_as(neighbors)
        edge = torch.cat([central, neighbors - central], dim=-1)
        edge = edge.permute(0, 3, 1, 2)
        edge = self.conv(edge)
        return torch.max(edge, dim=-1).values


class EdgeConvStandard(nn.Module):
    """Single-convolution EdgeConv used by AnTao97's DGCNN."""

    def __init__(self, in_channels: int, out_channels: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        dist = square_distance(points, points)
        neighbor_idx = torch.topk(
            dist, k=min(self.k + 1, points.shape[1]), dim=-1, largest=False
        ).indices[:, :, 1:]
        neighbors = index_points(points, neighbor_idx)
        central = points.unsqueeze(2).expand_as(neighbors)
        edge = torch.cat([neighbors - central, central], dim=-1)
        edge = edge.permute(0, 3, 1, 2)
        return torch.max(self.conv(edge), dim=-1).values


class DGCNN(nn.Module):
    """Dynamic Graph CNN classifier with classification-only graph features."""

    def __init__(self, num_classes: int = 20, k: int = 20, dropout: float = 0.5) -> None:
        super().__init__()
        self.edge1 = EdgeConv(3, 64, k)
        self.edge2 = EdgeConv(64, 64, k)
        self.edge3 = EdgeConv(64, 128, k)
        self.edge4 = EdgeConv(128, 256, k)
        self.classifier = nn.Sequential(
            nn.Linear(64 + 64 + 128 + 256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del fps1, fps2
        features1 = self.edge1(points)
        features2 = self.edge2(features1.transpose(1, 2))
        features3 = self.edge3(features2.transpose(1, 2))
        features4 = self.edge4(features3.transpose(1, 2))
        global_features = torch.cat(
            [
                torch.max(features1, dim=-1).values,
                torch.max(features2, dim=-1).values,
                torch.max(features3, dim=-1).values,
                torch.max(features4, dim=-1).values,
            ],
            dim=-1,
        )
        return self.classifier(global_features)


class DGCNNStandard(nn.Module):
    """DGCNN_cls at the standard width used by the public implementation."""

    def __init__(
        self,
        num_classes: int = 20,
        k: int = 20,
        dropout: float = 0.5,
        emb_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.edge1 = EdgeConvStandard(3, 64, k)
        self.edge2 = EdgeConvStandard(64, 64, k)
        self.edge3 = EdgeConvStandard(64, 128, k)
        self.edge4 = EdgeConvStandard(128, 256, k)
        self.projection = nn.Sequential(
            nn.Conv1d(512, emb_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * 2, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del fps1, fps2
        features1 = self.edge1(points)
        features2 = self.edge2(features1.transpose(1, 2))
        features3 = self.edge3(features2.transpose(1, 2))
        features4 = self.edge4(features3.transpose(1, 2))
        combined = torch.cat([features1, features2, features3, features4], 1)
        projected = self.projection(combined)
        max_pool = torch.max(projected, dim=-1).values
        avg_pool = torch.mean(projected, dim=-1)
        return self.classifier(torch.cat([max_pool, avg_pool], dim=-1))
