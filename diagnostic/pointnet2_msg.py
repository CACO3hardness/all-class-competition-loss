from __future__ import annotations

import torch
from torch import nn

from diagnostic.pointnet2 import (
    ball_query,
    farthest_point_sample,
    index_points,
)


class SetAbstractionMSG(nn.Module):
    def __init__(
        self,
        npoint: int,
        radius_list: list[float],
        nsample_list: list[int],
        in_channels: int,
        mlp_channels: list[list[int]],
        ball_query_mode: str = "nearest",
    ) -> None:
        super().__init__()
        if not (len(radius_list) == len(nsample_list) == len(mlp_channels)):
            raise ValueError("MSG scale definitions must have equal lengths.")
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.ball_query_mode = ball_query_mode
        self.mlps = nn.ModuleList()
        for channels in mlp_channels:
            layers: list[nn.Module] = []
            last_channels = in_channels + 3
            for output_channels in channels:
                layers.extend(
                    [
                        nn.Conv2d(
                            last_channels,
                            output_channels,
                            kernel_size=1,
                            bias=False,
                        ),
                        nn.BatchNorm2d(output_channels),
                        nn.ReLU(inplace=True),
                    ]
                )
                last_channels = output_channels
            self.mlps.append(nn.Sequential(*layers))

    def forward(
        self,
        xyz: torch.Tensor,
        points: torch.Tensor | None,
        precomputed_fps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fps_idx = (
            farthest_point_sample(xyz, self.npoint)
            if precomputed_fps is None
            else precomputed_fps
        )
        new_xyz = index_points(xyz, fps_idx)
        scale_features = []
        for radius, nsample, mlp in zip(
            self.radius_list, self.nsample_list, self.mlps
        ):
            idx = ball_query(
                radius,
                nsample,
                xyz,
                new_xyz,
                mode=self.ball_query_mode,
            )
            grouped_xyz = index_points(xyz, idx)
            grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)
            if points is None:
                grouped_points = grouped_xyz
            else:
                grouped_points = torch.cat(
                    [grouped_xyz, index_points(points, idx)], dim=-1
                )
            grouped_points = grouped_points.permute(0, 3, 1, 2)
            features = torch.max(mlp(grouped_points), dim=-1).values
            scale_features.append(features)
        return new_xyz, torch.cat(scale_features, dim=1).permute(0, 2, 1)


class PointNet2MSG(nn.Module):
    """Standard multi-scale-grouping PointNet++ classification backbone."""

    def __init__(
        self,
        num_classes: int = 20,
        dropout: float = 0.5,
        dropout1: float | None = None,
        dropout2: float | None = None,
        ball_query_mode: str = "nearest",
    ) -> None:
        super().__init__()
        dropout1 = dropout if dropout1 is None else dropout1
        dropout2 = dropout if dropout2 is None else dropout2
        self.sa1 = SetAbstractionMSG(
            npoint=512,
            radius_list=[0.1, 0.2, 0.4],
            nsample_list=[16, 32, 128],
            in_channels=0,
            mlp_channels=[
                [32, 32, 64],
                [64, 64, 128],
                [64, 96, 128],
            ],
            ball_query_mode=ball_query_mode,
        )
        self.sa2 = SetAbstractionMSG(
            npoint=128,
            radius_list=[0.2, 0.4, 0.8],
            nsample_list=[32, 64, 128],
            in_channels=320,
            mlp_channels=[
                [64, 64, 128],
                [128, 128, 256],
                [128, 128, 256],
            ],
            ball_query_mode=ball_query_mode,
        )
        self.sa3 = nn.Sequential(
            nn.Conv1d(640 + 3, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 512, kernel_size=1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout1),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout2),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xyz1, features1 = self.sa1(points, None, precomputed_fps=fps1)
        xyz2, features2 = self.sa2(
            xyz1, features1, precomputed_fps=fps2
        )
        grouped = torch.cat([xyz2, features2], dim=-1).transpose(1, 2)
        features3 = torch.max(self.sa3(grouped), dim=-1).values
        return self.classifier(features3)
