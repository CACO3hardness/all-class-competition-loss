from __future__ import annotations

import torch
from torch import nn


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Return squared Euclidean distances with shape [B, N, M]."""
    return (
        torch.sum(src * src, dim=-1).unsqueeze(-1)
        + torch.sum(dst * dst, dim=-1).unsqueeze(1)
        - 2.0 * torch.matmul(src, dst.transpose(1, 2))
    ).clamp_min_(0.0)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points with arbitrary index dimensions."""
    batch_size = points.shape[0]
    view_shape = (batch_size,) + (1,) * (idx.dim() - 1)
    repeat_shape = (1,) + tuple(idx.shape[1:])
    batch_indices = (
        torch.arange(batch_size, device=points.device)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    return points[batch_indices, idx]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Deterministic farthest point sampling.

    The implementation follows the SSG reference semantics and avoids custom
    CUDA extensions so it remains portable across GPU architectures.
    """
    batch_size, num_points, _ = xyz.shape
    if npoint > num_points:
        raise ValueError(f"Cannot sample {npoint} points from {num_points}.")

    device = xyz.device
    centroids = torch.zeros(batch_size, npoint, dtype=torch.long, device=device)
    distance = torch.full(
        (batch_size, num_points), torch.inf, dtype=xyz.dtype, device=device
    )
    farthest = torch.zeros(batch_size, dtype=torch.long, device=device)
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1).indices
    return centroids


def ball_query(
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    mode: str = "nearest",
) -> torch.Tensor:
    """Group neighbors inside a ball.

    ``nearest`` keeps the nearest ``nsample`` points and is a common portable
    approximation. ``official`` follows yanx27's PointNet++ behavior: among
    points inside the radius, keep the lowest original point indices. The two
    modes are identical when at most ``nsample`` points fall inside the ball.
    """
    dist = square_distance(new_xyz, xyz)
    valid = dist <= radius * radius
    if mode == "nearest":
        group_idx = torch.topk(
            dist, k=nsample, dim=-1, largest=False, sorted=False
        ).indices
    elif mode == "official":
        # Valid points carry positive scores ordered by ascending point index;
        # invalid points carry zero and are replaced by the query's first point.
        num_points = xyz.shape[1]
        index_scores = torch.arange(
            num_points, 0, -1, device=xyz.device, dtype=dist.dtype
        )
        scores = valid.to(dist.dtype) * index_scores.view(1, 1, -1)
        group_idx = torch.topk(scores, k=nsample, dim=-1).indices
    else:
        raise ValueError(f"Unknown ball-query mode: {mode}")

    selected_valid = torch.gather(valid, 2, group_idx)
    first = group_idx[:, :, :1].expand_as(group_idx)
    return torch.where(selected_valid, group_idx, first)


class SetAbstraction(nn.Module):
    def __init__(
        self,
        npoint: int,
        radius: float,
        nsample: int,
        in_channels: int,
        mlp_channels: list[int],
        use_xyz: bool = True,
        ball_query_mode: str = "nearest",
        geometry_gate: bool = False,
        geometry_fusion: bool = False,
        geometry_expert: bool = False,
        geometry_pooling: bool = False,
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.use_xyz = use_xyz
        self.ball_query_mode = ball_query_mode
        self.geometry_gate = geometry_gate
        self.geometry_fusion = geometry_fusion
        self.geometry_expert = geometry_expert
        self.geometry_pooling = geometry_pooling

        layers: list[nn.Module] = []
        last_channels = in_channels + (3 if use_xyz else 0)
        for channels in mlp_channels:
            layers.extend(
                [
                    nn.Conv2d(last_channels, channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ]
            )
            last_channels = channels
        self.mlp = nn.Sequential(*layers)
        if geometry_gate:
            final_channels = mlp_channels[-1]
            self.geometry_gate_mlp = nn.Sequential(
                nn.Conv1d(4, 8, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(8, final_channels, kernel_size=1),
            )
            nn.init.zeros_(self.geometry_gate_mlp[-1].weight)
            nn.init.zeros_(self.geometry_gate_mlp[-1].bias)
        if geometry_gate or geometry_fusion or geometry_expert:
            self.geometry_norm = nn.BatchNorm1d(4)
        if geometry_pooling:
            self.pooling_saliency = nn.Sequential(
                nn.Conv2d(4, 8, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(8, 1, kernel_size=1),
            )
            nn.init.zeros_(self.pooling_saliency[-1].weight)
            nn.init.zeros_(self.pooling_saliency[-1].bias)
            self.pooling_scale_raw = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def patch_geometry(relative_xyz: torch.Tensor) -> torch.Tensor:
        """Return 4 interpretable descriptors for [B, S, K, 3] patches."""
        centered = relative_xyz - relative_xyz.mean(dim=2, keepdim=True)
        covariance = (
            centered.transpose(-1, -2) @ centered
        ) / max(1, centered.shape[2])
        covariance = covariance.float()
        a00 = covariance[..., 0, 0]
        a11 = covariance[..., 1, 1]
        a22 = covariance[..., 2, 2]
        a01 = covariance[..., 0, 1]
        a02 = covariance[..., 0, 2]
        a12 = covariance[..., 1, 2]
        trace = a00 + a11 + a22
        q = trace / 3.0
        p1 = a01.square() + a02.square() + a12.square()
        p2 = (
            (a00 - q).square()
            + (a11 - q).square()
            + (a22 - q).square()
            + 2.0 * p1
        )
        p = torch.sqrt((p2 / 6.0).clamp_min(0.0))
        b00 = (a00 - q) / p.clamp_min(1e-8)
        b11 = (a11 - q) / p.clamp_min(1e-8)
        b22 = (a22 - q) / p.clamp_min(1e-8)
        b01 = a01 / p.clamp_min(1e-8)
        b02 = a02 / p.clamp_min(1e-8)
        b12 = a12 / p.clamp_min(1e-8)
        determinant = (
            b00 * (b11 * b22 - b12.square())
            - b01 * (b01 * b22 - b12 * b02)
            + b02 * (b01 * b12 - b11 * b02)
        )
        phi = torch.acos((0.5 * determinant).clamp(-1.0, 1.0)) / 3.0
        first = q + 2.0 * p * torch.cos(phi)
        third = q + 2.0 * p * torch.cos(
            phi + (2.0 * torch.pi / 3.0)
        )
        second = 3.0 * q - first - third
        first = torch.where(p > 1e-6, first, q)
        second = torch.where(p > 1e-6, second, q)
        third = torch.where(p > 1e-6, third, q)
        first = first.clamp_min(0.0)
        second = second.clamp_min(0.0)
        third = third.clamp_min(0.0)
        first = first.clamp_min(1e-8)
        total = (first + second + third).clamp_min(1e-8)
        linearity = (first - second) / first
        planarity = (second - third) / first
        curvature = third / total
        mean_radius = torch.linalg.vector_norm(
            relative_xyz, dim=-1
        ).mean(dim=-1)
        local_density = -torch.log(mean_radius.clamp_min(1e-4))
        return torch.stack(
            [linearity, planarity, curvature, local_density],
            dim=1,
        )

    def forward(
        self,
        xyz: torch.Tensor,
        points: torch.Tensor | None,
        precomputed_fps: torch.Tensor | None = None,
        return_geometry: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        fps_idx = (
            farthest_point_sample(xyz, self.npoint)
            if precomputed_fps is None
            else precomputed_fps
        )
        new_xyz = index_points(xyz, fps_idx)
        idx = ball_query(
            self.radius,
            self.nsample,
            xyz,
            new_xyz,
            mode=self.ball_query_mode,
        )
        grouped_xyz = index_points(xyz, idx)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)

        if self.use_xyz:
            if points is None:
                grouped_points = grouped_xyz
            else:
                grouped_points = index_points(points, idx)
                grouped_points = torch.cat(
                    [grouped_xyz, grouped_points], dim=-1
                )
        elif points is not None:
            grouped_points = index_points(points, idx)
        else:
            raise ValueError("Either use_xyz or points must be provided.")

        grouped_points = grouped_points.permute(0, 3, 1, 2)
        patch_features = self.mlp(grouped_points)
        max_features = torch.max(patch_features, dim=-1).values
        features = max_features
        if self.geometry_pooling:
            radial_distance = torch.linalg.vector_norm(
                grouped_xyz,
                dim=-1,
                keepdim=True,
            )
            pooling_input = torch.cat(
                [
                    grouped_xyz / max(self.radius, 1e-6),
                    radial_distance / max(self.radius, 1e-6),
                ],
                dim=-1,
            ).permute(0, 3, 1, 2)
            saliency = torch.sigmoid(
                self.pooling_saliency(pooling_input)
            )
            weighted_mean = (
                (patch_features * saliency).sum(dim=-1)
                / saliency.sum(dim=-1).clamp_min(1e-6)
            )
            mean_features = patch_features.mean(dim=-1)
            scale = 0.1 * torch.tanh(self.pooling_scale_raw)
            features = max_features + scale * (
                weighted_mean - mean_features
            )
        geometry_summary = None
        if (
            self.geometry_gate
            or self.geometry_fusion
            or self.geometry_expert
        ):
            # These descriptors are fixed geometric measurements. The gate
            # learns how to use them, but differentiating through their
            # covariance tensors needlessly consumes several GB at B=24.
            with torch.no_grad():
                geometry = self.patch_geometry(
                    grouped_xyz.detach()
                ).float()
            geometry = self.geometry_norm(geometry + 1e-8)
            if self.geometry_gate:
                gate = torch.sigmoid(self.geometry_gate_mlp(geometry))
                features = features * (1.0 + 0.1 * (2.0 * gate - 1.0))
            if self.geometry_fusion or self.geometry_expert:
                geometry_summary = torch.cat(
                    [
                        geometry.mean(dim=-1),
                        geometry.max(dim=-1).values,
                    ],
                    dim=-1,
                )
        result = (new_xyz, features.permute(0, 2, 1), geometry_summary)
        if return_geometry:
            return result
        return result[0], result[1], None


class PointNet2SSG(nn.Module):
    """PointNet++ single-scale-grouping classifier.

    With the default widths this is the standard classification backbone rather
    than the larger MSG variant, keeping the diagnosis close to the commonly
    used FG3D / ModelNet setup.
    """

    def __init__(
        self,
        num_classes: int = 20,
        dropout: float = 0.5,
        ball_query_mode: str = "nearest",
        width_preset: str = "base",
        geometry_gate: bool = False,
        geometry_fusion: bool = False,
        geometry_expert: bool = False,
        geometry_pooling: bool = False,
    ) -> None:
        super().__init__()
        presets = {
            "narrow": {
                "sa1": [32, 32, 64],
                "sa2": [64, 64, 128, 256],
                "sa3": [128, 256, 512],
                "head": [256, 128],
            },
            "base": {
                "sa1": [64, 64, 128],
                "sa2": [128, 128, 256, 512],
                "sa3": [256, 512, 1024],
                "head": [512, 256],
            },
            "wide": {
                "sa1": [96, 96, 192],
                "sa2": [192, 192, 384, 768],
                "sa3": [384, 768, 1536],
                "head": [768, 384],
            },
        }
        if width_preset not in presets:
            raise ValueError(f"Unknown width preset: {width_preset}")
        channels = presets[width_preset]
        self.width_preset = width_preset
        self.width_channels = channels
        self.geometry_fusion = geometry_fusion
        self.geometry_expert = geometry_expert
        self.sa1 = SetAbstraction(
            npoint=512,
            radius=0.2,
            nsample=32,
            in_channels=0,
            mlp_channels=channels["sa1"],
            use_xyz=True,
            ball_query_mode=ball_query_mode,
            geometry_gate=geometry_gate,
            geometry_fusion=geometry_fusion,
            geometry_expert=geometry_expert,
            geometry_pooling=geometry_pooling,
        )
        self.sa2 = SetAbstraction(
            npoint=128,
            radius=0.4,
            nsample=64,
            in_channels=channels["sa1"][-1],
            mlp_channels=channels["sa2"],
            use_xyz=True,
            ball_query_mode=ball_query_mode,
            geometry_gate=geometry_gate,
            geometry_fusion=geometry_fusion,
            geometry_expert=geometry_expert,
            geometry_pooling=geometry_pooling,
        )
        self.sa3 = nn.Sequential(
            nn.Conv1d(
                channels["sa2"][-1] + 3,
                channels["sa3"][0],
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(channels["sa3"][0]),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                channels["sa3"][0],
                channels["sa3"][1],
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(channels["sa3"][1]),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                channels["sa3"][1],
                channels["sa3"][2],
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(channels["sa3"][2]),
            nn.ReLU(inplace=True),
        )
        head_input = channels["sa3"][2]
        if geometry_fusion:
            self.geometry_projection = nn.Sequential(
                nn.Linear(16, 32),
                nn.ReLU(inplace=True),
            )
            head_input = channels["sa3"][2] + 32
        if geometry_expert:
            self.geometry_projection = nn.Sequential(
                nn.Linear(16, 32),
                nn.ReLU(inplace=True),
            )
            self.geometry_classifier = nn.Linear(32, num_classes)
            self.geometry_logit_scale = nn.Parameter(torch.tensor(0.1))
        self.head = nn.Sequential(
            nn.Linear(head_input, channels["head"][0]),
            nn.BatchNorm1d(channels["head"][0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels["head"][0], channels["head"][1]),
            nn.BatchNorm1d(channels["head"][1]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels["head"][1], num_classes),
        )

    def forward(
        self,
        points: torch.Tensor,
        fps1: torch.Tensor | None = None,
        fps2: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Classify points with shape [B, N, 3]."""
        xyz1, features1, geometry1 = self.sa1(
            points,
            None,
            precomputed_fps=fps1,
            return_geometry=(
                self.geometry_fusion or self.geometry_expert
            ),
        )
        xyz2, features2, geometry2 = self.sa2(
            xyz1,
            features1,
            precomputed_fps=fps2,
            return_geometry=(
                self.geometry_fusion or self.geometry_expert
            ),
        )
        grouped = torch.cat([xyz2, features2], dim=-1).transpose(1, 2)
        features3 = torch.max(self.sa3(grouped), dim=-1).values
        if self.geometry_fusion:
            geometry = torch.cat([geometry1, geometry2], dim=-1)
            features3 = torch.cat(
                [features3, self.geometry_projection(geometry)],
                dim=-1,
            )
        class_features = self.head[:-1](features3)
        logits = self.head[-1](class_features)
        if self.geometry_expert:
            geometry = torch.cat([geometry1, geometry2], dim=-1)
            expert_logits = self.geometry_classifier(
                self.geometry_projection(geometry)
            )
            logits = logits + self.geometry_logit_scale * expert_logits
        if return_features:
            return logits, class_features
        return logits


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
