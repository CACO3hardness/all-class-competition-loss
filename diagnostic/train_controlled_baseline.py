from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from diagnostic.data import CarPointDataset
from diagnostic.dgcnn import DGCNNStandard
from diagnostic.hierarchy import ConfusionClusterClassifier
from diagnostic.multipartition import MultiPartitionClassifier
from diagnostic.pointnet2 import PointNet2SSG, parameter_count
from diagnostic.residual_correction import ResidualCorrectionClassifier
from diagnostic.train_public_baseline import official_batch_augment


class InMemoryCarDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: CarPointDataset) -> None:
        self.records = dataset.records
        points = []
        normals = []
        fps1 = []
        fps2 = []
        labels = []
        object_ids = []
        for record in self.records:
            cloud = np.load(dataset.dataset_dir / record["cloud_rel"])
            points.append(cloud["points"].astype(np.float32))
            normals.append(cloud["normals"].astype(np.float32))
            fps1.append(cloud["fps1"].astype(np.int64))
            fps2.append(cloud["fps2"].astype(np.int64))
            labels.append(int(record["label"]))
            object_ids.append(record["object_id"])
        self.points = torch.from_numpy(np.stack(points))
        self.normals = torch.from_numpy(np.stack(normals))
        self.fps1 = torch.from_numpy(np.stack(fps1))
        self.fps2 = torch.from_numpy(np.stack(fps2))
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.object_ids = object_ids

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "points": self.points[index],
            "normals": self.normals[index],
            "fps1": self.fps1[index],
            "fps2": self.fps2[index],
            "label": self.labels[index],
            "object_id": self.object_ids[index],
            "index": torch.tensor(index, dtype=torch.long),
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adjacency_margin_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pairs: list[tuple[int, int]],
    target_margin: float,
) -> torch.Tensor:
    terms = []
    for first, second in pairs:
        margin = logits[:, first] - logits[:, second]
        first_mask = targets == first
        second_mask = targets == second
        if first_mask.any():
            terms.append(
                F.softplus(
                    target_margin - margin[first_mask]
                )
            )
        if second_mask.any():
            terms.append(
                F.softplus(
                    target_margin + margin[second_mask]
                )
            )
    if not terms:
        return logits.sum() * 0.0
    return torch.cat(terms).mean()


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    num_classes: int,
    selection_labels: np.ndarray,
    eval_seed: int,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    labels: list[int] = []
    predictions: list[int] = []
    confidences: list[float] = []
    logits_all: list[np.ndarray] = []
    object_ids: list[str] = []

    torch.manual_seed(eval_seed)
    torch.cuda.manual_seed_all(eval_seed)
    for batch in loader:
        points = batch["points"].to(device, non_blocking=True)
        fps1 = batch["fps1"].to(device, non_blocking=True)
        fps2 = batch["fps2"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_amp
        ):
            logits = model(points, fps1, fps2)
            loss = criterion(logits, targets)
        batch_size = targets.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        probabilities = torch.softmax(logits.float(), dim=-1)
        confidence, predicted = probabilities.max(dim=-1)
        labels.extend(targets.cpu().tolist())
        predictions.extend(predicted.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())
        logits_all.append(logits.float().cpu().numpy())
        object_ids.extend(batch["object_id"])

    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    class_acc = [
        float((y_pred[y_true == label] == label).mean())
        for label in range(num_classes)
        if np.any(y_true == label)
    ]
    return {
        "loss": total_loss / max(total_samples, 1),
        "overall_accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "selection_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=selection_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(np.mean(class_acc)),
        "labels": y_true,
        "predictions": y_pred,
        "confidences": np.asarray(confidences, dtype=np.float32),
        "logits": np.concatenate(logits_all, axis=0),
        "object_ids": np.asarray(object_ids),
    }


def save_predictions(path: Path, result: dict[str, object]) -> None:
    np.savez_compressed(
        path,
        labels=result["labels"],
        predictions=result["predictions"],
        confidences=result["confidences"],
        logits=result["logits"],
        object_ids=result["object_ids"],
    )


def public_metrics(result: dict[str, object]) -> dict[str, float]:
    return {
        key: float(result[key])
        for key in (
            "loss",
            "overall_accuracy",
            "macro_f1",
            "selection_macro_f1",
            "balanced_accuracy",
        )
    }


def stratified_subset(
    records: list[dict[str, str]],
    fraction: float,
    seed: int = 0,
) -> list[int]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("--train-fraction must be in (0, 1].")
    if fraction == 1.0:
        return list(range(len(records)))
    selected = []
    rng = np.random.RandomState(seed)
    labels = sorted({int(record["label"]) for record in records})
    for label in labels:
        indices = np.asarray(
            [
                index
                for index, record in enumerate(records)
                if int(record["label"]) == label
            ],
            dtype=np.int64,
        )
        order = rng.permutation(indices)
        count = max(1, int(np.ceil(len(indices) * fraction)))
        selected.extend(order[:count].tolist())
    return sorted(selected)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Leakage-free controlled PointNet++ SSG baseline on FG3D Car. "
            "Checkpoint selection uses validation only; official test is "
            "evaluated once at the end."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "fg3d"
        / "Car_1024",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results"
        / "car"
        / "pointnet2_ssg_controlled",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--model",
        choices=["pointnet2_ssg", "dgcnn"],
        default="pointnet2_ssg",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--epoch-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--selection-min-support", type=int, default=20)
    parser.add_argument(
        "--width-preset",
        choices=["narrow", "base", "wide"],
        default="base",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Stratified fraction of the fixed training split.",
    )
    parser.add_argument("--geometry-gate", action="store_true")
    parser.add_argument("--geometry-fusion", action="store_true")
    parser.add_argument("--geometry-expert", action="store_true")
    parser.add_argument("--geometry-pooling", action="store_true")
    parser.add_argument(
        "--hierarchy-groups",
        type=Path,
        default=None,
        help=(
            "JSON file containing a disjoint list of class-name groups. "
            "Enables a confusion-cluster conditional classifier."
        ),
    )
    parser.add_argument(
        "--residual-correction",
        action="store_true",
        help=(
            "Add a zero-initialized residual classification head to the "
            "PointNet++ feature."
        ),
    )
    parser.add_argument(
        "--multi-partition-groups",
        default="",
        help=(
            "Comma-separated JSON partition files. Each file defines a "
            "disjoint class partition for one auxiliary conditional head."
        ),
    )
    parser.add_argument(
        "--residual-classes",
        default="",
        help=(
            "Comma-separated class names whose baseline top-1 predictions "
            "may receive a residual correction."
        ),
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "Load flat PointNet++ weights into the shared backbone before "
            "training a confusion-cluster classifier."
        ),
    )
    parser.add_argument(
        "--freeze-backbone-after-init",
        action="store_true",
        help=(
            "Freeze the initialized shared PointNet++ backbone and train only "
            "the newly added group head."
        ),
    )
    parser.add_argument(
        "--protect-init-checkpoint",
        action="store_true",
        help=(
            "Keep the initialized checkpoint as the fallback best model if "
            "no training epoch improves its validation score."
        ),
    )
    parser.add_argument(
        "--distill-logits",
        type=Path,
        default=None,
        help=(
            "NPZ file with training object IDs and teacher logits aligned by "
            "the stored object_ids."
        ),
    )
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument(
        "--distill-routed-only",
        action="store_true",
        help=(
            "Apply distillation only to teacher-routed training samples."
        ),
    )
    parser.add_argument("--hierarchy-base-weight", type=float, default=0.5)
    parser.add_argument(
        "--hierarchy-conditioned-weight",
        type=float,
        default=1.0,
    )
    parser.add_argument("--hierarchy-group-weight", type=float, default=0.1)
    parser.add_argument(
        "--hierarchy-output-blend",
        type=float,
        default=1.0,
        help=(
            "Final probability mixture weight for the conditioned branch; "
            "0 uses the base head and 1 uses only the conditioned head."
        ),
    )
    parser.add_argument(
        "--adjacency-pairs",
        default="",
        help="Comma-separated class pairs, for example easy:morris.",
    )
    parser.add_argument("--adjacency-weight", type=float, default=0.2)
    parser.add_argument("--adjacency-target-margin", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Disable in-memory point-cloud caching.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device == "cuda":
        raise RuntimeError("CUDA requested but is unavailable.")
    torch.set_num_threads(max(1, args.cpu_threads))
    device = torch.device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    epoch_limit = args.epoch_limit or args.epochs
    if epoch_limit > args.epochs:
        raise ValueError("--epoch-limit cannot exceed --epochs.")

    metadata = json.loads(
        (args.dataset_dir / "dataset.json").read_text(encoding="utf-8")
    )
    num_classes = len(metadata["class_to_idx"])
    class_to_idx = metadata["class_to_idx"]
    residual_classes = []
    if args.residual_classes:
        for class_name in args.residual_classes.split(","):
            class_name = class_name.strip()
            if not class_name:
                continue
            if class_name not in class_to_idx:
                raise ValueError(
                    f"Unknown residual correction class: {class_name}"
                )
            residual_classes.append(int(class_to_idx[class_name]))
    adjacency_pairs = []
    if args.adjacency_pairs:
        for value in args.adjacency_pairs.split(","):
            first_name, second_name = value.split(":")
            if first_name not in class_to_idx or second_name not in class_to_idx:
                raise ValueError(
                    f"Unknown adjacency pair classes: {first_name}, {second_name}"
                )
            adjacency_pairs.append(
                (
                    int(class_to_idx[first_name]),
                    int(class_to_idx[second_name]),
                )
            )
    hierarchy_groups: list[list[int]] = []
    if args.hierarchy_groups is not None:
        raw_groups = json.loads(
            args.hierarchy_groups.read_text(encoding="utf-8")
        )
        seen_classes: set[int] = set()
        for raw_group in raw_groups:
            group = []
            for class_name in raw_group:
                if class_name not in class_to_idx:
                    raise ValueError(
                        f"Unknown hierarchy class: {class_name}"
                    )
                class_index = int(class_to_idx[class_name])
                if class_index in seen_classes:
                    raise ValueError(
                        f"Class appears in multiple hierarchy groups: "
                        f"{class_name}"
                    )
                seen_classes.add(class_index)
                group.append(class_index)
            hierarchy_groups.append(group)
        if seen_classes != set(range(num_classes)):
            missing = sorted(set(range(num_classes)) - seen_classes)
            raise ValueError(
                f"Hierarchy groups do not cover classes with indices {missing}."
            )
        if args.model != "pointnet2_ssg":
            raise ValueError(
                "Confusion-cluster hierarchy currently supports only "
                "pointnet2_ssg."
            )
        if (
            args.geometry_gate
            or args.geometry_fusion
            or args.geometry_expert
            or args.geometry_pooling
        ):
            raise ValueError(
                "Do not combine the hierarchy head with a previous "
                "geometry module during this controlled pilot."
            )
    multi_partitions: list[list[list[int]]] = []
    if args.multi_partition_groups:
        seen_partition_classes: list[set[int]] = []
        for filename in args.multi_partition_groups.split(","):
            filename = filename.strip()
            if not filename:
                continue
            raw_partition = json.loads(
                Path(filename).read_text(encoding="utf-8")
            )
            partition = []
            seen: set[int] = set()
            for raw_group in raw_partition:
                group = []
                for class_name in raw_group:
                    if class_name not in class_to_idx:
                        raise ValueError(
                            f"Unknown hierarchy class: {class_name}"
                        )
                    class_index = int(class_to_idx[class_name])
                    if class_index in seen:
                        raise ValueError(
                            f"Class appears twice in partition {filename}: "
                            f"{class_name}"
                        )
                    seen.add(class_index)
                    group.append(class_index)
                partition.append(group)
            if seen != set(range(num_classes)):
                raise ValueError(
                    f"Partition {filename} does not cover all classes."
                )
            multi_partitions.append(partition)
            seen_partition_classes.append(seen)
        if hierarchy_groups or args.residual_correction:
            raise ValueError(
                "Multi-partition heads cannot be combined with another "
                "module variant."
            )
    if args.residual_correction and hierarchy_groups:
        raise ValueError(
            "--residual-correction and --hierarchy-groups are separate "
            "module variants and cannot be enabled together."
        )
    set_seed(args.seed)

    run_dir = args.out_dir / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        print(f"Seed {args.seed} is already complete: {metrics_path}")
        return

    config = vars(args) | {
        "model": args.model,
        "width_preset": args.width_preset,
        "geometry_gate": args.geometry_gate,
        "geometry_fusion": args.geometry_fusion,
        "geometry_expert": args.geometry_expert,
        "geometry_pooling": args.geometry_pooling,
        "adjacency_pairs": args.adjacency_pairs,
        "adjacency_weight": args.adjacency_weight,
        "adjacency_target_margin": args.adjacency_target_margin,
        "hierarchy_groups_file": str(args.hierarchy_groups)
        if args.hierarchy_groups is not None
        else "",
        "init_checkpoint": str(args.init_checkpoint)
        if args.init_checkpoint is not None
        else "",
        "freeze_backbone_after_init": args.freeze_backbone_after_init,
        "protect_init_checkpoint": args.protect_init_checkpoint,
        "distill_logits": str(args.distill_logits)
        if args.distill_logits is not None
        else "",
        "distill_weight": args.distill_weight,
        "distill_temperature": args.distill_temperature,
        "distill_routed_only": args.distill_routed_only,
        "hierarchy_groups": hierarchy_groups,
        "residual_correction": args.residual_correction,
        "residual_classes": args.residual_classes,
        "multi_partition_groups": args.multi_partition_groups,
        "multi_partition_count": len(multi_partitions),
        "hierarchy_base_weight": args.hierarchy_base_weight,
        "hierarchy_conditioned_weight": (
            args.hierarchy_conditioned_weight
        ),
        "hierarchy_group_weight": args.hierarchy_group_weight,
        "hierarchy_output_blend": args.hierarchy_output_blend,
        "parameters": None,
        "input_channels": 3,
        "ball_query_mode": "official",
        "fps_mode": "precomputed",
        "optimizer": "SGD",
        "scheduler": "CosineAnnealingLR",
        "eta_min": args.learning_rate / 100.0,
        "augmentation": "official random dropout + scale + shift",
        "train_split": "train (fixed from official train only)",
        "validation_split": "val (fixed from official train only)",
        "test_split": "official test, evaluated once",
        "dataset_metadata": metadata,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        ),
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    train_dataset = CarPointDataset(
        args.dataset_dir, "train", augment=False, seed=args.seed
    )
    val_dataset = CarPointDataset(
        args.dataset_dir, "val", augment=False, seed=args.seed
    )
    if not args.no_preload:
        train_dataset = InMemoryCarDataset(train_dataset)
        val_dataset = InMemoryCarDataset(val_dataset)
    teacher_logits_all = None
    teacher_route_all = None
    if args.distill_logits is not None:
        teacher_data = np.load(
            args.distill_logits,
            allow_pickle=True,
        )
        teacher_object_ids = teacher_data["object_ids"].astype(str)
        teacher_logits = torch.from_numpy(
            teacher_data["teacher_logits"]
        ).float().to(device)
        if "route_mask" in teacher_data:
            teacher_route = torch.from_numpy(
                teacher_data["route_mask"]
            ).bool().to(device)
        else:
            teacher_route = torch.ones(
                len(teacher_data["labels"]),
                dtype=torch.bool,
                device=device,
            )
        train_object_ids = np.asarray(
            [str(record["object_id"]) for record in train_dataset.records]
        )
        if not np.array_equal(teacher_object_ids, train_object_ids):
            position = {
                object_id: index
                for index, object_id in enumerate(teacher_object_ids)
            }
            missing = [
                object_id
                for object_id in train_object_ids
                if object_id not in position
            ]
            if missing:
                raise ValueError(
                    f"Teacher logits are missing {len(missing)} training "
                    f"objects; first missing ID: {missing[0]}"
                )
            order = torch.as_tensor(
                [position[object_id] for object_id in train_object_ids],
                dtype=torch.long,
                device=device,
            )
            teacher_logits = teacher_logits[order]
            teacher_route = teacher_route[order]
        teacher_logits_all = teacher_logits
        teacher_route_all = teacher_route
    val_counts = np.bincount(
        np.asarray([int(row["label"]) for row in val_dataset.records]),
        minlength=num_classes,
    )
    selection_labels = np.flatnonzero(
        val_counts >= args.selection_min_support
    )
    if not len(selection_labels):
        raise ValueError("No validation classes meet the selection support rule.")

    generator = torch.Generator().manual_seed(args.seed)
    common = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_indices = stratified_subset(
        train_dataset.records, args.train_fraction, seed=0
    )
    train_dataset_for_loader = (
        train_dataset
        if len(train_indices) == len(train_dataset)
        else Subset(train_dataset, train_indices)
    )
    train_loader = DataLoader(
        train_dataset_for_loader,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **common,
    )

    augment_generator = torch.Generator(device=device).manual_seed(
        args.seed + 104729
    )
    if args.model == "pointnet2_ssg":
        if multi_partitions:
            model = MultiPartitionClassifier(
                num_classes=num_classes,
                partitions=multi_partitions,
                dropout=0.5,
                ball_query_mode="official",
                width_preset=args.width_preset,
            ).to(device)
        elif args.residual_correction:
            model = ResidualCorrectionClassifier(
                num_classes=num_classes,
                dropout=0.5,
                ball_query_mode="official",
                width_preset=args.width_preset,
                correction_classes=residual_classes or None,
            ).to(device)
        elif hierarchy_groups:
            model = ConfusionClusterClassifier(
                num_classes=num_classes,
                groups=hierarchy_groups,
                dropout=0.5,
                ball_query_mode="official",
                width_preset=args.width_preset,
                output_blend=args.hierarchy_output_blend,
            ).to(device)
        else:
            model = PointNet2SSG(
                num_classes=num_classes,
                dropout=0.5,
                ball_query_mode="official",
                width_preset=args.width_preset,
                geometry_gate=args.geometry_gate,
                geometry_fusion=args.geometry_fusion,
                geometry_expert=args.geometry_expert,
                geometry_pooling=args.geometry_pooling,
            ).to(device)
    elif args.model == "dgcnn":
        model = DGCNNStandard(
            num_classes=num_classes,
            k=20,
            dropout=0.5,
        ).to(device)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    parameters = parameter_count(model)
    protected_initial_state = None
    protected_initial_metrics = None
    protected_initial_score = None
    if args.init_checkpoint is not None:
        checkpoint = torch.load(
            args.init_checkpoint,
            map_location=device,
            weights_only=False,
        )
        initial_state = checkpoint["model"]
        if not hierarchy_groups:
            if args.residual_correction or multi_partitions:
                incompatible = model.backbone.load_state_dict(
                    initial_state,
                    strict=True,
                )
            else:
                incompatible = model.load_state_dict(
                    initial_state,
                    strict=True,
                )
        else:
            is_hierarchy_checkpoint = any(
                key.startswith("group_head.")
                for key in initial_state
            )
            if is_hierarchy_checkpoint:
                incompatible = model.load_state_dict(
                    initial_state,
                    strict=False,
                )
            else:
                backbone_state = {
                    key.removeprefix("backbone."): value
                    for key, value in initial_state.items()
                    if key.startswith("backbone.")
                }
                if not backbone_state:
                    backbone_state = initial_state
                incompatible = model.backbone.load_state_dict(
                    backbone_state,
                    strict=False,
                )
        if incompatible.unexpected_keys or incompatible.missing_keys:
            raise ValueError(
                "Initial checkpoint is incompatible with the C4 model: "
                f"{incompatible}"
            )
        print(
            f"Initialized shared backbone from {args.init_checkpoint}"
        )
        if args.protect_init_checkpoint:
            protected_initial_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            protected_initial_metrics = checkpoint.get("val_metrics")
            if (
                protected_initial_metrics is not None
                and "selection_macro_f1" in protected_initial_metrics
            ):
                protected_initial_score = float(
                    protected_initial_metrics["selection_macro_f1"]
                )
    if args.freeze_backbone_after_init:
        if args.init_checkpoint is None or (
            not hierarchy_groups and not args.residual_correction
        ):
            raise ValueError(
                "--freeze-backbone-after-init requires --init-checkpoint "
                "and a residual or hierarchy head."
            )
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
        trainable_parameters = parameter_count(model)
        print(f"Trainable parameters after freezing: {trainable_parameters:,}")
    config["parameters"] = parameters
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate / 100.0,
    )

    print(f"Seed {args.seed}: {parameters:,} parameters")
    print(
        f"Controlled split: train={len(train_indices)}, "
        f"val={len(val_dataset)}, official test hidden until completion."
    )
    print(
        f"Protocol: {args.model}, xyz, SGD lr=0.01, cosine 150 epochs, "
        "official ball query and augmentations."
    )

    history_path = run_dir / "history.csv"
    history: list[dict[str, object]] = []
    best_score = -1.0
    best_epoch = -1
    start_epoch = 0
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    if (
        args.protect_init_checkpoint
        and protected_initial_state is not None
        and protected_initial_score is not None
    ):
        best_score = protected_initial_score
        best_epoch = 0
        torch.save(
            {
                "model": protected_initial_state,
                "epoch": 0,
                "val_metrics": protected_initial_metrics,
                "selection_labels": selection_labels.tolist(),
                "args": vars(args),
            },
            best_path,
        )
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        augment_generator.set_state(
            checkpoint["augment_generator"].cpu()
        )
        start_epoch = int(checkpoint["epoch"])
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as handle:
                history = list(csv.DictReader(handle))
        print(
            f"Resuming after epoch {start_epoch}; "
            f"best validation score={best_score:.4f} at {best_epoch}."
        )

    for epoch in range(start_epoch, epoch_limit):
        model.train()
        if args.freeze_backbone_after_init and hierarchy_groups:
            model.backbone.eval()
        started = time.time()
        running_loss = 0.0
        seen = 0
        for batch_index, batch in enumerate(train_loader, start=1):
            points = batch["points"].to(device, non_blocking=True)
            fps1 = batch["fps1"].to(device, non_blocking=True)
            fps2 = batch["fps2"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)
            points = official_batch_augment(points, augment_generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_amp
            ):
                if hierarchy_groups:
                    components = model.forward_components(
                        points,
                        fps1,
                        fps2,
                    )
                    logits = components["logits"]
                    loss, _ = model.hierarchy_loss(
                        components,
                        targets,
                        base_weight=args.hierarchy_base_weight,
                        conditioned_weight=(
                            args.hierarchy_conditioned_weight
                        ),
                        group_weight=args.hierarchy_group_weight,
                    )
                elif multi_partitions:
                    components = model.forward_components(
                        points,
                        fps1,
                        fps2,
                    )
                    logits = components["logits"]
                    loss, _ = model.multipartition_loss(
                        components,
                        targets,
                        base_weight=args.hierarchy_base_weight,
                        conditioned_weight=(
                            args.hierarchy_conditioned_weight
                        ),
                        group_weight=args.hierarchy_group_weight,
                    )
                elif args.residual_correction:
                    components = model.forward_components(
                        points,
                        fps1,
                        fps2,
                    )
                    logits = components["logits"]
                    loss = criterion(logits, targets)
                else:
                    logits = model(points, fps1, fps2)
                    loss = criterion(logits, targets)
                if teacher_logits_all is not None:
                    sample_indices = batch["index"].to(
                        device,
                        non_blocking=True,
                    )
                    teacher_logits = teacher_logits_all[
                        sample_indices
                    ].to(dtype=logits.dtype)
                    if args.distill_routed_only:
                        routed = teacher_route_all[sample_indices]
                        logits_for_distillation = logits[routed]
                        teacher_logits = teacher_logits[routed]
                    else:
                        logits_for_distillation = logits
                    temperature = args.distill_temperature
                    if logits_for_distillation.shape[0] > 0:
                        distillation_loss = F.kl_div(
                            F.log_softmax(
                                logits_for_distillation.float() / temperature,
                                dim=-1,
                            ),
                            F.softmax(
                                teacher_logits.float() / temperature,
                                dim=-1,
                            ),
                            reduction="batchmean",
                        ) * (temperature * temperature)
                        loss = loss + args.distill_weight * distillation_loss
                if adjacency_pairs:
                    loss = loss + args.adjacency_weight * adjacency_margin_loss(
                        logits,
                        targets,
                        adjacency_pairs,
                        args.adjacency_target_margin,
                    )
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * targets.shape[0]
            seen += targets.shape[0]
            if args.progress_every and batch_index % args.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "seed": args.seed,
                            "epoch": epoch + 1,
                            "batch": batch_index,
                            "batches": len(train_loader),
                            "running_loss": running_loss / max(seen, 1),
                        }
                    ),
                    flush=True,
                )
        scheduler.step()

        val_result = evaluate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            num_classes,
            selection_labels,
            eval_seed=1000 + args.seed,
        )
        score = float(val_result["selection_macro_f1"])
        row: dict[str, object] = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(seen, 1),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "val_loss": val_result["loss"],
            "val_overall_accuracy": val_result["overall_accuracy"],
            "val_macro_f1": val_result["macro_f1"],
            "val_selection_macro_f1": score,
            "val_balanced_accuracy": val_result["balanced_accuracy"],
            "seconds": time.time() - started,
            "best_val_selection_macro_f1": max(best_score, score),
            "best_epoch": epoch + 1 if score > best_score else best_epoch,
        }
        history.append(row)
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": best_epoch,
                    "val_metrics": public_metrics(val_result),
                    "selection_labels": selection_labels.tolist(),
                    "args": vars(args),
                },
                best_path,
            )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "augment_generator": augment_generator.get_state(),
                "epoch": epoch + 1,
                "best_score": best_score,
                "best_epoch": best_epoch,
            },
            last_path,
        )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    best_val_result = evaluate(
        model,
        val_loader,
        criterion,
        device,
        use_amp,
        num_classes,
        selection_labels,
        eval_seed=1000 + args.seed,
    )
    test_dataset = CarPointDataset(
        args.dataset_dir, "test", augment=False, seed=args.seed
    )
    if not args.no_preload:
        test_dataset = InMemoryCarDataset(test_dataset)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **common,
    )
    test_result = evaluate(
        model,
        test_loader,
        criterion,
        device,
        use_amp,
        num_classes,
        selection_labels,
        eval_seed=2000 + args.seed,
    )
    save_predictions(run_dir / "predictions_val.npz", best_val_result)
    save_predictions(run_dir / "predictions_val_best.npz", best_val_result)
    save_predictions(run_dir / "predictions_test.npz", test_result)
    final_metrics = {
        "seed": args.seed,
        "parameters": parameters,
        "best_epoch": best_epoch,
        "best_val_selection_macro_f1": best_score,
        "selection_labels": selection_labels.tolist(),
        "validation_at_best": public_metrics(best_val_result),
        "test_once": public_metrics(test_result),
    }
    metrics_path.write_text(
        json.dumps(final_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "done": True,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "test_once": final_metrics["test_once"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
