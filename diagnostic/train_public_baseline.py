from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from diagnostic.data import CarPointDataset
from diagnostic.pointnet2 import parameter_count
from diagnostic.pointnet2_msg import PointNet2MSG


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def official_batch_augment(
    points: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply the yanx27 Pointnet2 classification augmentations.

    The official loader randomly replaces up to 87.5% of points with the
    first point, scales each cloud uniformly by U(0.8, 1.25), then shifts
    each cloud by U(-0.1, 0.1). It does not apply yaw rotation or jitter.
    """
    batch_size, num_points, _ = points.shape
    result = points.clone()
    dropout_ratios = (
        torch.rand(batch_size, device=points.device, generator=generator) * 0.875
    )
    random_values = torch.rand(
        batch_size, num_points, device=points.device, generator=generator
    )
    drop_mask = random_values <= dropout_ratios[:, None]
    result[drop_mask] = result[:, 0, :].unsqueeze(1).expand_as(result)[drop_mask]
    scales = torch.empty(
        batch_size, 1, 1, device=points.device
    ).uniform_(
        0.8, 1.25, generator=generator
    )
    shifts = torch.empty(
        batch_size, 1, 3, device=points.device
    ).uniform_(
        -0.1, 0.1, generator=generator
    )
    return result * scales + shifts


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    num_classes: int,
    seed: int,
    fps_mode: str,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    labels: list[int] = []
    predictions: list[int] = []
    object_ids: list[str] = []

    # FPS chooses a random starting point. A fixed eval seed makes checkpoint
    # comparisons reproducible without changing the official test protocol.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    for batch in loader:
        points = batch["points"].to(device, non_blocking=True)
        fps1 = batch["fps1"].to(device, non_blocking=True)
        fps2 = batch["fps2"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_amp
        ):
            if fps_mode == "precomputed":
                logits = model(points, fps1, fps2)
            else:
                logits = model(points)
            loss = criterion(logits, targets)
        total_loss += float(loss.item()) * targets.shape[0]
        total_samples += targets.shape[0]
        labels.extend(targets.cpu().tolist())
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        object_ids.extend(batch["object_id"])

    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    return {
        "loss": total_loss / max(total_samples, 1),
        "overall_accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(
            np.mean(
                [
                    (y_pred[y_true == label] == label).mean()
                    for label in range(num_classes)
                    if np.any(y_true == label)
                ]
            )
        ),
        "labels": y_true,
        "predictions": y_pred,
        "object_ids": np.asarray(object_ids),
    }


def save_predictions(path: Path, result: dict[str, object]) -> None:
    np.savez_compressed(
        path,
        labels=result["labels"],
        predictions=result["predictions"],
        object_ids=result["object_ids"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the public FG3D Car PointNet++ MSG protocol "
            "(1024 xyz, SGD, 250 epochs)."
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
        / "pointnet2_msg_public_protocol",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--epoch-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument(
        "--fps-mode",
        choices=["precomputed", "dynamic"],
        default="precomputed",
        help=(
            "Precomputed FPS removes tens of thousands of sequential loops "
            "on Windows. Dynamic mode exactly recomputes FPS every forward."
        ),
    )
    parser.add_argument("--progress-every", type=int, default=10)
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
    set_seed(args.seed)

    run_dir = args.out_dir / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {
        "model": "PointNet2MSG",
        "input_channels": 3,
        "dropout1": 0.4,
        "dropout2": 0.5,
        "ball_query_mode": "official",
        "optimizer": "SGD",
        "scheduler": "CosineAnnealingLR",
        "eta_min": args.learning_rate / 100.0,
        "augmentation": "official random dropout + scale + shift",
        "fps_mode": args.fps_mode,
        "train_split": "all official train objects",
        "test_split": "official test objects",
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
        args.dataset_dir, "official_train", augment=False, seed=args.seed
    )
    test_dataset = CarPointDataset(
        args.dataset_dir, "official_test", augment=False, seed=args.seed
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )
    augment_generator = torch.Generator(device=device).manual_seed(
        args.seed + 104729
    )

    model = PointNet2MSG(
        num_classes=num_classes,
        dropout1=0.4,
        dropout2=0.5,
        ball_query_mode="official",
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate / 100.0,
    )

    print(f"Model parameters: {parameter_count(model):,}")
    print(
        f"Official train: {len(train_dataset)}, "
        f"official test: {len(test_dataset)}"
    )
    print(
        "Protocol: xyz only, batch 24, SGD lr=0.01, "
        "cosine 250 epochs, official yanx27 augmentations."
    )

    history_path = run_dir / "history.csv"
    history: list[dict[str, object]] = []
    best_accuracy = -1.0
    best_epoch = -1
    start_epoch = 0
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        augment_generator.set_state(
            checkpoint["augment_generator"].cpu()
        )
        start_epoch = int(checkpoint["epoch"])
        best_accuracy = float(checkpoint["best_accuracy"])
        best_epoch = int(checkpoint["best_epoch"])
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as handle:
                history = list(csv.DictReader(handle))
        print(
            f"Resuming after epoch {start_epoch}; "
            f"best={best_accuracy:.4f} at {best_epoch}."
        )

    for epoch in range(start_epoch, epoch_limit):
        model.train()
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
                if args.fps_mode == "precomputed":
                    logits = model(points, fps1, fps2)
                else:
                    logits = model(points)
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * targets.shape[0]
            seen += targets.shape[0]
            if (
                args.progress_every
                and batch_index % args.progress_every == 0
            ):
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "batch": batch_index,
                            "batches": len(train_loader),
                            "running_loss": running_loss / max(seen, 1),
                        }
                    ),
                    flush=True,
                )
        scheduler.step()

        row: dict[str, object] = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(seen, 1),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        should_evaluate = (
            (epoch + 1) % args.eval_every == 0 or epoch + 1 == epoch_limit
        )
        if should_evaluate:
            test_result = evaluate(
                model,
                test_loader,
                criterion,
                device,
                use_amp,
                num_classes,
                seed=1000 + args.seed,
                fps_mode=args.fps_mode,
            )
            test_accuracy = float(test_result["overall_accuracy"])
            row |= {
                "test_loss": test_result["loss"],
                "test_overall_accuracy": test_accuracy,
                "test_macro_f1": test_result["macro_f1"],
                "test_balanced_accuracy": test_result["balanced_accuracy"],
            }
            if test_accuracy > best_accuracy:
                best_accuracy = test_accuracy
                best_epoch = epoch + 1
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": best_epoch,
                        "test_metrics": {
                            key: value
                            for key, value in test_result.items()
                            if key
                            not in {"labels", "predictions", "object_ids"}
                        },
                        "args": vars(args),
                    },
                    best_path,
                )
                save_predictions(
                    run_dir / "predictions_best_test.npz", test_result
                )
        row["seconds"] = time.time() - started
        row["best_test_accuracy"] = best_accuracy
        row["best_epoch"] = best_epoch
        history.append(row)
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "augment_generator": augment_generator.get_state(),
                "epoch": epoch + 1,
                "best_accuracy": best_accuracy,
                "best_epoch": best_epoch,
            },
            last_path,
        )

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch_limit,
            "best_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "args": vars(args),
        },
        run_dir / "final.pt",
    )
    print(
        json.dumps(
            {
                "done": True,
                "last_epoch": epoch_limit,
                "best_test_accuracy": best_accuracy,
                "best_epoch": best_epoch,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
