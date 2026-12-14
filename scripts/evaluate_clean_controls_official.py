from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostic.data import CarPointDataset  # noqa: E402
from diagnostic.hierarchy import ConfusionClusterClassifier  # noqa: E402
from diagnostic.pointnet2 import PointNet2SSG  # noqa: E402
from diagnostic.train_controlled_baseline import InMemoryCarDataset  # noqa: E402


DATASET_DIR = ROOT / "work" / "data" / "Chair_clean70_15_15"
CONTROL_ROOT = (
    ROOT
    / "work"
    / "results"
    / "Chair_clean70_15_15"
    / "clean_controls"
)


def load_model(
    task: str,
    seed: int,
    num_classes: int,
    device: torch.device,
) -> torch.nn.Module:
    run_dir = CONTROL_ROOT / task / f"seed_{seed}"
    checkpoint = torch.load(
        run_dir / "best.pt",
        map_location=device,
        weights_only=False,
    )
    if task == "ordinary_extra":
        model = PointNet2SSG(
            num_classes=num_classes,
            dropout=0.5,
            ball_query_mode="official",
            width_preset="base",
        )
    elif task in {"conditional_random3", "conditional_targeted_directions"}:
        config = json.loads(
            (run_dir / "config.json").read_text(encoding="utf-8")
        )
        groups = [
            [int(index) for index in group]
            for group in config["hierarchy_groups"]
        ]
        model = ConfusionClusterClassifier(
            num_classes=num_classes,
            groups=groups,
            dropout=0.5,
            ball_query_mode="official",
            width_preset=config["width_preset"],
            output_blend=float(
                config.get("hierarchy_output_blend", 1.0)
            ),
        )
    else:
        raise ValueError(task)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    labels = []
    predictions = []
    confidences = []
    logits = []
    object_ids = []
    for batch in loader:
        points = batch["points"].to(device, non_blocking=True)
        fps1 = batch["fps1"].to(device, non_blocking=True)
        fps2 = batch["fps2"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = model(points, fps1, fps2).float()
        confidence, predicted = output.softmax(dim=-1).max(dim=-1)
        labels.append(batch["label"].numpy().astype(np.int64))
        predictions.append(predicted.cpu().numpy().astype(np.int64))
        confidences.append(confidence.cpu().numpy().astype(np.float32))
        logits.append(output.cpu().numpy())
        object_ids.extend(batch["object_id"])
    return {
        "labels": np.concatenate(labels),
        "predictions": np.concatenate(predictions),
        "confidences": np.concatenate(confidences),
        "logits": np.concatenate(logits),
        "object_ids": np.asarray(object_ids),
    }


def main() -> None:
    metadata = json.loads(
        (DATASET_DIR / "dataset.json").read_text(encoding="utf-8")
    )
    num_classes = len(metadata["class_to_idx"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CarPointDataset(
        DATASET_DIR,
        "official_test",
        augment=False,
        seed=0,
    )
    dataset = InMemoryCarDataset(dataset)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    for task, seeds in (
        ("ordinary_extra", range(3, 6)),
        ("conditional_random3", range(3)),
        ("conditional_targeted_directions", range(3)),
    ):
        for seed in seeds:
            run_dir = CONTROL_ROOT / task / f"seed_{seed}"
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                raise FileNotFoundError(metrics_path)
            prediction_path = run_dir / "predictions_official_test.npz"
            if prediction_path.exists():
                print(f"skip existing {task} seed={seed}", flush=True)
                continue
            print(f"evaluating {task} seed={seed}", flush=True)
            model = load_model(task, seed, num_classes, device)
            result = evaluate_model(model, loader, device)
            np.savez_compressed(
                prediction_path,
                **result,
            )


if __name__ == "__main__":
    main()
