from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from diagnostic.data import CarPointDataset
from diagnostic.dgcnn import DGCNNStandard
from diagnostic.pointnet2 import PointNet2SSG
from diagnostic.train_controlled_baseline import InMemoryCarDataset


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "work" / "data" / "Chair_clean70_15_15"
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
PROBE_ROOT = RESULTS_ROOT / "clean_probes"
OUTPUT_ROOT = ROOT / "outputs"
ORIGINAL_GEOMETRY = Path(
    ROOT / "data" / "fg3d" / "Chair_1024" / "geometry_features.npz"
)
CROSS_ARCH_SUMMARY = (
    OUTPUT_ROOT / "cross_architecture_diagnosis_2026-11-08.json"
)
ORIGINAL_PAIRS = [
    ("armchair", "ball"),
    ("armchair", "easy"),
    ("armchair", "morris"),
    ("ball", "high"),
    ("easy", "morris"),
]


def pool_features(features: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            features.mean(dim=-1),
            features.max(dim=-1).values,
        ],
        dim=-1,
    )


@torch.inference_mode()
def extract_pointnet_features(
    model: PointNet2SSG,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    captured: dict[str, torch.Tensor] = {}

    def capture_spatial(name: str):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                tensor = output[1]
            else:
                tensor = output
            captured[name] = pool_features(tensor.detach().float()).cpu()

        return hook

    def capture_vector(name: str):
        def hook(_module, inputs):
            captured[name] = inputs[0].detach().float().cpu()

        return hook

    handles = [
        model.sa1.register_forward_hook(capture_spatial("sa1")),
        model.sa2.register_forward_hook(capture_spatial("sa2")),
        model.sa3.register_forward_hook(capture_spatial("sa3")),
        model.head[-1].register_forward_pre_hook(capture_vector("head")),
    ]
    layers = ("sa1", "sa2", "sa3", "head")
    arrays = run_loader(
        model,
        loader,
        device,
        captured,
        layers,
    )
    for handle in handles:
        handle.remove()
    return arrays


@torch.inference_mode()
def extract_dgcnn_features(
    model: DGCNNStandard,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    captured: dict[str, torch.Tensor] = {}

    def capture_spatial(name: str):
        def hook(_module, _inputs, output):
            captured[name] = pool_features(output.detach().float()).cpu()

        return hook

    def capture_vector(name: str):
        def hook(_module, inputs):
            captured[name] = inputs[0].detach().float().cpu()

        return hook

    handles = [
        model.edge1.register_forward_hook(capture_spatial("edge1")),
        model.edge2.register_forward_hook(capture_spatial("edge2")),
        model.edge3.register_forward_hook(capture_spatial("edge3")),
        model.edge4.register_forward_hook(capture_spatial("edge4")),
        model.projection.register_forward_hook(
            capture_spatial("projection")
        ),
        model.classifier[0].register_forward_pre_hook(capture_vector("head")),
    ]
    layers = ("edge1", "edge2", "edge3", "edge4", "projection", "head")
    arrays = run_loader(
        model,
        loader,
        device,
        captured,
        layers,
    )
    for handle in handles:
        handle.remove()
    return arrays


@torch.inference_mode()
def run_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    captured: dict[str, torch.Tensor],
    layers: tuple[str, ...],
) -> dict[str, np.ndarray]:
    arrays: dict[str, list[np.ndarray] | list[str]] = {
        "labels": [],
        "object_ids": [],
    }
    for layer in layers:
        arrays[layer] = []
    model.eval()
    for batch in loader:
        points = batch["points"].to(device, non_blocking=True)
        fps1 = batch["fps1"].to(device, non_blocking=True)
        fps2 = batch["fps2"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            model(points, fps1, fps2)
        arrays["labels"].append(batch["label"].numpy().astype(np.int64))
        arrays["object_ids"].extend(batch["object_id"])
        for layer in layers:
            arrays[layer].append(captured[layer].numpy())
    return {
        key: np.concatenate(value, axis=0)
        if isinstance(value[0], np.ndarray)
        else np.asarray(value)
        for key, value in arrays.items()
    }


def load_geometry(object_ids: np.ndarray) -> np.ndarray:
    geometry = np.load(ORIGINAL_GEOMETRY, allow_pickle=True)
    index = {
        str(object_id): row
        for row, object_id in enumerate(geometry["object_ids"])
    }
    rows = [index[str(object_id)] for object_id in object_ids]
    return geometry["features"][rows].reshape(len(rows), -1)


def fit_pair_probe(
    features: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    first: int,
    second: int,
    seed: int,
) -> tuple[float, float, float]:
    mask = (labels == first) | (labels == second)
    values = features[mask]
    target = (labels[mask] == second).astype(np.int64)
    pair_splits = splits[mask]
    x_train = values[pair_splits == "train"]
    y_train = target[pair_splits == "train"]
    x_val = values[pair_splits == "val"]
    y_val = target[pair_splits == "val"]
    x_test = values[pair_splits == "test"]
    y_test = target[pair_splits == "test"]
    component_count = min(64, x_train.shape[0] - 1, x_train.shape[1])
    best = None
    for regularization in (0.01, 0.1, 1.0):
        model = make_pipeline(
            StandardScaler(),
            PCA(n_components=component_count, random_state=seed),
            LogisticRegression(
                C=regularization,
                class_weight="balanced",
                max_iter=3000,
                random_state=seed,
            ),
        )
        model.fit(x_train, y_train)
        validation_auc = roc_auc_score(
            y_val,
            model.predict_proba(x_val)[:, 1],
        )
        if best is None or validation_auc > best[0]:
            best = (validation_auc, regularization, model)
    _, regularization, model = best
    scores = model.predict_proba(x_test)[:, 1]
    predictions = model.predict(x_test)
    return (
        float(roc_auc_score(y_test, scores)),
        float(balanced_accuracy_score(y_test, predictions)),
        float(regularization),
    )


def selected_pairs() -> list[tuple[str, str]]:
    pairs = set(ORIGINAL_PAIRS)
    summary = json.loads(CROSS_ARCH_SUMMARY.read_text(encoding="utf-8"))
    for first, second in summary["common_stable_directions"]:
        pairs.add(tuple(sorted((first, second))))
    return sorted(pairs)


def extract_architecture(
    architecture: str,
    metadata: dict[str, object],
    pairs: list[tuple[str, str]],
) -> list[dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(metadata["class_to_idx"])
    if architecture == "pointnet2_ssg":
        model = PointNet2SSG(
            num_classes=num_classes,
            dropout=0.5,
            ball_query_mode="official",
            width_preset="base",
        )
        extractor = extract_pointnet_features
    elif architecture == "dgcnn":
        model = DGCNNStandard(num_classes=num_classes, dropout=0.5)
        extractor = extract_dgcnn_features
    else:
        raise ValueError(architecture)
    checkpoint = torch.load(
        RESULTS_ROOT / architecture / "seed_0" / "best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    probe_dir = PROBE_ROOT / architecture
    probe_dir.mkdir(parents=True, exist_ok=True)
    split_features = {}
    for split in ("train", "val", "test"):
        feature_path = probe_dir / f"features_{split}.npz"
        if feature_path.exists():
            cached = np.load(feature_path, allow_pickle=True)
            split_features[split] = {
                key: cached[key] for key in cached.files
            }
            print(
                f"{architecture} loaded cached {split}: "
                f"{len(split_features[split]['labels'])}",
                flush=True,
            )
            continue
        dataset = CarPointDataset(
            DATASET_DIR,
            split,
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
        extracted = extractor(model, loader, device)
        extracted["geometry"] = load_geometry(extracted["object_ids"])
        extracted["splits"] = np.full(
            len(extracted["labels"]),
            split,
            dtype="<U5",
        )
        split_features[split] = extracted
        print(
            f"{architecture} extracted {split}: "
            f"{len(extracted['labels'])}",
            flush=True,
        )
        np.savez_compressed(
            feature_path,
            **split_features[split],
        )

    layers = [
        key
        for key in split_features["train"]
        if key not in {"labels", "object_ids", "splits"}
    ]
    merged = {
        key: np.concatenate(
            [split_features[split][key] for split in ("train", "val", "test")],
            axis=0,
        )
        for key in ["labels", "object_ids", "splits", *layers]
    }
    class_to_index = metadata["class_to_idx"]
    rows = []
    for first_name, second_name in pairs:
        first = int(class_to_index[first_name])
        second = int(class_to_index[second_name])
        for layer in layers:
            auc, balanced_accuracy, regularization = fit_pair_probe(
                merged[layer],
                merged["labels"],
                merged["splits"],
                first,
                second,
                seed=0,
            )
            rows.append(
                {
                    "architecture": architecture,
                    "pair": f"{first_name}-{second_name}",
                    "layer": layer,
                    "test_auc": auc,
                    "test_balanced_accuracy": balanced_accuracy,
                    "selected_c": regularization,
                }
            )
    return rows


def main() -> None:
    metadata = json.loads(
        (DATASET_DIR / "dataset.json").read_text(encoding="utf-8")
    )
    pairs = selected_pairs()
    rows = []
    for architecture in ("pointnet2_ssg", "dgcnn"):
        rows.extend(
            extract_architecture(
                architecture,
                metadata,
                pairs,
            )
        )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    probe_csv = OUTPUT_ROOT / "clean_layerwise_probe_2026-11-08.csv"
    with probe_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "protocol": "clean 70/15/15; probe fit on train, selected on val, evaluated on internal test",
        "pairs": ["-".join(pair) for pair in pairs],
        "architectures": ["pointnet2_ssg", "dgcnn"],
        "rows": rows,
        "output_csv": str(probe_csv),
    }
    (OUTPUT_ROOT / "clean_layerwise_probe_2026-11-08.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
