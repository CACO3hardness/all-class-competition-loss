from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

from diagnostic.pointnet2 import farthest_point_sample, index_points


def category_files(category: str) -> dict[str, str]:
    return {
        "train": f"{category}_off_train.txt",
        "test": f"{category}_off_test.txt",
    }


def stable_seed(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def read_name_list(path: Path) -> list[str]:
    return [
        line.strip().replace("\\", "/").lstrip("./")
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]


def extract_category_archive(
    download_dir: Path,
    extract_dir: Path,
    category: str,
) -> None:
    archive = download_dir / f"{category}_off.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Missing archive: {archive}")
    marker = extract_dir / ".extract_complete"
    if marker.exists():
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(archive), str(extract_dir))
    marker.write_text("ok", encoding="utf-8")


def resolve_split_entry(
    entry: str,
    by_relative: dict[str, Path],
    by_name: dict[str, list[Path]],
) -> Path:
    key = entry.replace("\\", "/").lstrip("./")
    if key in by_relative:
        return by_relative[key]

    suffix_matches = [
        path for rel, path in by_relative.items() if rel.endswith("/" + key)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]

    name = Path(key).name
    matches = by_name.get(name, [])
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Split entry {entry!r} did not match any extracted OFF file.")
    raise RuntimeError(
        f"Split entry {entry!r} is ambiguous; matched {len(matches)} files named {name!r}."
    )


def infer_class_name(
    path: Path,
    root: Path,
    subcategories: set[str],
    category: str,
) -> str:
    relative_parts = path.relative_to(root).parts
    for part in reversed(relative_parts[:-1]):
        if part in subcategories:
            return part
    ignored_parts = {
        f"{category.lower()}_off",
        category.lower(),
        "off",
        "models",
    }
    for part in reversed(relative_parts[:-1]):
        if part.lower() not in ignored_parts:
            return part
    stem = path.stem
    for category in sorted(subcategories, key=len, reverse=True):
        if stem == category or stem.startswith(category + "_"):
            return category
    raise RuntimeError(
        f"Cannot infer class from {path}. The archive layout does not expose a class directory."
    )


def sample_mesh(mesh_path: Path, num_points: int) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Not a valid triangle mesh: {mesh_path}")

    points, face_indices = mesh.sample(
        num_points, return_index=True, seed=stable_seed(str(mesh_path))
    )
    points = np.asarray(points, dtype=np.float32)
    normals = np.asarray(mesh.face_normals[face_indices], dtype=np.float32)

    center = points.mean(axis=0, keepdims=True)
    points = points - center
    radius = np.linalg.norm(points, axis=1).max()
    if not np.isfinite(radius) or radius <= 1e-8:
        raise ValueError(f"Degenerate point cloud: {mesh_path}")
    points = points / radius
    return points, normals


@torch.inference_mode()
def add_fps_indices(
    records: list[dict[str, object]],
    cloud_dir: Path,
    batch_size: int = 128,
) -> None:
    """Precompute FPS indices shared across rigid augmentation and model seeds.

    Jitter is applied after FPS selection. This keeps the sampled point indices
    fixed and removes hundreds of Python-level FPS iterations from every
    training batch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for start in tqdm(
        range(0, len(records), batch_size),
        desc="Precomputing FPS indices",
        unit="batch",
    ):
        batch_records = records[start : start + batch_size]
        arrays = [
            np.load(cloud_dir / f"{record['object_id']}.npz") for record in batch_records
        ]
        points = torch.from_numpy(
            np.stack([array["points"] for array in arrays])
        ).to(device)
        fps1 = farthest_point_sample(points, 512)
        points1 = index_points(points, fps1)
        fps2 = farthest_point_sample(points1, 128)
        for offset, (record, data) in enumerate(zip(batch_records, arrays)):
            np.savez_compressed(
                cloud_dir / f"{record['object_id']}.npz",
                points=data["points"],
                normals=data["normals"],
                fps1=fps1[offset].cpu().numpy().astype(np.int32),
                fps2=fps2[offset].cpu().numpy().astype(np.int32),
            )


def make_manifest(
    extract_dir: Path,
    download_dir: Path,
    output_dir: Path,
    num_points: int,
    val_fraction: float,
    category: str = "Car",
) -> Path:
    all_off = sorted(extract_dir.rglob("*.off"))
    if not all_off:
        raise FileNotFoundError(f"No OFF files found below {extract_dir}")

    by_relative = {
        path.relative_to(extract_dir).as_posix().lower(): path for path in all_off
    }
    by_name: dict[str, list[Path]] = {}
    for path in all_off:
        by_name.setdefault(path.name.lower(), []).append(path)

    split_files = category_files(category)
    subcategory_path = download_dir / f"{category}_subcategories.txt"
    subcategories = set(read_name_list(subcategory_path))
    if not subcategories:
        raise ValueError(f"No subcategories found in {subcategory_path}")

    records: list[dict[str, object]] = []
    for official_split, filename in split_files.items():
        split_path = download_dir / filename
        entries = read_name_list(split_path)
        for entry in entries:
            normalized = entry.replace("\\", "/")
            keys = [normalized]
            if not normalized.lower().endswith(".off"):
                keys.append(normalized + ".off")

            mesh_path = None
            for key in keys:
                try:
                    mesh_path = resolve_split_entry(
                        key.lower(), by_relative, by_name
                    )
                    break
                except (FileNotFoundError, RuntimeError):
                    continue
            if mesh_path is None:
                raise FileNotFoundError(f"Cannot resolve split entry {entry!r}")

            class_name = infer_class_name(
                mesh_path,
                extract_dir,
                subcategories,
                category,
            )
            source_rel = mesh_path.relative_to(extract_dir).as_posix()
            object_id = hashlib.sha1(source_rel.encode("utf-8")).hexdigest()[:16]
            records.append(
                {
                    "object_id": object_id,
                    "class_name": class_name,
                    "official_split": official_split,
                    "source_rel": source_rel,
                    "mesh_path": mesh_path,
                }
            )

    seen_ids = {record["object_id"] for record in records}
    if len(seen_ids) != len(records):
        raise RuntimeError("Duplicate object IDs found in train/test manifests.")

    train_records = [
        record for record in records if record["official_split"] == "train"
    ]
    train_indices = np.arange(len(train_records))
    train_labels = [str(record["class_name"]) for record in train_records]
    fit_idx, val_idx = train_test_split(
        train_indices,
        test_size=val_fraction,
        random_state=0,
        stratify=train_labels,
    )
    fit_set = set(int(i) for i in fit_idx)
    val_set = set(int(i) for i in val_idx)
    for i, record in enumerate(train_records):
        record["split"] = "train" if i in fit_set else "val"
    test_records = [
        record for record in records if record["official_split"] == "test"
    ]
    for record in test_records:
        record["split"] = "test"

    class_names = sorted(subcategories)
    class_to_idx = {name: index for index, name in enumerate(class_names)}

    cloud_dir = output_dir / "clouds"
    cloud_dir.mkdir(parents=True, exist_ok=True)
    for record in tqdm(
        records,
        desc=f"Sampling {category} meshes",
        unit="mesh",
    ):
        class_name = str(record["class_name"])
        if class_name not in class_to_idx:
            raise RuntimeError(
                f"Class directory {class_name!r} is absent from "
                f"{subcategory_path.name}. "
                f"Known classes: {sorted(class_to_idx)}"
            )
        mesh_path = Path(record.pop("mesh_path"))
        object_id = str(record["object_id"])
        cloud_path = cloud_dir / f"{object_id}.npz"
        if not cloud_path.exists():
            points, normals = sample_mesh(mesh_path, num_points)
            np.savez_compressed(cloud_path, points=points, normals=normals)
        record["label"] = int(class_to_idx[class_name])
        record["num_points"] = int(num_points)
        record["cloud_rel"] = cloud_path.relative_to(output_dir).as_posix()

    add_fps_indices(records, cloud_dir)

    manifest_path = output_dir / "manifest.csv"
    fieldnames = [
        "object_id",
        "class_name",
        "label",
        "official_split",
        "split",
        "source_rel",
        "cloud_rel",
        "num_points",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    metadata = {
        "dataset": "FG3D",
        "category": category,
        "num_points": int(num_points),
        "validation_fraction": float(val_fraction),
        "validation_seed": 0,
        "class_to_idx": class_to_idx,
        "num_objects": len(records),
        "num_train": len(fit_set),
        "num_val": len(val_set),
        "num_test": len(test_records),
        "split_source": {
            key: str(download_dir / value)
            for key, value in split_files.items()
        },
    }
    (output_dir / "dataset.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest_path


def prepare_dataset(
    download_dir: Path,
    extract_dir: Path,
    output_dir: Path,
    num_points: int,
    val_fraction: float,
    category: str = "Car",
) -> Path:
    extract_category_archive(download_dir, extract_dir, category)
    return make_manifest(
        extract_dir=extract_dir,
        download_dir=download_dir,
        output_dir=output_dir,
        num_points=num_points,
        val_fraction=val_fraction,
        category=category,
    )


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool
    yaw_range: float = math.pi
    scale_min: float = 0.9
    scale_max: float = 1.1
    translate: float = 0.01
    jitter_std: float = 0.005


class CarPointDataset(Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        split: str,
        augment: bool,
        seed: int = 0,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.split = split
        self.augment = augment
        self.epoch = 0
        self.seed = seed

        with (dataset_dir / "manifest.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            rows = list(csv.DictReader(handle))
        if split == "official_train":
            self.records = [
                row for row in rows if row["official_split"] == "train"
            ]
        elif split == "official_test":
            self.records = [
                row for row in rows if row["official_split"] == "test"
            ]
        else:
            self.records = [row for row in rows if row["split"] == split]
        if not self.records:
            raise ValueError(f"No records for split={split!r}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        data = np.load(self.dataset_dir / record["cloud_rel"])
        points = torch.from_numpy(data["points"].copy())
        fps1 = torch.from_numpy(data["fps1"].astype(np.int64))
        fps2 = torch.from_numpy(data["fps2"].astype(np.int64))
        label = torch.tensor(int(record["label"]), dtype=torch.long)

        if self.augment:
            generator = torch.Generator().manual_seed(
                stable_seed(f"{self.seed}:{self.epoch}:{record['object_id']}")
            )
            yaw = (
                torch.rand(1, generator=generator).item() * 2.0 - 1.0
            ) * math.pi
            cosine, sine = math.cos(yaw), math.sin(yaw)
            rotation = torch.tensor(
                [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
            points = points @ rotation.T
            scale = (
                torch.rand(1, generator=generator).item() * 0.2 + 0.9
            )
            points = points * scale
            translation = (
                torch.rand(3, generator=generator) * 0.02 - 0.01
            )
            points = points + translation
            jitter = torch.randn(points.shape, generator=generator) * 0.005
            points = points + jitter

        return {
            "points": points,
            "fps1": fps1,
            "fps2": fps2,
            "label": label,
            "object_id": record["object_id"],
            "index": torch.tensor(index, dtype=torch.long),
        }
