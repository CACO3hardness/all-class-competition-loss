from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from clean_layerwise_probe import (  # noqa: E402
    extract_dgcnn_features,
    extract_pointnet_features,
    fit_pair_probe,
    selected_pairs,
)
from diagnostic.data import CarPointDataset  # noqa: E402
from diagnostic.dgcnn import DGCNNStandard  # noqa: E402
from diagnostic.pointnet2 import PointNet2SSG  # noqa: E402
from diagnostic.train_controlled_baseline import InMemoryCarDataset  # noqa: E402


DATASET_DIR = ROOT / "work" / "data" / "Chair_clean70_15_15"
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
PROBE_ROOT = RESULTS_ROOT / "clean_probes"
OUTPUT_ROOT = ROOT / "outputs"
MODEL_NAMES = {
    "pointnet2_ssg": "PointNet++ SSG",
    "dgcnn": "DGCNN",
}


def build_model(
    architecture: str,
    num_classes: int,
    device: torch.device,
) -> torch.nn.Module:
    if architecture == "pointnet2_ssg":
        model = PointNet2SSG(
            num_classes=num_classes,
            dropout=0.5,
            ball_query_mode="official",
            width_preset="base",
        )
    else:
        model = DGCNNStandard(num_classes=num_classes, dropout=0.5)
    checkpoint = torch.load(
        RESULTS_ROOT / architecture / "seed_0" / "best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def evaluate_models(
    architecture: str,
    metadata: dict[str, object],
    device: torch.device,
) -> list[dict[str, object]]:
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
    results = []
    for seed in range(3):
        result_dir = RESULTS_ROOT / architecture / f"seed_{seed}"
        prediction_path = result_dir / "predictions_official_test.npz"
        if prediction_path.exists():
            saved = np.load(prediction_path, allow_pickle=True)
            label_array = saved["labels"].astype(np.int64)
            prediction_array = saved["predictions"].astype(np.int64)
            results.append(
                {
                    "architecture": architecture,
                    "seed": seed,
                    "labels": label_array,
                    "predictions": prediction_array,
                    "confidences": saved["confidences"],
                    "logits": saved["logits"],
                    "object_ids": saved["object_ids"].astype(str),
                    "overall_accuracy": float(
                        np.mean(label_array == prediction_array)
                    ),
                    "macro_f1": float(
                        f1_score(
                            label_array,
                            prediction_array,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(
                            label_array,
                            prediction_array,
                        )
                    ),
                }
            )
            continue
        if architecture == "pointnet2_ssg":
            model = PointNet2SSG(
                num_classes=len(metadata["class_to_idx"]),
                dropout=0.5,
                ball_query_mode="official",
                width_preset="base",
            )
        else:
            model = DGCNNStandard(
                num_classes=len(metadata["class_to_idx"]),
                dropout=0.5,
            )
        checkpoint = torch.load(
            RESULTS_ROOT / architecture / f"seed_{seed}" / "best.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        model.eval()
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
                output = model(points, fps1, fps2)
            output = output.float()
            confidence, predicted = output.softmax(dim=-1).max(dim=-1)
            labels.append(batch["label"].numpy().astype(np.int64))
            predictions.append(predicted.cpu().numpy().astype(np.int64))
            confidences.append(confidence.cpu().numpy().astype(np.float32))
            logits.append(output.cpu().numpy())
            object_ids.extend(batch["object_id"])
        label_array = np.concatenate(labels)
        prediction_array = np.concatenate(predictions)
        result = {
            "architecture": architecture,
            "seed": seed,
            "labels": label_array,
            "predictions": prediction_array,
            "confidences": np.concatenate(confidences),
            "logits": np.concatenate(logits),
            "object_ids": np.asarray(object_ids),
            "overall_accuracy": float(
                np.mean(label_array == prediction_array)
            ),
            "macro_f1": float(
                f1_score(
                    label_array,
                    prediction_array,
                    average="macro",
                    zero_division=0,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    label_array,
                    prediction_array,
                )
            ),
        }
        np.savez_compressed(
            result_dir / "predictions_official_test.npz",
            labels=label_array,
            predictions=prediction_array,
            confidences=result["confidences"],
            logits=result["logits"],
            object_ids=result["object_ids"],
        )
        results.append(result)
    return results


def main() -> None:
    metadata = json.loads(
        (DATASET_DIR / "dataset.json").read_text(encoding="utf-8")
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results: dict[str, list[dict[str, object]]] = {}
    for architecture in MODEL_NAMES:
        print(f"Evaluating official test: {architecture}", flush=True)
        all_results[architecture] = evaluate_models(
            architecture,
            metadata,
            device,
        )

    summary_rows = []
    for architecture, results in all_results.items():
        for result in results:
            summary_rows.append(
                {
                    "architecture": architecture,
                    "architecture_name": MODEL_NAMES[architecture],
                    "seed": result["seed"],
                    "overall_accuracy": result["overall_accuracy"],
                    "macro_f1": result["macro_f1"],
                    "balanced_accuracy": result["balanced_accuracy"],
                    "errors": int(
                        np.sum(
                            result["labels"] != result["predictions"]
                        )
                    ),
                }
            )

    output_csv = OUTPUT_ROOT / "official_test_model_metrics_2026-11-08.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    pairs = selected_pairs()
    class_to_index = metadata["class_to_idx"]
    probe_rows = []
    for architecture in MODEL_NAMES:
        cached_train = np.load(
            PROBE_ROOT / architecture / "features_train.npz",
            allow_pickle=True,
        )
        cached_val = np.load(
            PROBE_ROOT / architecture / "features_val.npz",
            allow_pickle=True,
        )
        train_arrays = {key: cached_train[key] for key in cached_train.files}
        val_arrays = {key: cached_val[key] for key in cached_val.files}
        layers = ["head"]
        merged = {
            key: np.concatenate(
                [train_arrays[key], val_arrays[key]],
                axis=0,
            )
            for key in ["labels", "object_ids", "splits", *layers]
        }

        model = build_model(
            architecture,
            len(class_to_index),
            device,
        )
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
        if architecture == "pointnet2_ssg":
            official_features = extract_pointnet_features(
                model,
                loader,
                device,
            )
        else:
            official_features = extract_dgcnn_features(
                model,
                loader,
                device,
            )
        merged["labels"] = np.concatenate(
            [merged["labels"], official_features["labels"]]
        )
        merged["object_ids"] = np.concatenate(
            [merged["object_ids"], official_features["object_ids"]]
        )
        merged["splits"] = np.concatenate(
            [
                merged["splits"],
                np.full(
                    len(official_features["labels"]),
                    "test",
                    dtype="<U5",
                ),
            ]
        )
        for layer in layers:
            merged[layer] = np.concatenate(
                [merged[layer], official_features[layer]]
            )

        for first_name, second_name in pairs:
            first = int(class_to_index[first_name])
            second = int(class_to_index[second_name])
            auc, balanced_accuracy, regularization = fit_pair_probe(
                merged["head"],
                merged["labels"],
                merged["splits"],
                first,
                second,
                seed=0,
            )
            seed_exact_ba = []
            seed_pair_substitution = []
            seed_third_class = []
            seed_margin_auc = []
            for result in all_results[architecture]:
                labels = result["labels"]
                predictions = result["predictions"]
                logits = result["logits"]
                mask = (labels == first) | (labels == second)
                seed_exact_ba.append(
                    (
                        float(np.mean(predictions[labels == first] == first))
                        + float(np.mean(predictions[labels == second] == second))
                    )
                    / 2.0
                )
                pair_mask = np.isin(predictions[mask], [first, second])
                seed_pair_substitution.append(
                    float(
                        np.mean(
                            pair_mask & (predictions[mask] != labels[mask])
                        )
                    )
                )
                seed_third_class.append(float(np.mean(~pair_mask)))
                pair_target = (labels[mask] == second).astype(np.int64)
                pair_margin = logits[mask, second] - logits[mask, first]
                seed_margin_auc.append(
                    float(roc_auc_score(pair_target, pair_margin))
                )
            probe_rows.append(
                {
                    "architecture": architecture,
                    "pair": f"{first_name}-{second_name}",
                    "head_auc": auc,
                    "probe_balanced_accuracy": balanced_accuracy,
                    "network_exact_balanced_accuracy": float(
                        np.mean(seed_exact_ba)
                    ),
                    "network_margin_auc": float(
                        np.mean(seed_margin_auc)
                    ),
                    "pair_substitution": float(
                        np.mean(seed_pair_substitution)
                    ),
                    "third_class_rate": float(
                        np.mean(seed_third_class)
                    ),
                    "selected_c": regularization,
                }
            )

    probe_csv = OUTPUT_ROOT / "official_test_probe_metrics_2026-11-08.csv"
    with probe_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(probe_rows[0]))
        writer.writeheader()
        writer.writerows(probe_rows)

    means = {}
    for architecture, results in all_results.items():
        means[architecture] = {
            key: float(
                np.mean([result[key] for result in results])
            )
            for key in (
                "overall_accuracy",
                "macro_f1",
                "balanced_accuracy",
            )
        }
    lines = [
        "# 官方 test 外部确认",
        "",
        "日期：2026-11-08",
        "",
        "## 冻结说明",
        "",
        "- 六个模型在内部 train/val 上完成选择和冻结。",
        "- 探针 C 值只由 clean train/val 选择。",
        "- 本报告只做一次官方 test 外部评估，不据此修改模型或规则。",
        "",
        "## 模型结果",
        "",
        "| 架构 | OA | macro-F1 | balanced accuracy |",
        "|---|---:|---:|---:|",
    ]
    for architecture, name in MODEL_NAMES.items():
        mean = means[architecture]
        lines.append(
            f"| {name} | {mean['overall_accuracy'] * 100:.3f}% | "
            f"{mean['macro_f1']:.4f} | "
            f"{mean['balanced_accuracy'] * 100:.3f}% |"
        )
    lines.extend(
        [
            "",
            "## 外部机制检查",
            "",
            "| 架构 | mean probe AUC | mean margin AUC | mean exact BA | "
            "pair-sub | third-class |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for architecture, name in MODEL_NAMES.items():
        architecture_probe_rows = [
            row
            for row in probe_rows
            if row["architecture"] == architecture
        ]
        lines.append(
            f"| {name} | "
            f"{np.mean([row['head_auc'] for row in architecture_probe_rows]):.3f} | "
            f"{np.mean([row['network_margin_auc'] for row in architecture_probe_rows]):.3f} | "
            f"{np.mean([row['network_exact_balanced_accuracy'] for row in architecture_probe_rows]) * 100:.2f}% | "
            f"{np.mean([row['pair_substitution'] for row in architecture_probe_rows]) * 100:.2f}% | "
            f"{np.mean([row['third_class_rate'] for row in architecture_probe_rows]) * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "逐 seed 结果与探针结果见对应 CSV。",
            "",
        ]
    )
    report = OUTPUT_ROOT / "official_test_confirmation_2026-11-08.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "frozen_external_confirmation": True,
        "model_means": means,
        "model_rows": summary_rows,
        "probe_rows": probe_rows,
        "report": str(report),
        "model_csv": str(output_csv),
        "probe_csv": str(probe_csv),
    }
    (OUTPUT_ROOT / "official_test_confirmation_2026-11-08.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
