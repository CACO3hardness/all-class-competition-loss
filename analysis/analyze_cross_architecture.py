from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
DATASET_JSON = ROOT / "work" / "data" / "Chair_clean70_15_15" / "dataset.json"
OUTPUT_ROOT = ROOT / "outputs"
MODEL_NAMES = {
    "pointnet2_ssg": "PointNet++ SSG",
    "dgcnn": "DGCNN",
}
TARGET_PAIRS = [
    ("armchair", "ball"),
    ("armchair", "easy"),
    ("armchair", "morris"),
    ("ball", "high"),
    ("easy", "morris"),
]


def load_predictions(model: str, seed: int) -> dict[str, np.ndarray]:
    path = RESULTS_ROOT / model / f"seed_{seed}" / "predictions_test.npz"
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.int64),
        "predictions": data["predictions"].astype(np.int64),
        "object_ids": data["object_ids"].astype(str),
    }


def align_predictions(
    prediction_sets: list[dict[str, np.ndarray]],
) -> list[dict[str, np.ndarray]]:
    shared_ids = set(prediction_sets[0]["object_ids"])
    for values in prediction_sets[1:]:
        shared_ids &= set(values["object_ids"])
    object_ids = sorted(shared_ids)
    aligned = []
    for values in prediction_sets:
        lookup = {
            object_id: index
            for index, object_id in enumerate(values["object_ids"])
        }
        indices = np.asarray(
            [lookup[object_id] for object_id in object_ids],
            dtype=np.int64,
        )
        aligned.append(
            {
                "labels": values["labels"][indices],
                "predictions": values["predictions"][indices],
                "object_ids": np.asarray(object_ids),
            }
        )
    return aligned


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    matrix = np.zeros((33, 33), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def main() -> None:
    metadata = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    class_to_idx = {
        str(name): int(index)
        for name, index in metadata["class_to_idx"].items()
    }
    idx_to_class = {
        index: name for name, index in class_to_idx.items()
    }
    models = {
        model: [
            load_predictions(model, seed)
            for seed in range(3)
        ]
        for model in MODEL_NAMES
    }
    all_aligned = align_predictions(
        [values for family in models.values() for values in family]
    )
    offset = 0
    aligned: dict[str, list[dict[str, np.ndarray]]] = {}
    for model in MODEL_NAMES:
        aligned[model] = all_aligned[offset : offset + 3]
        offset += 3

    labels = aligned["pointnet2_ssg"][0]["labels"]
    supports = np.bincount(labels, minlength=33)
    eligible_classes = np.flatnonzero(supports >= 20)

    model_metrics: dict[str, dict[str, object]] = {}
    matrices: dict[str, list[np.ndarray]] = {}
    for model, prediction_sets in aligned.items():
        rows = []
        matrices[model] = []
        for seed, values in enumerate(prediction_sets):
            y = values["labels"]
            pred = values["predictions"]
            rows.append(
                {
                    "seed": seed,
                    "overall_accuracy": float(np.mean(y == pred)),
                    "macro_f1": float(
                        f1_score(y, pred, average="macro", zero_division=0)
                    ),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(y, pred)
                    ),
                    "errors": int(np.sum(y != pred)),
                }
            )
            matrices[model].append(confusion_matrix(y, pred))
        model_metrics[model] = {
            "seeds": rows,
            "mean": {
                key: float(np.mean([row[key] for row in rows]))
                for key in (
                    "overall_accuracy",
                    "macro_f1",
                    "balanced_accuracy",
                    "errors",
                )
            },
        }

    mean_rates: dict[str, np.ndarray] = {}
    seed_rates: dict[str, np.ndarray] = {}
    for model, model_matrices in matrices.items():
        rates = np.divide(
            model_matrices,
            supports[None, :, None],
            out=np.zeros_like(model_matrices, dtype=np.float64),
            where=supports[None, :, None] > 0,
        )
        seed_rates[model] = rates
        mean_rates[model] = rates.mean(axis=0)

    stable: dict[str, set[tuple[int, int]]] = {}
    direction_rows = []
    for true_index in eligible_classes:
        for predicted_index in range(33):
            if true_index == predicted_index:
                continue
            average = float(mean_rates["pointnet2_ssg"][true_index, predicted_index])
            seed_values = seed_rates["pointnet2_ssg"][:, true_index, predicted_index]
            if average >= 0.05 and np.min(seed_values) >= 0.03 and np.sum(seed_values >= 0.05) >= 2:
                stable.setdefault("pointnet2_ssg", set()).add(
                    (int(true_index), int(predicted_index))
                )

            average = float(mean_rates["dgcnn"][true_index, predicted_index])
            seed_values = seed_rates["dgcnn"][:, true_index, predicted_index]
            if average >= 0.05 and np.min(seed_values) >= 0.03 and np.sum(seed_values >= 0.05) >= 2:
                stable.setdefault("dgcnn", set()).add(
                    (int(true_index), int(predicted_index))
                )

            if average >= 0.03 or mean_rates["pointnet2_ssg"][true_index, predicted_index] >= 0.03:
                direction_rows.append(
                    {
                        "true_class": idx_to_class[true_index],
                        "predicted_class": idx_to_class[predicted_index],
                        "true_support": int(supports[true_index]),
                        "pointnet_mean_rate": float(
                            mean_rates["pointnet2_ssg"][true_index, predicted_index]
                        ),
                        "dgcnn_mean_rate": average,
                    }
                )

    pn_stable = stable.get("pointnet2_ssg", set())
    dg_stable = stable.get("dgcnn", set())
    common_stable = pn_stable & dg_stable
    union_eligible = []
    for true_index in eligible_classes:
        for predicted_index in range(33):
            if true_index != predicted_index:
                union_eligible.append((true_index, predicted_index))
    pn_vector = np.asarray(
        [mean_rates["pointnet2_ssg"][pair] for pair in union_eligible]
    )
    dg_vector = np.asarray(
        [mean_rates["dgcnn"][pair] for pair in union_eligible]
    )
    spearman = float(spearmanr(pn_vector, dg_vector).statistic)

    pn_top = {
        pair
        for pair in sorted(
            union_eligible,
            key=lambda item: mean_rates["pointnet2_ssg"][item],
            reverse=True,
        )[:20]
    }
    dg_top = {
        pair
        for pair in sorted(
            union_eligible,
            key=lambda item: mean_rates["dgcnn"][item],
            reverse=True,
        )[:20]
    }

    target_rows = []
    rng = np.random.default_rng(20261108)
    for first_name, second_name in TARGET_PAIRS:
        first_index = class_to_idx[first_name]
        second_index = class_to_idx[second_name]
        for true_index, predicted_index, label in (
            (first_index, second_index, f"{first_name}->{second_name}"),
            (second_index, first_index, f"{second_name}->{first_name}"),
        ):
            mask = labels == true_index
            if not np.any(mask):
                continue
            row = {
                "direction": label,
                "support": int(mask.sum()),
            }
            for model, prediction_sets in aligned.items():
                seed_correct = np.stack(
                    [
                        values["predictions"][mask] == predicted_index
                        for values in prediction_sets
                    ],
                    axis=0,
                )
                rates = [
                    float(np.mean(seed_values))
                    for seed_values in seed_correct
                ]
                bootstrap_means = []
                for _ in range(1000):
                    sample_indices = rng.integers(
                        0,
                        int(mask.sum()),
                        int(mask.sum()),
                    )
                    bootstrap_means.append(
                        float(
                            np.mean(
                                seed_correct[:, sample_indices]
                            )
                        )
                    )
                row[f"{model}_mean"] = float(np.mean(rates))
                row[f"{model}_seeds"] = rates
                row[f"{model}_ci95"] = np.quantile(
                    bootstrap_means,
                    [0.025, 0.975],
                ).tolist()
            target_rows.append(row)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_ROOT / "cross_architecture_stable_directions_2026-11-08.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(direction_rows[0]),
        )
        writer.writeheader()
        writer.writerows(
            sorted(
                direction_rows,
                key=lambda row: max(
                    row["pointnet_mean_rate"],
                    row["dgcnn_mean_rate"],
                ),
                reverse=True,
            )
        )

    report_path = OUTPUT_ROOT / "cross_architecture_diagnosis_2026-11-08.md"
    lines = [
        "# Chair 跨架构诊断结果",
        "",
        "日期：2026-11-08",
        "",
        "## 协议",
        "",
        "- 数据：冻结的 Chair 70/15/15 对象级划分。",
        "- 本报告中的测试为 1669 个内部留出对象，不是官方 test。",
        "- 架构：PointNet++ SSG 与 DGCNN，各 3 seeds。",
        "- 稳定方向：真实类支持不少于 20；平均方向混淆率至少 5%；"
        "每个 seed 至少 3%；至少 2/3 seeds 达到 5%。",
        "",
        "## 总体性能",
        "",
        "| 架构 | OA | macro-F1 | balanced accuracy | 错误数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, name in MODEL_NAMES.items():
        mean = model_metrics[model]["mean"]
        lines.append(
            f"| {name} | {mean['overall_accuracy'] * 100:.3f}% | "
            f"{mean['macro_f1']:.4f} | "
            f"{mean['balanced_accuracy'] * 100:.3f}% | "
            f"{mean['errors']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## 混淆一致性",
            "",
            f"- PointNet++ 稳定方向数：{len(pn_stable)}",
            f"- DGCNN 稳定方向数：{len(dg_stable)}",
            f"- 两架构共同稳定方向数：{len(common_stable)}",
            f"- 全部支持数不少于 20 的方向上，平均混淆率 Spearman 相关："
            f"`{spearman:.4f}`",
            f"- 两架构 Top-20 方向重合数：`{len(pn_top & dg_top)}/20`",
            "",
            "共同稳定方向：",
            "",
        ]
    )
    for true_index, predicted_index in sorted(common_stable):
        lines.append(
            f"- `{idx_to_class[true_index]} -> {idx_to_class[predicted_index]}`"
        )

    lines.extend(
        [
            "",
            "## 目标类对",
            "",
            "| 方向 | 支持 | PointNet++ | DGCNN |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in target_rows:
        lines.append(
            f"| `{row['direction']}` | {row['support']} | "
            f"{row['pointnet2_ssg_mean'] * 100:.2f}% | "
            f"{row['dgcnn_mean'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 输出",
            "",
            f"- 完整方向性混淆表：`{csv_path}`",
            "",
            "## 暂定解释",
            "",
            "- DGCNN 的平均 OA 更高，但 PointNet++ 的平均 macro-F1 和 "
            "balanced accuracy 更高，说明两架构的错误分布不同。",
            "- 只有跨架构共同稳定的方向才适合作为后续机制分析的主证据；"
            "单架构稳定方向应保留为架构特定现象。",
            "- 本节不直接证明局部信息缺失或信息存在，需与逐层探针和"
            "同成本干预审计联合解释。",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "models": model_metrics,
        "stable_counts": {
            "pointnet2_ssg": len(pn_stable),
            "dgcnn": len(dg_stable),
            "common": len(common_stable),
        },
        "spearman": spearman,
        "top20_overlap": len(pn_top & dg_top),
        "common_stable_directions": [
            [
                idx_to_class[true_index],
                idx_to_class[predicted_index],
            ]
            for true_index, predicted_index in sorted(common_stable)
        ],
        "target_directions": target_rows,
        "report": str(report_path),
        "stable_direction_csv": str(csv_path),
    }
    (OUTPUT_ROOT / "cross_architecture_diagnosis_2026-11-08.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
