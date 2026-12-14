from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
OUTPUT_ROOT = ROOT / "outputs"
PROBE_CSV = OUTPUT_ROOT / "clean_layerwise_probe_2026-11-08.csv"
DATASET_JSON = ROOT / "work" / "data" / "Chair_clean70_15_15" / "dataset.json"
MODEL_NAMES = {
    "pointnet2_ssg": "PointNet++",
    "dgcnn": "DGCNN",
}


def load_predictions(
    model: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = RESULTS_ROOT / model / f"seed_{seed}" / "predictions_test.npz"
    data = np.load(path, allow_pickle=True)
    return (
        data["labels"].astype(np.int64),
        data["predictions"].astype(np.int64),
        data["logits"].astype(np.float64),
    )


def main() -> None:
    metadata = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    class_to_index = metadata["class_to_idx"]
    probe_rows = list(
        csv.DictReader(PROBE_CSV.open(encoding="utf-8"))
    )
    pairs = sorted({row["pair"] for row in probe_rows})
    predictions = {
        model: [
            load_predictions(model, seed)
            for seed in range(3)
        ]
        for model in MODEL_NAMES
    }

    rows = []
    for pair in pairs:
        first_name, second_name = pair.split("-")
        first = int(class_to_index[first_name])
        second = int(class_to_index[second_name])
        row: dict[str, object] = {"pair": pair}
        for model in MODEL_NAMES:
            head_auc = next(
                float(item["test_auc"])
                for item in probe_rows
                if item["architecture"] == model
                and item["pair"] == pair
                and item["layer"] == "head"
            )
            seed_balanced_accuracy = []
            seed_pair_substitution = []
            seed_third_class = []
            seed_margin_auc = []
            for labels, predicted, logits in predictions[model]:
                mask = (labels == first) | (labels == second)
                first_accuracy = float(np.mean(predicted[labels == first] == first))
                second_accuracy = float(
                    np.mean(predicted[labels == second] == second)
                )
                seed_balanced_accuracy.append(
                    (first_accuracy + second_accuracy) / 2.0
                )
                pair_mask = np.isin(predicted[mask], [first, second])
                seed_pair_substitution.append(
                    float(np.mean(pair_mask & (predicted[mask] != labels[mask])))
                )
                seed_third_class.append(
                    float(np.mean(~pair_mask))
                )
                pair_target = (labels[mask] == second).astype(np.int64)
                pair_margin = logits[mask, second] - logits[mask, first]
                seed_margin_auc.append(
                    float(roc_auc_score(pair_target, pair_margin))
                )
            row[f"{model}_head_auc"] = head_auc
            row[f"{model}_network_margin_auc"] = float(
                np.mean(seed_margin_auc)
            )
            row[f"{model}_exact_balanced_accuracy"] = float(
                np.mean(seed_balanced_accuracy)
            )
            row[f"{model}_pair_substitution"] = float(
                np.mean(seed_pair_substitution)
            )
            row[f"{model}_third_class_rate"] = float(
                np.mean(seed_third_class)
            )
        rows.append(row)

    output_csv = OUTPUT_ROOT / "clean_probe_vs_network_2026-11-08.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 分类头前探针与全类别网络误差",
        "",
        "日期：2026-11-08",
        "",
        "## 指标",
        "",
        "- `head AUC`：分类头前特征上的线性探针在内部留出集上的二分类 AUC。",
        "- `exact BA`：全类别网络在该类对两个真实类别上的精确预测准确率均值。",
        "- `pair substitution`：真实标签在类对中，但网络预测成另一个类对类别的比例。",
        "- `third class`：真实标签在类对中，但网络预测成第三个类别的比例。",
        "",
        "| 类对 | PN probe | PN margin | PN exact BA | PN third | "
        "DG probe | DG margin | DG exact BA | DG third |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['pair']}` | "
            f"{row['pointnet2_ssg_head_auc']:.3f} | "
            f"{row['pointnet2_ssg_network_margin_auc']:.3f} | "
            f"{row['pointnet2_ssg_exact_balanced_accuracy'] * 100:.2f}% | "
            f"{row['pointnet2_ssg_third_class_rate'] * 100:.2f}% | "
            f"{row['dgcnn_head_auc']:.3f} | "
            f"{row['dgcnn_network_margin_auc']:.3f} | "
            f"{row['dgcnn_exact_balanced_accuracy'] * 100:.2f}% | "
            f"{row['dgcnn_third_class_rate'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 均值",
            "",
            "| 架构 | probe AUC | network margin AUC | exact BA | "
            "pair-sub | third-class |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    architecture_summary = {}
    for model, name in MODEL_NAMES.items():
        values = {
            "head_auc": float(
                np.mean([row[f"{model}_head_auc"] for row in rows])
            ),
            "network_margin_auc": float(
                np.mean(
                    [
                        row[f"{model}_network_margin_auc"]
                        for row in rows
                    ]
                )
            ),
            "exact_balanced_accuracy": float(
                np.mean(
                    [
                        row[f"{model}_exact_balanced_accuracy"]
                        for row in rows
                    ]
                )
            ),
            "pair_substitution": float(
                np.mean([row[f"{model}_pair_substitution"] for row in rows])
            ),
            "third_class_rate": float(
                np.mean([row[f"{model}_third_class_rate"] for row in rows])
            ),
        }
        architecture_summary[model] = values
        lines.append(
            f"| {name} | {values['head_auc']:.3f} | "
            f"{values['network_margin_auc']:.3f} | "
            f"{values['exact_balanced_accuracy'] * 100:.2f}% | "
            f"{values['pair_substitution'] * 100:.2f}% | "
            f"{values['third_class_rate'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 解释",
            "",
            "- 所有目标类对的分类头前探针均保持高 AUC，说明类对判别信息"
            "并没有在主干中消失。",
            "- 原网络自身的类对 logit margin 也有接近探针的 AUC，说明"
            "问题不是分类头无法形成相对类对证据。",
            "- 全类别网络的精确类对准确率明显低于探针判别能力，且错误不仅"
            "流向另一个类对类别，也大量流向第三个类别。",
            "- 高阈值无关可分性与低 argmax 精确准确率同时存在，表明主要"
            "失败位于全类别阈值、输出归一化和第三类竞争。",
            "- 探针结果不能证明局部模块一定有效；它只说明信息存在性与"
            "全类别利用率之间存在差距。",
            "",
            f"完整数据表：`{output_csv}`",
            "",
        ]
    )
    report = OUTPUT_ROOT / "clean_probe_vs_network_2026-11-08.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "architecture_summary": architecture_summary,
        "rows": rows,
        "report": str(report),
        "csv": str(output_csv),
    }
    (OUTPUT_ROOT / "clean_probe_vs_network_2026-11-08.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
