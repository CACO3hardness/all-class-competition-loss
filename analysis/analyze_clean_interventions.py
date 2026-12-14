from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
CONTROL_ROOT = RESULTS_ROOT / "clean_controls"
OUTPUT_ROOT = ROOT / "outputs"
DATASET_JSON = (
    ROOT / "work" / "data" / "Chair_clean70_15_15" / "dataset.json"
)
STABLE_STATS = OUTPUT_ROOT / "stable_direction_statistics_2026-11-08.json"
RNG = np.random.default_rng(20261108)


def load_prediction(
    task: str,
    seed: int,
    official_test: bool,
) -> dict[str, np.ndarray]:
    filename = (
        "predictions_official_test.npz"
        if official_test
        else "predictions_test.npz"
    )
    if task == "ordinary":
        path = RESULTS_ROOT / "pointnet2_ssg" / f"seed_{seed}" / filename
    elif task == "ordinary_extra":
        path = (
            CONTROL_ROOT
            / "ordinary_extra"
            / f"seed_{seed}"
            / filename
        )
    elif task == "conditional":
        path = (
            CONTROL_ROOT
            / "conditional_random3"
            / f"seed_{seed}"
            / filename
        )
    else:
        raise ValueError(task)
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.int64),
        "predictions": data["predictions"].astype(np.int64),
        "logits": data["logits"].astype(np.float64),
        "object_ids": data["object_ids"].astype(str),
    }


def align_models(
    models: list[dict[str, np.ndarray]],
) -> list[dict[str, np.ndarray]]:
    shared_ids = set(models[0]["object_ids"])
    for model in models[1:]:
        shared_ids &= set(model["object_ids"])
    object_ids = sorted(shared_ids)
    aligned = []
    for model in models:
        lookup = {
            object_id: index
            for index, object_id in enumerate(model["object_ids"])
        }
        indices = np.asarray(
            [lookup[object_id] for object_id in object_ids],
            dtype=np.int64,
        )
        aligned.append(
            {
                "labels": model["labels"][indices],
                "predictions": model["predictions"][indices],
                "logits": model["logits"][indices],
                "object_ids": np.asarray(object_ids),
            }
        )
    return aligned


def probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def ensemble_predictions(
    models: list[dict[str, np.ndarray]],
) -> np.ndarray:
    aligned = align_models(models)
    probs = np.mean(
        [probabilities(model["logits"]) for model in aligned],
        axis=0,
    )
    return probs.argmax(axis=1)


def metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    return {
        "oa": float(np.mean(labels == predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "errors": int(np.sum(labels != predictions)),
    }


def target_directions() -> list[tuple[str, str]]:
    summary = json.loads(STABLE_STATS.read_text(encoding="utf-8"))
    return sorted(
        {
            tuple(row["direction"].split("->"))
            for row in summary["rows"]
            if row["architecture"] == "pointnet2_ssg"
            and row["official_confirmed"]
        }
    )


def direction_errors(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_to_index: dict[str, int],
    directions: list[tuple[str, str]],
) -> int:
    return int(
        sum(
            np.sum(
                (labels == class_to_index[first])
                & (predictions == class_to_index[second])
            )
            for first, second in directions
        )
    )


def paired_bootstrap(
    labels: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
) -> dict[str, object]:
    replicates = 5000
    differences = np.empty((replicates, 3), dtype=np.float64)
    count = len(labels)
    for index in range(replicates):
        sample = RNG.integers(0, count, count)
        y = labels[sample]
        candidate_metrics = metrics(y, candidate[sample])
        reference_metrics = metrics(y, reference[sample])
        differences[index] = [
            candidate_metrics["oa"] - reference_metrics["oa"],
            candidate_metrics["macro_f1"]
            - reference_metrics["macro_f1"],
            candidate_metrics["balanced_accuracy"]
            - reference_metrics["balanced_accuracy"],
        ]
    point = metrics(labels, candidate)
    ref = metrics(labels, reference)
    deltas = {
        "oa": point["oa"] - ref["oa"],
        "macro_f1": point["macro_f1"] - ref["macro_f1"],
        "balanced_accuracy": (
            point["balanced_accuracy"] - ref["balanced_accuracy"]
        ),
    }
    ci = {
        name: np.quantile(
            differences[:, index],
            [0.025, 0.975],
        ).tolist()
        for index, name in enumerate(
            ("oa", "macro_f1", "balanced_accuracy")
        )
    }
    fix_harm = (
        (reference != labels) & (candidate == labels)
    ).sum(), (
        (reference == labels) & (candidate != labels)
    ).sum()
    net = int(fix_harm[0] - fix_harm[1])
    discordant = (
        (candidate == labels).astype(int)
        - (reference == labels).astype(int)
    )
    nonzero = discordant[discordant != 0]
    observed = nonzero.sum()
    permutation = np.empty(2000, dtype=np.float64)
    for index in range(len(permutation)):
        signs = RNG.choice([-1, 1], size=len(nonzero))
        permutation[index] = np.sum(signs * nonzero)
    pvalue = (
        np.sum(np.abs(permutation) >= abs(observed)) + 1
    ) / (len(permutation) + 1)
    return {
        "point": point,
        "reference": ref,
        "delta": deltas,
        "delta_ci95": ci,
        "fixes": int(fix_harm[0]),
        "harms": int(fix_harm[1]),
        "net_fixes": net,
        "signflip_p": float(pvalue),
        "candidate_predictions": candidate,
    }


def analyze_split(
    official_test: bool,
    class_to_index: dict[str, int],
    directions: list[tuple[str, str]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    ordinary = [
        load_prediction("ordinary", seed, official_test)
        for seed in range(3)
    ] + [
        load_prediction("ordinary_extra", seed, official_test)
        for seed in range(3, 6)
    ]
    conditional = [
        load_prediction("conditional", seed, official_test)
        for seed in range(3)
    ]
    aligned_all = align_models(ordinary + conditional)
    ordinary_aligned = aligned_all[:6]
    conditional_aligned = aligned_all[6:]
    labels = ordinary_aligned[0]["labels"]

    definitions = {
        "single_ordinary_mean": None,
        "single_conditional_mean": None,
        "ordinary3_seed0_2": ordinary_aligned[:3],
        "ordinary6": ordinary_aligned,
        "conditional3": conditional_aligned,
        "hetero6_ord0_2_cond": ordinary_aligned[:3]
        + conditional_aligned,
    }
    rows = []
    predictions_by_name = {}
    for name, models in definitions.items():
        if name == "single_ordinary_mean":
            individual = [
                metrics(labels, model["predictions"])
                for model in ordinary_aligned
            ]
            result = {
                key: float(np.mean([row[key] for row in individual]))
                for key in (
                    "oa",
                    "macro_f1",
                    "balanced_accuracy",
                    "errors",
                )
            }
        elif name == "single_conditional_mean":
            individual = [
                metrics(labels, model["predictions"])
                for model in conditional_aligned
            ]
            result = {
                key: float(np.mean([row[key] for row in individual]))
                for key in (
                    "oa",
                    "macro_f1",
                    "balanced_accuracy",
                    "errors",
                )
            }
        else:
            prediction = ensemble_predictions(models)
            predictions_by_name[name] = prediction
            result = metrics(labels, prediction)
        rows.append(
            {
                "split": "official_test" if official_test else "internal_test",
                "method": name,
                **result,
            }
        )

    reference = predictions_by_name["ordinary6"]
    fixed = paired_bootstrap(
        labels,
        predictions_by_name["hetero6_ord0_2_cond"],
        reference,
    )
    fixed_prediction = fixed.pop("candidate_predictions")
    fixed["direction_error_ordinary6"] = direction_errors(
        labels,
        reference,
        class_to_index,
        directions,
    )
    fixed["direction_error_hetero6"] = direction_errors(
        labels,
        fixed_prediction,
        class_to_index,
        directions,
    )

    combination_rows = []
    for combo in combinations(range(6), 3):
        prediction = ensemble_predictions(
            [ordinary_aligned[index] for index in combo]
            + conditional_aligned
        )
        result = metrics(labels, prediction)
        combination_rows.append(
            {
                "ordinary_seeds": ",".join(map(str, combo)),
                **result,
            }
        )
    return rows, {
        "fixed_comparison": fixed,
        "combination_rows": combination_rows,
        "labels": labels,
        "predictions": predictions_by_name,
    }


def main() -> None:
    metadata = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    class_to_index = metadata["class_to_idx"]
    directions = target_directions()
    all_rows = []
    split_details = {}
    for official_test in (False, True):
        rows, details = analyze_split(
            official_test,
            class_to_index,
            directions,
        )
        all_rows.extend(rows)
        split_details[
            "official_test" if official_test else "internal_test"
        ] = details

    output_csv = OUTPUT_ROOT / "clean_intervention_comparison_2026-11-08.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        "# 干净划分同成本干预对照",
        "",
        "日期：2026-11-08",
        "",
        "## 对照定义",
        "",
        "- 普通 6：PointNet++ clean seeds 0–5。",
        "- 条件 3：随机三分区条件头 clean seeds 0–2。",
        "- 异构 6：普通 seeds 0–2 + 条件 seeds 0–2。",
        "- 所有比较保持六模型、六次前向成本。",
        "",
        "## 总体结果",
        "",
        "| Split | Method | OA | macro-F1 | balanced accuracy | errors |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in all_rows:
        lines.append(
            f"| {row['split']} | {row['method']} | "
            f"{row['oa'] * 100:.3f}% | {row['macro_f1']:.4f} | "
            f"{row['balanced_accuracy'] * 100:.3f}% | "
            f"{row['errors']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 固定异构组合 vs 六普通模型",
            "",
            "| Split | Delta OA | 95% CI | Delta macro-F1 | Delta BA | "
            "fixes/harms | direction errors | sign-flip p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split, details in split_details.items():
        fixed = details["fixed_comparison"]
        lines.append(
            f"| {split} | {fixed['delta']['oa'] * 100:+.3f}pp | "
            f"[{fixed['delta_ci95']['oa'][0] * 100:+.3f}, "
            f"{fixed['delta_ci95']['oa'][1] * 100:+.3f}] | "
            f"{fixed['delta']['macro_f1'] * 100:+.3f}pp | "
            f"{fixed['delta']['balanced_accuracy'] * 100:+.3f}pp | "
            f"{fixed['fixes']}/{fixed['harms']} | "
            f"{fixed['direction_error_ordinary6']}->"
            f"{fixed['direction_error_hetero6']} | "
            f"{fixed['signflip_p']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 普通 seed 子集稳健性",
            "",
        ]
    )
    for split, details in split_details.items():
        ordinary6 = next(
            row
            for row in all_rows
            if row["split"] == split and row["method"] == "ordinary6"
        )
        combination_rows = details["combination_rows"]
        oa_wins = sum(
            row["oa"] > ordinary6["oa"] + 1e-15
            for row in combination_rows
        )
        f1_wins = sum(
            row["macro_f1"] > ordinary6["macro_f1"] + 1e-15
            for row in combination_rows
        )
        ba_wins = sum(
            row["balanced_accuracy"]
            > ordinary6["balanced_accuracy"] + 1e-15
            for row in combination_rows
        )
        lines.append(
            f"- {split}: 20 个普通三 seed 子集中，异构模型 OA 胜出 "
            f"{oa_wins}/20，macro-F1 胜出 {f1_wins}/20，"
            f"BA 胜出 {ba_wins}/20。"
        )

    lines.extend(
        [
            "",
            "## 解释规则",
            "",
            "- 只有 OA、macro-F1、BA 同步提高且置信区间不跨零，才支持"
            "异构条件目标有额外贡献。",
            "- OA 增益但 BA/macro-F1 下降，说明只是类别偏置变化。",
            "- 目标方向错误下降但总体没有改善，说明错误转移。",
            "- 若多数 seed 子集不胜出，固定组合的小幅收益不能作为"
            "稳定方法证据。",
            "",
            f"完整数据表：`{output_csv}`",
            "",
        ]
    )
    report = OUTPUT_ROOT / "clean_intervention_comparison_2026-11-08.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "rows": all_rows,
        "target_directions": directions,
        "fixed_comparison": {
            split: details["fixed_comparison"]
            for split, details in split_details.items()
        },
        "seed_combinations": {
            split: details["combination_rows"]
            for split, details in split_details.items()
        },
        "csv": str(output_csv),
        "report": str(report),
    }
    (OUTPUT_ROOT / "clean_intervention_comparison_2026-11-08.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
