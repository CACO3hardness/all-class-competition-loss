from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "work" / "results" / "Chair_clean70_15_15"
CONTROL = RESULTS / "clean_controls"
OUTPUT = ROOT / "outputs"
COMPETITION = OUTPUT / "competition_revision_summary_2026-12-13.json"
FILES = {
    "validation": "predictions_val_best.npz",
    "internal_test": "predictions_test.npz",
    "official_test": "predictions_official_test.npz",
}
TEMPERATURES = np.round(np.arange(0.25, 4.01, 0.05), 2)
COVERAGES = (1.0, 0.95, 0.90, 0.80, 0.70)


def load(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.int64),
        "logits": data["logits"].astype(np.float64),
        "object_ids": data["object_ids"].astype(str),
    }


def align(models: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    shared = set(models[0]["object_ids"])
    for model in models[1:]:
        shared &= set(model["object_ids"])
    ids = sorted(shared)
    aligned = []
    for model in models:
        lookup = {
            object_id: index
            for index, object_id in enumerate(model["object_ids"])
        }
        indices = np.asarray(
            [lookup[object_id] for object_id in ids],
            dtype=np.int64,
        )
        aligned.append(
            {
                "labels": model["labels"][indices],
                "logits": model["logits"][indices],
                "object_ids": np.asarray(ids),
            }
        )
    return aligned


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def copeland_scores(logits: np.ndarray) -> np.ndarray:
    num_objects, num_classes = logits.shape
    votes = np.zeros((num_objects, num_classes), dtype=np.float64)
    for first in range(num_classes):
        differences = logits[:, first, None] - logits
        votes[:, first] += np.sum(differences > 0, axis=1)
        votes[:, first] += 0.5 * np.sum(differences == 0, axis=1)
    return votes


def pairwise_borda_scores(logits: np.ndarray, temperature: float) -> np.ndarray:
    num_objects, num_classes = logits.shape
    scores = np.zeros((num_objects, num_classes), dtype=np.float64)
    for first in range(num_classes):
        differences = (
            logits[:, first, None] - logits
        ) / temperature
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(differences, -40, 40)))
        scores[:, first] = np.sum(probabilities, axis=1)
    return scores


def metrics(labels: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "oa": float(np.mean(labels == prediction)),
        "macro_f1": float(
            f1_score(
                labels,
                prediction,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, prediction)
        ),
        "errors": int(np.sum(labels != prediction)),
    }


def selected_pair_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    pairs: list[tuple[int, int]],
) -> dict[str, float]:
    full_values = []
    restricted_values = []
    outside_values = []
    for first, second in pairs:
        mask = np.isin(labels, [first, second])
        y = labels[mask]
        z = scores[mask]
        full_prediction = z.argmax(axis=1)
        restricted_prediction = np.where(
            z[:, first] >= z[:, second],
            first,
            second,
        )
        full_correct = full_prediction == y
        restricted_correct = restricted_prediction == y
        outside = ~np.isin(full_prediction, [first, second])
        full_values.append(
            0.5
            * (
                np.mean(full_correct[y == first])
                + np.mean(full_correct[y == second])
            )
        )
        restricted_values.append(
            0.5
            * (
                np.mean(restricted_correct[y == first])
                + np.mean(restricted_correct[y == second])
            )
        )
        outside_values.append(
            0.5
            * (
                np.mean(outside[y == first])
                + np.mean(outside[y == second])
            )
        )
    full_ba = float(np.mean(full_values))
    restricted_ba = float(np.mean(restricted_values))
    return {
        "pair_full_ba": full_ba,
        "pair_restricted_ba": restricted_ba,
        "competition_loss": restricted_ba - full_ba,
        "outside_class_rate": float(np.mean(outside_values)),
    }


def method_scores(
    models: list[dict[str, np.ndarray]],
    method: str,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    labels = models[0]["labels"]
    logits = np.stack([model["logits"] for model in models])
    if method == "prob_average":
        scores = np.mean(
            [softmax(model["logits"]) for model in models],
            axis=0,
        )
    elif method == "logit_average":
        scores = np.mean(logits, axis=0)
    elif method == "logit_median":
        scores = np.median(logits, axis=0)
    elif method == "copeland":
        scores = np.mean(
            [copeland_scores(model["logits"]) for model in models],
            axis=0,
        )
    elif method == "pairwise_borda":
        scores = np.mean(
            [
                pairwise_borda_scores(model["logits"], temperature)
                for model in models
            ],
            axis=0,
        )
    else:
        raise ValueError(method)
    return labels, scores


def confidence_scores(scores: np.ndarray) -> np.ndarray:
    top_two = np.sort(scores, axis=1)[:, -2:]
    return top_two[:, 1] - top_two[:, 0]


def choose_temperature(
    validation: list[dict[str, np.ndarray]],
) -> float:
    best = None
    for temperature in TEMPERATURES:
        labels, scores = method_scores(
            validation,
            "pairwise_borda",
            float(temperature),
        )
        criterion = balanced_accuracy_score(
            labels,
            scores.argmax(axis=1),
        )
        candidate = (criterion, -abs(float(temperature) - 1.0), temperature)
        if best is None or candidate > best:
            best = candidate
    return float(best[2])


def main() -> None:
    metadata = json.loads(
        (
            ROOT
            / "work"
            / "data"
            / "Chair_clean70_15_15"
            / "dataset.json"
        ).read_text(encoding="utf-8")
    )
    class_to_index = metadata["class_to_idx"]
    pairs = [
        tuple(class_to_index[name] for name in pair.split("-"))
        for pair in json.loads(
            COMPETITION.read_text(encoding="utf-8")
        )["selected_pairs"]
    ]

    split_models = {}
    for split, filename in FILES.items():
        models = [
            load(
                (
                    RESULTS
                    / "pointnet2_ssg"
                    / f"seed_{seed}"
                    / filename
                    if seed < 3
                    else CONTROL
                    / "ordinary_extra"
                    / f"seed_{seed}"
                    / filename
                )
            )
            for seed in range(6)
        ]
        split_models[split] = align(models)

    temperature = choose_temperature(split_models["validation"])
    methods = (
        "prob_average",
        "logit_average",
        "logit_median",
        "copeland",
        "pairwise_borda",
    )
    rows = []
    score_store = {}
    labels_store = {}
    for split in ("internal_test", "official_test"):
        for method in methods:
            labels, scores = method_scores(
                split_models[split],
                method,
                temperature,
            )
            rows.append(
                {
                    "split": split,
                    "method": method,
                    "temperature": temperature if method == "pairwise_borda" else np.nan,
                    **metrics(labels, scores.argmax(axis=1)),
                    **selected_pair_metrics(labels, scores, pairs),
                }
            )
            score_store[(split, method)] = scores
            labels_store[split] = labels

    summary_csv = OUTPUT / "decision_aggregation_summary_2026-12-14.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    validation_scores = {}
    for method in methods:
        _, scores = method_scores(
            split_models["validation"],
            method,
            temperature,
        )
        validation_scores[method] = scores

    selective_rows = []
    for method in methods:
        validation_confidence = confidence_scores(
            validation_scores[method]
        )
        for coverage in COVERAGES:
            if coverage == 1.0:
                threshold = -np.inf
            else:
                threshold = float(
                    np.quantile(validation_confidence, 1.0 - coverage)
                )
            for split in ("internal_test", "official_test"):
                labels = labels_store[split]
                scores = score_store[(split, method)]
                prediction = scores.argmax(axis=1)
                confidence = confidence_scores(scores)
                mask = confidence >= threshold
                result = metrics(labels[mask], prediction[mask])
                selective_rows.append(
                    {
                        "split": split,
                        "method": method,
                        "target_coverage": coverage,
                        "actual_coverage": float(np.mean(mask)),
                        "threshold": threshold,
                        **result,
                    }
                )
    selective_csv = OUTPUT / "selective_decision_2026-12-14.csv"
    with selective_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(selective_rows[0]),
        )
        writer.writeheader()
        writer.writerows(selective_rows)

    payload = {
        "selected_temperature": temperature,
        "summary": rows,
        "selective": selective_rows,
        "summary_csv": str(summary_csv),
        "selective_csv": str(selective_csv),
    }
    (OUTPUT / "decision_aggregation_2026-12-14.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Decision Aggregation and Selective Prediction",
        "",
        f"Pairwise Borda temperature selected on validation: {temperature:.2f}",
        "",
        "## Aggregation",
        "",
        "| Split | Method | OA | Macro-F1 | BA | Competition loss | Outside rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['method']} | "
            f"{row['oa'] * 100:.2f}% | "
            f"{row['macro_f1']:.4f} | "
            f"{row['balanced_accuracy'] * 100:.2f}% | "
            f"{row['competition_loss'] * 100:.2f} pp | "
            f"{row['outside_class_rate'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Selective prediction",
            "",
            "Coverage thresholds were selected on validation and applied "
            "unchanged to internal and official held-out tests.",
        ]
    )
    report = OUTPUT / "decision_aggregation_2026-12-14.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["report"] = str(report)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
