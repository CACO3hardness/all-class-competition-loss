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
FDR = OUTPUT / "competition_revision_fdr_sensitivity_2026-12-13.csv"
FILES = {
    "validation": "predictions_val_best.npz",
    "internal_test": "predictions_test.npz",
    "official_test": "predictions_official_test.npz",
}
TEMPERATURES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
STRENGTHS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6)
MARGIN_THRESHOLDS = tuple(np.round(np.arange(-4.0, 2.01, 0.25), 2))
RNG = np.random.default_rng(20261214)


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
        indices = np.asarray([lookup[object_id] for object_id in ids])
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


def model_path(seed: int, filename: str) -> Path:
    if seed < 3:
        return RESULTS / "pointnet2_ssg" / f"seed_{seed}" / filename
    return CONTROL / "ordinary_extra" / f"seed_{seed}" / filename


def metrics(labels: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "oa": float(np.mean(labels == prediction)),
        "macro_f1": float(
            f1_score(labels, prediction, average="macro", zero_division=0)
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
    full_prediction: np.ndarray | None = None,
) -> dict[str, float]:
    if full_prediction is None:
        full_prediction = scores.argmax(axis=1)
    full_values = []
    restricted_values = []
    outside_values = []
    for first, second in pairs:
        mask = np.isin(labels, [first, second])
        y = labels[mask]
        z = scores[mask]
        predicted = full_prediction[mask]
        restricted_prediction = np.where(
            z[:, first] >= z[:, second],
            first,
            second,
        )
        full_correct = predicted == y
        restricted_correct = restricted_prediction == y
        outside = ~np.isin(predicted, [first, second])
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


def graph_scores(
    scores: np.ndarray,
    edges: list[tuple[int, int, float]],
    temperature: float,
    strength: float,
    directed: bool,
) -> np.ndarray:
    adjusted = scores.copy()
    for first, second, weight in edges:
        difference = (scores[:, first] - scores[:, second]) / temperature
        support = 2.0 / (1.0 + np.exp(-np.clip(difference, -40, 40))) - 1.0
        if directed:
            adjusted[:, first] += strength * weight * support
            adjusted[:, second] -= strength * weight * support
        else:
            adjusted[:, first] += strength * support
            adjusted[:, second] -= strength * support
    return adjusted


def directional_arbitration(
    scores: np.ndarray,
    edges: list[tuple[int, int, float]],
    margin_threshold: float,
) -> np.ndarray:
    prediction = scores.argmax(axis=1).copy()
    incoming: dict[int, list[tuple[int, float]]] = {}
    for source, target, weight in edges:
        incoming.setdefault(target, []).append((source, weight))
    for row_index, predicted in enumerate(prediction):
        candidates = incoming.get(int(predicted), [])
        if not candidates:
            continue
        source, _ = max(
            candidates,
            key=lambda item: scores[row_index, item[0]],
        )
        margin = float(scores[row_index, source] - scores[row_index, predicted])
        if margin >= margin_threshold:
            prediction[row_index] = source
    return prediction


def choose_graph_parameters(
    validation: list[dict[str, np.ndarray]],
    edges: list[tuple[int, int, float]],
    pairs: list[tuple[int, int]],
    directed: bool,
) -> tuple[float, float]:
    labels = validation[0]["labels"]
    base = np.mean([softmax(model["logits"]) for model in validation], axis=0)
    baseline = metrics(labels, base.argmax(axis=1))
    best = None
    for temperature in TEMPERATURES:
        for strength in STRENGTHS:
            scores = graph_scores(
                base,
                edges,
                temperature,
                strength,
                directed,
            )
            result = {
                **metrics(labels, scores.argmax(axis=1)),
                **selected_pair_metrics(labels, scores, pairs),
            }
            candidate = (
                result["macro_f1"],
                result["balanced_accuracy"],
                result["pair_full_ba"],
                -abs(strength),
                -abs(temperature - 1.0),
                temperature,
            )
            if result["oa"] + 1e-12 < baseline["oa"]:
                continue
            if best is None or candidate > best[0]:
                best = (candidate, temperature, strength)
    assert best is not None
    return float(best[1]), float(best[2])


def choose_arbitration_threshold(
    validation: list[dict[str, np.ndarray]],
    edges: list[tuple[int, int, float]],
    pairs: list[tuple[int, int]],
) -> float:
    labels = validation[0]["labels"]
    scores = np.mean([softmax(model["logits"]) for model in validation], axis=0)
    best = None
    for threshold in MARGIN_THRESHOLDS:
        prediction = directional_arbitration(scores, edges, float(threshold))
        result = {
            **metrics(labels, prediction),
            **selected_pair_metrics(labels, scores, pairs),
        }
        candidate = (
            result["macro_f1"],
            result["balanced_accuracy"],
            result["pair_full_ba"],
            -abs(float(threshold)),
            threshold,
        )
        if best is None or candidate > best[0]:
            best = (candidate, float(threshold))
    return best[1]


def bootstrap_difference(
    labels: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    pairs: list[tuple[int, int]],
    candidate_scores: np.ndarray | None = None,
    replicates: int = 2000,
) -> dict[str, list[float]]:
    first_metric = {
        **metrics(labels, baseline.argmax(axis=1)),
        **selected_pair_metrics(labels, baseline, pairs),
    }
    second_input = candidate_scores
    second_prediction = candidate
    second_metric = {
        **metrics(labels, second_prediction),
        **(
            selected_pair_metrics(labels, second_input, pairs)
            if second_input is not None
            else {}
        ),
    }
    values = {
        "oa": [],
        "macro_f1": [],
        "balanced_accuracy": [],
        "pair_full_ba": [],
        "competition_loss": [],
    }
    indices_by_class = [
        np.flatnonzero(labels == class_index)
        for class_index in range(labels.max() + 1)
    ]
    for _ in range(replicates):
        sampled = np.concatenate(
            [
                RNG.choice(indices, size=len(indices), replace=True)
                for indices in indices_by_class
                if len(indices)
            ]
        )
        first_result = {
            **metrics(labels[sampled], baseline[sampled].argmax(axis=1)),
            **selected_pair_metrics(labels[sampled], baseline[sampled], pairs),
        }
        second_result = {
            **metrics(labels[sampled], second_prediction[sampled]),
            **(
                selected_pair_metrics(
                    labels[sampled],
                    second_input[sampled],
                    pairs,
                    second_prediction[sampled],
                )
                if second_input is not None
                else {}
            ),
        }
        for name in values:
            if name not in second_result:
                continue
            values[name].append(
                float(second_result[name] - first_result[name])
            )
    return {
        name: [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ]
        for name, samples in values.items()
        if samples
    }, {
        name: float(second_metric[name] - first_metric[name])
        for name in values
        if name in second_metric
    }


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
    competition = json.loads(COMPETITION.read_text(encoding="utf-8"))
    pairs = [
        tuple(class_to_index[name] for name in pair.split("-"))
        for pair in competition["selected_pairs"]
    ]
    direction_rows = list(
        csv.DictReader(FDR.open(newline="", encoding="utf-8"))
    )
    direction_names = sorted(
        {
            row["direction"]
            for row in direction_rows
            if row["bh_pass"].lower() == "true"
        }
    )
    graph_edges = [
        (
            class_to_index[direction.split("->")[0]],
            class_to_index[direction.split("->")[1]],
            1.0,
        )
        for direction in direction_names
    ]

    split_models = {}
    for split, filename in FILES.items():
        split_models[split] = align(
            [load(model_path(seed, filename)) for seed in range(6)]
        )
    validation = split_models["validation"]
    validation_weights = {}
    for source, target, _ in graph_edges:
        source_name = next(
            name for name, index in class_to_index.items() if index == source
        )
        target_name = next(
            name for name, index in class_to_index.items() if index == target
        )
        rates = []
        for model in validation:
            mask = model["labels"] == source
            rates.append(
                float(
                    np.mean(model["logits"][mask].argmax(axis=1) == target)
                )
            )
        validation_weights[(source_name, target_name)] = float(
            np.mean(rates)
        )
    weighted_edges = [
        (
            source,
            target,
            max(validation_weights[
                (
                    next(name for name, index in class_to_index.items() if index == source),
                    next(name for name, index in class_to_index.items() if index == target),
                )
            ], 1e-3),
        )
        for source, target, _ in graph_edges
    ]

    undirected_temperature, undirected_strength = choose_graph_parameters(
        validation,
        graph_edges,
        pairs,
        directed=False,
    )
    directed_temperature, directed_strength = choose_graph_parameters(
        validation,
        weighted_edges,
        pairs,
        directed=True,
    )
    arbitration_threshold = choose_arbitration_threshold(
        validation,
        weighted_edges,
        pairs,
    )

    rows = []
    for split in ("internal_test", "official_test"):
        models = split_models[split]
        labels = models[0]["labels"]
        base_scores = np.mean(
            [softmax(model["logits"]) for model in models],
            axis=0,
        )
        methods = {
            "probability_average": base_scores.argmax(axis=1),
            "confusion_graph_symmetric": graph_scores(
                base_scores,
                graph_edges,
                undirected_temperature,
                undirected_strength,
                directed=False,
            ).argmax(axis=1),
            "confusion_graph_directed": graph_scores(
                base_scores,
                weighted_edges,
                directed_temperature,
                directed_strength,
                directed=True,
            ).argmax(axis=1),
            "confusion_graph_arbitration": directional_arbitration(
                base_scores,
                weighted_edges,
                arbitration_threshold,
            ),
        }
        for method, prediction in methods.items():
            score_matrix = {
                "probability_average": base_scores,
                "confusion_graph_symmetric": graph_scores(
                    base_scores,
                    graph_edges,
                    undirected_temperature,
                    undirected_strength,
                    directed=False,
                ),
                "confusion_graph_directed": graph_scores(
                    base_scores,
                    weighted_edges,
                    directed_temperature,
                    directed_strength,
                    directed=True,
                ),
                "confusion_graph_arbitration": base_scores,
            }[method]
            rows.append(
                {
                    "split": split,
                    "method": method,
                    **metrics(labels, prediction),
                    **selected_pair_metrics(
                        labels,
                        score_matrix,
                        pairs,
                        prediction,
                    ),
                    "edits_from_probability_average": int(
                        np.sum(prediction != methods["probability_average"])
                    ),
                    "undirected_temperature": undirected_temperature,
                    "undirected_strength": undirected_strength,
                    "directed_temperature": directed_temperature,
                    "directed_strength": directed_strength,
                    "arbitration_threshold": arbitration_threshold,
                }
            )

    best_rows = []
    split_arrays = {}
    for split in ("internal_test", "official_test"):
        models = split_models[split]
        labels = models[0]["labels"]
        base_scores = np.mean(
            [softmax(model["logits"]) for model in models],
            axis=0,
        )
        symmetric_scores = graph_scores(
            base_scores,
            graph_edges,
            undirected_temperature,
            undirected_strength,
            directed=False,
        )
        directed_scores = graph_scores(
            base_scores,
            weighted_edges,
            directed_temperature,
            directed_strength,
            directed=True,
        )
        candidates = {
            "confusion_graph_symmetric": (
                symmetric_scores.argmax(axis=1),
                symmetric_scores,
            ),
            "confusion_graph_directed": (
                directed_scores.argmax(axis=1),
                directed_scores,
            ),
            "confusion_graph_arbitration": (
                directional_arbitration(
                    base_scores,
                    weighted_edges,
                    arbitration_threshold,
                ),
                base_scores,
            ),
        }
        split_arrays[split] = (labels, base_scores, candidates)
    for split, (labels, base_scores, candidates) in split_arrays.items():
        for method, (prediction, candidate_scores) in candidates.items():
            ci, delta = bootstrap_difference(
                labels,
                base_scores,
                prediction,
                pairs,
                candidate_scores,
            )
            best_rows.append(
                {
                    "split": split,
                    "method": method,
                    "baseline": "probability_average",
                    **{f"delta_{name}": value for name, value in delta.items()},
                    **{
                        f"delta_{name}_ci_low": interval[0]
                        for name, interval in ci.items()
                    },
                    **{
                        f"delta_{name}_ci_high": interval[1]
                        for name, interval in ci.items()
                    },
                }
            )

    summary_csv = OUTPUT / "graph_arbitration_summary_2026-12-14.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparison_csv = OUTPUT / "graph_arbitration_comparison_2026-12-14.csv"
    with comparison_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(best_rows[0]))
        writer.writeheader()
        writer.writerows(best_rows)
    payload = {
        "directions": direction_names,
        "parameters": {
            "undirected_temperature": undirected_temperature,
            "undirected_strength": undirected_strength,
            "directed_temperature": directed_temperature,
            "directed_strength": directed_strength,
            "arbitration_threshold": arbitration_threshold,
        },
        "summary": rows,
        "paired_bootstrap": best_rows,
        "summary_csv": str(summary_csv),
        "comparison_csv": str(comparison_csv),
    }
    json_path = OUTPUT / "graph_arbitration_2026-12-14.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
