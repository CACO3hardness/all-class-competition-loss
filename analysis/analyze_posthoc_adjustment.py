from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
CONTROL_ROOT = RESULTS_ROOT / "clean_controls"
OUTPUT_ROOT = ROOT / "outputs"
DATASET_JSON = ROOT / "work" / "data" / "Chair_clean70_15_15" / "dataset.json"
SPLIT_REPORT = ROOT / "work" / "data" / "Chair_clean70_15_15" / "split_report.json"
COMPETITION_SUMMARY = OUTPUT_ROOT / "competition_revision_summary_2026-12-13.json"
RNG = np.random.default_rng(20261213)

FILES = {
    "internal_test": "predictions_test.npz",
    "official_test": "predictions_official_test.npz",
    "validation": "predictions_val_best.npz",
}
ALPHA_GRID = np.round(np.arange(0.0, 2.0001, 0.05), 2)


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
        lookup = {object_id: index for index, object_id in enumerate(model["object_ids"])}
        indices = np.asarray([lookup[object_id] for object_id in ids], dtype=np.int64)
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


def ensemble_log_probs(models: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    aligned = align(models)
    labels = aligned[0]["labels"]
    probs = np.mean([softmax(model["logits"]) for model in aligned], axis=0)
    return labels, np.log(np.clip(probs, 1e-12, None))


def adjusted(logits: np.ndarray, bias: np.ndarray, alpha: float) -> np.ndarray:
    return logits + alpha * bias


def choose_alpha(
    labels: np.ndarray,
    logits: np.ndarray,
    bias: np.ndarray,
) -> tuple[float, float]:
    scores = []
    for alpha in ALPHA_GRID:
        prediction = adjusted(logits, bias, alpha).argmax(axis=1)
        scores.append(balanced_accuracy_score(labels, prediction))
    best = max(scores)
    indices = [index for index, value in enumerate(scores) if abs(value - best) < 1e-12]
    index = min(indices, key=lambda item: ALPHA_GRID[item])
    return float(ALPHA_GRID[index]), float(best)


def metrics(labels: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "oa": float(np.mean(labels == prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "errors": int(np.sum(labels != prediction)),
    }


def selected_pair_metrics(
    labels: np.ndarray,
    prediction: np.ndarray,
    has_logits: bool,
    scores: np.ndarray,
    pairs: list[tuple[int, int]],
) -> dict[str, float]:
    full_values = []
    restricted_values = []
    substitution_values = []
    outside_values = []
    for first, second in pairs:
        mask = np.isin(labels, [first, second])
        y = labels[mask]
        pred_full = prediction[mask]
        pred_restricted = np.where(
            scores[mask, first] >= scores[mask, second],
            first,
            second,
        )
        full_correct = pred_full == y
        restricted_correct = pred_restricted == y
        substitution = (
            ((y == first) & (pred_full == second))
            | ((y == second) & (pred_full == first))
        )
        outside = ~np.isin(pred_full, [first, second])
        full_ba = 0.5 * (
            np.mean(full_correct[y == first])
            + np.mean(full_correct[y == second])
        )
        restricted_ba = 0.5 * (
            np.mean(restricted_correct[y == first])
            + np.mean(restricted_correct[y == second])
        )
        sub_rate = 0.5 * (
            np.mean(substitution[y == first])
            + np.mean(substitution[y == second])
        )
        outside_rate = 0.5 * (
            np.mean(outside[y == first])
            + np.mean(outside[y == second])
        )
        full_values.append(full_ba)
        restricted_values.append(restricted_ba)
        substitution_values.append(sub_rate)
        outside_values.append(outside_rate)
    full = float(np.mean(full_values))
    restricted = float(np.mean(restricted_values))
    return {
        "pair_full_ba": full,
        "pair_restricted_ba": restricted,
        "pair_competition_loss": restricted - full,
        "pair_substitution_rate": float(np.mean(substitution_values)),
        "outside_class_rate": float(np.mean(outside_values)),
    }


def aggregate_bootstrap_delta(
    baseline_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    corrected_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    pairs: list[tuple[int, int]],
    replicates: int = 500,
) -> dict[str, list[float]]:
    metrics_to_track = (
        "balanced_accuracy",
        "pair_full_ba",
        "pair_competition_loss",
    )
    values = {name: [] for name in metrics_to_track}
    for _ in range(replicates):
        deltas = defaultdict(list)
        for (y0, pred0, score0), (y1, pred1, score1) in zip(
            baseline_rows,
            corrected_rows,
        ):
            count = len(y0)
            sample = RNG.integers(0, count, count)
            y = y0[sample]
            m0 = metrics(y, pred0[sample])
            m1 = metrics(y, pred1[sample])
            p0 = selected_pair_metrics(y, pred0[sample], True, score0[sample], pairs)
            p1 = selected_pair_metrics(y, pred1[sample], True, score1[sample], pairs)
            for name in metrics_to_track:
                if name == "balanced_accuracy":
                    deltas[name].append(m1[name] - m0[name])
                else:
                    deltas[name].append(p1[name] - p0[name])
        for name in metrics_to_track:
            values[name].append(float(np.mean(deltas[name])))
    return {
        name: [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ]
        for name, samples in values.items()
    }


def evaluate_model_set(
    architecture: str,
    seeds: list[int],
    paths: dict[int, dict[str, Path]],
    bias: np.ndarray,
    pairs: list[tuple[int, int]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = []
    bootstrap = {}
    for split in ("internal_test", "official_test"):
        baseline_rows = []
        corrected_rows = []
        for seed in seeds:
            validation = load(paths[seed]["validation"])
            evaluation = load(paths[seed][split])
            alpha, validation_ba = choose_alpha(
                validation["labels"],
                validation["logits"],
                bias,
            )
            baseline_scores = evaluation["logits"]
            corrected_scores = adjusted(baseline_scores, bias, alpha)
            baseline_pred = baseline_scores.argmax(axis=1)
            corrected_pred = corrected_scores.argmax(axis=1)
            baseline = metrics(evaluation["labels"], baseline_pred)
            corrected = metrics(evaluation["labels"], corrected_pred)
            baseline_pairs = selected_pair_metrics(
                evaluation["labels"],
                baseline_pred,
                True,
                baseline_scores,
                pairs,
            )
            corrected_pairs = selected_pair_metrics(
                evaluation["labels"],
                corrected_pred,
                True,
                corrected_scores,
                pairs,
            )
            rows.append(
                {
                    "model_set": architecture,
                    "split": split,
                    "seed": seed,
                    "selected_alpha": alpha,
                    "validation_ba": validation_ba,
                    **{f"baseline_{name}": value for name, value in baseline.items()},
                    **{f"corrected_{name}": value for name, value in corrected.items()},
                    **{f"baseline_{name}": value for name, value in baseline_pairs.items()},
                    **{f"corrected_{name}": value for name, value in corrected_pairs.items()},
                }
            )
            baseline_rows.append(
                (evaluation["labels"], baseline_pred, baseline_scores)
            )
            corrected_rows.append(
                (evaluation["labels"], corrected_pred, corrected_scores)
            )
        bootstrap[split] = aggregate_bootstrap_delta(
            baseline_rows,
            corrected_rows,
            pairs,
        )
    return rows, bootstrap


def main() -> None:
    metadata = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    class_to_index = metadata["class_to_idx"]
    split_report = json.loads(SPLIT_REPORT.read_text(encoding="utf-8"))
    train_counts = np.asarray(
        [
            split_report["class_counts"]["train"][name]
            for name in sorted(class_to_index, key=class_to_index.get)
        ],
        dtype=float,
    )
    prior = train_counts / train_counts.sum()
    bias = -np.log(np.clip(prior, 1e-12, None))
    bias -= bias.mean()
    pair_names = json.loads(
        COMPETITION_SUMMARY.read_text(encoding="utf-8")
    )["selected_pairs"]
    pairs = [
        tuple(class_to_index[name] for name in pair_name.split("-"))
        for pair_name in pair_names
    ]

    rows = []
    bootstraps = {}
    for architecture in ("pointnet2_ssg", "dgcnn"):
        paths = {
            seed: {
                split: RESULTS_ROOT / architecture / f"seed_{seed}" / filename
                for split, filename in FILES.items()
            }
            for seed in range(3)
        }
        model_rows, bootstrap = evaluate_model_set(
            architecture,
            [0, 1, 2],
            paths,
            bias,
            pairs,
        )
        rows.extend(model_rows)
        bootstraps[architecture] = bootstrap

    ordinary_paths = {
        seed: {
            split: (
                RESULTS_ROOT / "pointnet2_ssg" / f"seed_{seed}" / filename
                if seed < 3
                else CONTROL_ROOT / "ordinary_extra" / f"seed_{seed}" / filename
            )
            for split, filename in FILES.items()
        }
        for seed in range(6)
    }
    for split in ("internal_test", "official_test"):
        validation_models = align(
            [load(ordinary_paths[seed]["validation"]) for seed in range(6)]
        )
        evaluation_models = align(
            [load(ordinary_paths[seed][split]) for seed in range(6)]
        )
        validation_labels = validation_models[0]["labels"]
        validation_log_probs = np.mean(
            [softmax(model["logits"]) for model in validation_models],
            axis=0,
        )
        validation_log_probs = np.log(np.clip(validation_log_probs, 1e-12, None))
        alpha, validation_ba = choose_alpha(
            validation_labels,
            validation_log_probs,
            bias,
        )
        labels = evaluation_models[0]["labels"]
        evaluation_log_probs = np.mean(
            [softmax(model["logits"]) for model in evaluation_models],
            axis=0,
        )
        evaluation_log_probs = np.log(np.clip(evaluation_log_probs, 1e-12, None))
        baseline_scores = evaluation_log_probs
        corrected_scores = adjusted(baseline_scores, bias, alpha)
        baseline_pred = baseline_scores.argmax(axis=1)
        corrected_pred = corrected_scores.argmax(axis=1)
        baseline = metrics(labels, baseline_pred)
        corrected = metrics(labels, corrected_pred)
        baseline_pairs = selected_pair_metrics(
            labels,
            baseline_pred,
            True,
            baseline_scores,
            pairs,
        )
        corrected_pairs = selected_pair_metrics(
            labels,
            corrected_pred,
            True,
            corrected_scores,
            pairs,
        )
        rows.append(
            {
                "model_set": "ordinary6",
                "split": split,
                "seed": 0,
                "selected_alpha": alpha,
                "validation_ba": validation_ba,
                **{f"baseline_{name}": value for name, value in baseline.items()},
                **{f"corrected_{name}": value for name, value in corrected.items()},
                **{f"baseline_{name}": value for name, value in baseline_pairs.items()},
                **{f"corrected_{name}": value for name, value in corrected_pairs.items()},
            }
        )

    output_csv = OUTPUT_ROOT / "posthoc_logit_adjustment_2026-12-13.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for model_set in ("pointnet2_ssg", "dgcnn", "ordinary6"):
        for split in ("internal_test", "official_test"):
            subset = [
                row
                for row in rows
                if row["model_set"] == model_set and row["split"] == split
            ]
            summary = {
                "model_set": model_set,
                "split": split,
                "selected_alpha": float(np.mean([row["selected_alpha"] for row in subset])),
            }
            for name in (
                "oa",
                "macro_f1",
                "balanced_accuracy",
                "errors",
                "pair_full_ba",
                "pair_restricted_ba",
                "pair_competition_loss",
                "pair_substitution_rate",
                "outside_class_rate",
            ):
                summary[f"baseline_{name}"] = float(
                    np.mean([float(row[f"baseline_{name}"]) for row in subset])
                )
                summary[f"corrected_{name}"] = float(
                    np.mean([float(row[f"corrected_{name}"]) for row in subset])
                )
                summary[f"delta_{name}"] = (
                    summary[f"corrected_{name}"] - summary[f"baseline_{name}"]
                )
            summary_rows.append(summary)

    summary_csv = OUTPUT_ROOT / "posthoc_logit_adjustment_summary_2026-12-13.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "alpha_grid": ALPHA_GRID.tolist(),
        "bias_definition": "-log(train class prior), mean-centred",
        "rows": rows,
        "summary": summary_rows,
        "bootstrap": bootstraps,
        "csv": str(output_csv),
        "summary_csv": str(summary_csv),
    }
    (OUTPUT_ROOT / "posthoc_logit_adjustment_2026-12-13.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Post-hoc Logit Adjustment",
        "",
        "Date: 2026-12-13",
        "",
        "Bias: negative log training-class prior, mean-centred. Alpha is selected "
        "on the validation split only.",
        "",
        "| Model set | Split | Alpha | Baseline BA | Corrected BA | Delta BA | "
        "Baseline pair loss | Corrected pair loss | Delta pair loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['model_set']} | {row['split']} | "
            f"{row['selected_alpha']:.2f} | "
            f"{row['baseline_balanced_accuracy'] * 100:.2f}% | "
            f"{row['corrected_balanced_accuracy'] * 100:.2f}% | "
            f"{row['delta_balanced_accuracy'] * 100:+.2f} pp | "
            f"{row['baseline_pair_competition_loss'] * 100:.2f} pp | "
            f"{row['corrected_pair_competition_loss'] * 100:.2f} pp | "
            f"{row['delta_pair_competition_loss'] * 100:+.2f} pp |"
        )
    report = OUTPUT_ROOT / "posthoc_logit_adjustment_2026-12-13.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["report"] = str(report)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
