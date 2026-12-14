from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
CONTROL_ROOT = RESULTS_ROOT / "clean_controls"
DATASET_JSON = ROOT / "work" / "data" / "Chair_clean70_15_15" / "dataset.json"
CROSS_ARCH_SUMMARY = ROOT / "outputs" / "cross_architecture_diagnosis_2026-11-08.json"
STABLE_STATS = ROOT / "outputs" / "stable_direction_statistics_2026-11-08.json"
OUTPUT_ROOT = ROOT / "outputs"
RNG = np.random.default_rng(20261213)

ORIGINAL_PAIRS = [
    ("armchair", "ball"),
    ("armchair", "easy"),
    ("armchair", "morris"),
    ("ball", "high"),
    ("easy", "morris"),
]

MODEL_NAMES = ("pointnet2_ssg", "dgcnn")
SPLIT_FILES = {
    "internal_test": "predictions_test.npz",
    "official_test": "predictions_official_test.npz",
    "validation": "predictions_val_best.npz",
}


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.int64),
        "predictions": data["predictions"].astype(np.int64),
        "logits": data["logits"].astype(np.float64),
        "object_ids": data["object_ids"].astype(str),
    }


def model_path(architecture: str, seed: int, split: str) -> Path:
    return RESULTS_ROOT / architecture / f"seed_{seed}" / SPLIT_FILES[split]


def selected_pairs() -> list[tuple[str, str]]:
    pairs = {tuple(sorted(pair)) for pair in ORIGINAL_PAIRS}
    summary = json.loads(CROSS_ARCH_SUMMARY.read_text(encoding="utf-8"))
    pairs.update(
        tuple(sorted(pair)) for pair in summary["common_stable_directions"]
    )
    return sorted(pairs)


def balanced_rate(
    labels: np.ndarray,
    first: int,
    second: int,
    event_first: np.ndarray,
    event_second: np.ndarray,
) -> float:
    first_values = event_first[labels == first]
    second_values = event_second[labels == second]
    return float(
        0.5
        * (
            np.mean(first_values)
            + np.mean(second_values)
        )
    )


def validation_threshold(
    labels: np.ndarray,
    logits: np.ndarray,
    first: int,
    second: int,
) -> float:
    mask = np.isin(labels, [first, second])
    binary = (labels[mask] == first).astype(np.int64)
    margin = logits[mask, first] - logits[mask, second]
    _, _, thresholds = roc_curve(binary, margin)
    finite = thresholds[np.isfinite(thresholds)]
    if finite.size == 0:
        return 0.0
    candidates = np.unique(finite)
    scored = []
    for threshold in candidates:
        prediction_first = margin >= threshold
        sensitivity = np.mean(prediction_first[binary == 1])
        specificity = np.mean(~prediction_first[binary == 0])
        scored.append(
            (
                0.5 * (sensitivity + specificity),
                -abs(float(threshold)),
                float(threshold),
            )
        )
    return max(scored)[2]


def pair_metrics(
    labels: np.ndarray,
    logits: np.ndarray,
    first: int,
    second: int,
    threshold: float,
) -> dict[str, float | int]:
    mask = np.isin(labels, [first, second])
    y = labels[mask]
    z = logits[mask]
    full_prediction = logits.argmax(axis=1)[mask]
    restricted_first = z[:, first] >= z[:, second]
    restricted_prediction = np.where(restricted_first, first, second)
    threshold_prediction = np.where(
        (z[:, first] - z[:, second]) >= threshold,
        first,
        second,
    )
    zero_prediction = np.where(
        (z[:, first] - z[:, second]) >= 0,
        first,
        second,
    )

    full_correct = full_prediction == y
    restricted_correct = restricted_prediction == y
    threshold_correct = threshold_prediction == y
    zero_correct = zero_prediction == y
    third_class = ~np.isin(full_prediction, [first, second])
    true_outranks_sibling = np.where(
        y == first,
        z[:, first] > z[:, second],
        z[:, second] > z[:, first],
    )
    recoverable = third_class & true_outranks_sibling
    pair_substitution = (
        ((y == first) & (full_prediction == second))
        | ((y == second) & (full_prediction == first))
    )

    full_ba = balanced_rate(
        y,
        first,
        second,
        full_correct,
        full_correct,
    )
    restricted_ba = balanced_rate(
        y,
        first,
        second,
        restricted_correct,
        restricted_correct,
    )
    threshold_ba = balanced_rate(
        y,
        first,
        second,
        threshold_correct,
        threshold_correct,
    )
    zero_ba = balanced_rate(
        y,
        first,
        second,
        zero_correct,
        zero_correct,
    )
    pair_sub_rate = balanced_rate(
        y,
        first,
        second,
        pair_substitution,
        pair_substitution,
    )
    third_rate = balanced_rate(
        y,
        first,
        second,
        third_class,
        third_class,
    )
    recovered_rate = balanced_rate(
        y,
        first,
        second,
        recoverable,
        recoverable,
    )
    recovered_among_third = (
        recovered_rate / third_rate if third_rate > 0 else float("nan")
    )
    full_error = 1.0 - full_ba
    competition_loss = restricted_ba - full_ba
    unrecovered_rate = full_error - recovered_rate

    return {
        "n_first": int(np.sum(y == first)),
        "n_second": int(np.sum(y == second)),
        "full_ba": full_ba,
        "restricted_ba": restricted_ba,
        "zero_margin_ba": zero_ba,
        "validation_threshold_ba": threshold_ba,
        "competition_loss": competition_loss,
        "validation_threshold_gain": threshold_ba - zero_ba,
        "validation_threshold": threshold,
        "pair_substitution_rate": pair_sub_rate,
        "third_class_rate": third_rate,
        "recovered_rate": recovered_rate,
        "recovered_among_third_class": recovered_among_third,
        "unrecovered_rate": unrecovered_rate,
        "component_sum_check": pair_sub_rate + third_rate - full_error,
        "recovery_sum_check": recovered_rate - competition_loss,
    }


def aggregate_bootstrap(
    grouped_payloads: list[list[tuple[np.ndarray, np.ndarray, int, int, float]]],
    replicates: int = 500,
) -> dict[str, list[float]]:
    names = (
        "full_ba",
        "restricted_ba",
        "competition_loss",
        "recovered_rate",
        "third_class_rate",
        "pair_substitution_rate",
    )
    values = {name: [] for name in names}
    for _ in range(replicates):
        metrics = defaultdict(list)
        for payloads in grouped_payloads:
            for y, z, first, second, threshold in payloads:
                first_indices = np.flatnonzero(y == first)
                second_indices = np.flatnonzero(y == second)
                sampled = np.concatenate(
                    [
                        RNG.choice(
                            first_indices,
                            size=len(first_indices),
                            replace=True,
                        ),
                        RNG.choice(
                            second_indices,
                            size=len(second_indices),
                            replace=True,
                        ),
                    ]
                )
                result = pair_metrics(
                    y[sampled],
                    z[sampled],
                    first,
                    second,
                    threshold,
                )
                for name in names:
                    metrics[name].append(float(result[name]))
        for name in names:
            values[name].append(float(np.mean(metrics[name])))
    return {
        name: [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ]
        for name, samples in values.items()
    }


def probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def align_models(models: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
    shared = set(models[0]["object_ids"])
    for model in models[1:]:
        shared &= set(model["object_ids"])
    object_ids = sorted(shared)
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


def ensemble_scores(models: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    aligned = align_models(models)
    labels = aligned[0]["labels"]
    scores = np.mean(
        [probabilities(model["logits"]) for model in aligned],
        axis=0,
    )
    return labels, scores


def control_models(split: str) -> dict[str, list[dict[str, np.ndarray]]]:
    filename = SPLIT_FILES[split]
    ordinary = [
        load_arrays(RESULTS_ROOT / "pointnet2_ssg" / f"seed_{seed}" / filename)
        for seed in range(3)
    ] + [
        load_arrays(
            CONTROL_ROOT
            / "ordinary_extra"
            / f"seed_{seed}"
            / filename
        )
        for seed in range(3, 6)
    ]
    conditional = [
        load_arrays(
            CONTROL_ROOT
            / "conditional_random3"
            / f"seed_{seed}"
            / filename
        )
        for seed in range(3)
    ]
    return {
        "ordinary6": ordinary,
        "conditional3": conditional,
        "mixed6": ordinary[:3] + conditional,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metadata = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    class_to_index = metadata["class_to_idx"]
    index_to_class = {
        index: name for name, index in class_to_index.items()
    }
    pairs = selected_pairs()
    pair_rows: list[dict[str, object]] = []
    bootstrap_groups: dict[tuple[str, str], list[list[tuple[np.ndarray, np.ndarray, int, int, float]]]] = defaultdict(list)

    for architecture in MODEL_NAMES:
        for split in ("internal_test", "official_test"):
            for seed in range(3):
                validation = load_arrays(model_path(architecture, seed, "validation"))
                evaluation = load_arrays(model_path(architecture, seed, split))
                seed_payloads = []
                for first_name, second_name in pairs:
                    first = class_to_index[first_name]
                    second = class_to_index[second_name]
                    threshold = validation_threshold(
                        validation["labels"],
                        validation["logits"],
                        first,
                        second,
                    )
                    mask = np.isin(
                        evaluation["labels"],
                        [first, second],
                    )
                    y = evaluation["labels"][mask]
                    z = evaluation["logits"][mask]
                    metrics = pair_metrics(
                        y,
                        z,
                        first,
                        second,
                        threshold,
                    )
                    pair_rows.append(
                        {
                            "architecture": architecture,
                            "split": split,
                            "seed": seed,
                            "pair": f"{first_name}-{second_name}",
                            **metrics,
                        }
                    )
                    seed_payloads.append(
                        (y, z, first, second, threshold)
                    )
                bootstrap_groups[(architecture, split)].append(seed_payloads)

    pair_csv = OUTPUT_ROOT / "competition_revision_pair_metrics_2026-12-13.csv"
    write_csv(pair_csv, pair_rows)

    grouped = defaultdict(list)
    for row in pair_rows:
        grouped[(row["architecture"], row["split"], row["pair"])].append(row)
    pair_mean_rows = []
    metric_names = [
        "full_ba",
        "restricted_ba",
        "zero_margin_ba",
        "validation_threshold_ba",
        "competition_loss",
        "validation_threshold_gain",
        "pair_substitution_rate",
        "third_class_rate",
        "recovered_rate",
        "recovered_among_third_class",
        "unrecovered_rate",
    ]
    for (architecture, split, pair), rows in sorted(grouped.items()):
        mean_row = {
            "architecture": architecture,
            "split": split,
            "pair": pair,
            "n_first": int(rows[0]["n_first"]),
            "n_second": int(rows[0]["n_second"]),
        }
        for name in metric_names:
            mean_row[name] = float(np.mean([float(row[name]) for row in rows]))
        pair_mean_rows.append(mean_row)
    pair_mean_csv = OUTPUT_ROOT / "competition_revision_pair_mean_2026-12-13.csv"
    write_csv(pair_mean_csv, pair_mean_rows)

    summary_rows = []
    for architecture in MODEL_NAMES:
        for split in ("internal_test", "official_test"):
            subset = [
                row
                for row in pair_rows
                if row["architecture"] == architecture
                and row["split"] == split
            ]
            summary = {
                "architecture": architecture,
                "split": split,
            }
            for name in metric_names:
                summary[name] = float(
                    np.mean([float(row[name]) for row in subset])
                )
            ci = aggregate_bootstrap(
                bootstrap_groups[(architecture, split)]
            )
            for name, interval in ci.items():
                summary[f"{name}_ci_low"] = interval[0]
                summary[f"{name}_ci_high"] = interval[1]
            summary_rows.append(summary)

    all_pair_rows = []
    all_pairs = list(combinations(range(len(index_to_class)), 2))
    for architecture in MODEL_NAMES:
        for split in ("internal_test", "official_test"):
            pair_seed_losses = defaultdict(list)
            for seed in range(3):
                evaluation = load_arrays(model_path(architecture, seed, split))
                for first, second in all_pairs:
                    mask = np.isin(evaluation["labels"], [first, second])
                    if not np.any(evaluation["labels"] == first) or not np.any(
                        evaluation["labels"] == second
                    ):
                        continue
                    y = evaluation["labels"][mask]
                    z = evaluation["logits"][mask]
                    metrics = pair_metrics(
                        y,
                        z,
                        first,
                        second,
                        0.0,
                    )
                    pair_seed_losses[(first, second)].append(metrics)
            for (first, second), values in pair_seed_losses.items():
                pair_name = f"{index_to_class[first]}-{index_to_class[second]}"
                all_pair_rows.append(
                    {
                        "architecture": architecture,
                        "split": split,
                        "pair": pair_name,
                        "selected": pair_name
                        in {f"{a}-{b}" for a, b in pairs},
                        "full_ba": float(
                            np.mean([value["full_ba"] for value in values])
                        ),
                        "restricted_ba": float(
                            np.mean(
                                [value["restricted_ba"] for value in values]
                            )
                        ),
                        "competition_loss": float(
                            np.mean(
                                [value["competition_loss"] for value in values]
                            )
                        ),
                    }
                )
    all_pair_csv = OUTPUT_ROOT / "competition_revision_all_pairs_2026-12-13.csv"
    write_csv(all_pair_csv, all_pair_rows)

    all_pair_summary = []
    for architecture in MODEL_NAMES:
        for split in ("internal_test", "official_test"):
            rows = [
                row
                for row in all_pair_rows
                if row["architecture"] == architecture
                and row["split"] == split
            ]
            selected = [row for row in rows if row["selected"]]
            selected_loss = float(
                np.mean([row["competition_loss"] for row in selected])
            )
            all_losses = np.asarray(
                [row["competition_loss"] for row in rows],
                dtype=float,
            )
            all_pair_summary.append(
                {
                    "architecture": architecture,
                    "split": split,
                    "pair_count": len(rows),
                    "selected_pair_count": len(selected),
                    "all_mean_loss": float(np.mean(all_losses)),
                    "all_median_loss": float(np.median(all_losses)),
                    "all_q25_loss": float(np.quantile(all_losses, 0.25)),
                    "all_q75_loss": float(np.quantile(all_losses, 0.75)),
                    "selected_mean_loss": selected_loss,
                    "selected_percentile": float(
                        np.mean(all_losses <= selected_loss)
                    ),
                    "all_pairs_at_or_above_selected": int(
                        np.sum(all_losses >= selected_loss)
                    ),
                }
            )

    control_rows = []
    for split in ("internal_test", "official_test"):
        models = control_models(split)
        for method, method_models in models.items():
            labels, scores = ensemble_scores(method_models)
            for first_name, second_name in pairs:
                first = class_to_index[first_name]
                second = class_to_index[second_name]
                mask = np.isin(labels, [first, second])
                metrics = pair_metrics(
                    labels[mask],
                    scores[mask],
                    first,
                    second,
                    0.0,
                )
                control_rows.append(
                    {
                        "split": split,
                        "method": method,
                        "pair": f"{first_name}-{second_name}",
                        **metrics,
                    }
                )
    control_csv = OUTPUT_ROOT / "competition_revision_controls_2026-12-13.csv"
    write_csv(control_csv, control_rows)
    control_summary = []
    for split in ("internal_test", "official_test"):
        for method in ("ordinary6", "conditional3", "mixed6"):
            rows = [
                row
                for row in control_rows
                if row["split"] == split and row["method"] == method
            ]
            control_summary.append(
                {
                    "split": split,
                    "method": method,
                    "full_ba": float(
                        np.mean([row["full_ba"] for row in rows])
                    ),
                    "restricted_ba": float(
                        np.mean([row["restricted_ba"] for row in rows])
                    ),
                    "competition_loss": float(
                        np.mean(
                            [row["competition_loss"] for row in rows]
                        )
                    ),
                    "recovered_rate": float(
                        np.mean([row["recovered_rate"] for row in rows])
                    ),
                    "third_class_rate": float(
                        np.mean([row["third_class_rate"] for row in rows])
                    ),
                    "pair_substitution_rate": float(
                        np.mean(
                            [row["pair_substitution_rate"] for row in rows]
                        )
                    ),
                }
            )
    intervention = json.loads(
        (
            OUTPUT_ROOT
            / "clean_intervention_comparison_2026-11-08.json"
        ).read_text(encoding="utf-8")
    )
    fixed_effects = intervention["fixed_comparison"]

    selection_rows = []
    stable = json.loads(STABLE_STATS.read_text(encoding="utf-8"))["rows"]
    original_set = {
        tuple(sorted(pair)) for pair in ORIGINAL_PAIRS
    }
    common_set = {
        tuple(sorted(pair))
        for pair in json.loads(
            CROSS_ARCH_SUMMARY.read_text(encoding="utf-8")
        )["common_stable_directions"]
    }
    for first_name, second_name in pairs:
        pair = (first_name, second_name)
        directions = [
            row
            for row in stable
            if tuple(sorted(row["direction"].split("->"))) == pair
        ]
        internal_errors = []
        official_errors = []
        for row in directions:
            architecture = row["architecture"]
            true_name, predicted_name = row["direction"].split("->")
            true_index = class_to_index[true_name]
            predicted_index = class_to_index[predicted_name]
            for seed in range(3):
                internal = load_arrays(
                    model_path(architecture, seed, "internal_test")
                )
                official = load_arrays(
                    model_path(architecture, seed, "official_test")
                )
                internal_count = int(
                    np.sum(
                        (internal["labels"] == true_index)
                        & (internal["predictions"] == predicted_index)
                    )
                )
                official_count = int(
                    np.sum(
                        (official["labels"] == true_index)
                        & (official["predictions"] == predicted_index)
                    )
                )
                internal_errors.append(
                    (architecture, seed, internal_count, true_index)
                )
                official_errors.append(
                    (architecture, seed, official_count, true_index)
                )
        internal_worst = max(
            internal_errors,
            key=lambda item: item[2],
            default=("", -1, 0, -1),
        )
        official_worst = max(
            official_errors,
            key=lambda item: item[2],
            default=("", -1, 0, -1),
        )
        internal_denominator = int(
            np.sum(
                load_arrays(
                    model_path(
                        internal_worst[0] or MODEL_NAMES[0],
                        0,
                        "internal_test",
                    )
                )["labels"]
                == internal_worst[3]
            )
        )
        official_denominator = int(
            np.sum(
                load_arrays(
                    model_path(
                        official_worst[0] or MODEL_NAMES[0],
                        0,
                        "official_test",
                    )
                )["labels"]
                == official_worst[3]
            )
        )
        selection_rows.append(
            {
                "pair": f"{first_name}-{second_name}",
                "original_pair": pair in original_set,
                "internally_shared_direction": pair in common_set,
                "direction_tests": len(directions),
                "external_fdr_passes": sum(
                    bool(row["official_confirmed"]) for row in directions
                ),
                "internal_worst_seed_errors": (
                    f"{internal_worst[0]} seed {internal_worst[1]}: "
                    f"{internal_worst[2]}/{internal_denominator}"
                    if internal_worst[1] >= 0
                    else ""
                ),
                "official_worst_seed_errors": (
                    f"{official_worst[0]} seed {official_worst[1]}: "
                    f"{official_worst[2]}/{official_denominator}"
                    if official_worst[1] >= 0
                    else ""
                ),
            }
        )
    selection_csv = OUTPUT_ROOT / "competition_revision_selection_map_2026-12-13.csv"
    write_csv(selection_csv, selection_rows)

    stable_rows = json.loads(
        STABLE_STATS.read_text(encoding="utf-8")
    )["rows"]
    pvalues = np.asarray(
        [row["official_worst_seed_p"] for row in stable_rows],
        dtype=float,
    )
    test_count = len(stable_rows)
    order = np.argsort(pvalues)
    harmonic = float(np.sum(1 / np.arange(1, test_count + 1)))
    by_values = np.empty(test_count, dtype=float)
    for rank, index in enumerate(order, start=1):
        by_values[index] = min(
            1.0,
            pvalues[index] * test_count * harmonic / rank,
        )
    for index in range(test_count - 2, -1, -1):
        current = order[index]
        following = order[index + 1]
        by_values[current] = min(
            by_values[current],
            by_values[following],
        )
    fdr_rows = [
        {
            "architecture": row["architecture"],
            "direction": row["direction"],
            "worst_seed_p": row["official_worst_seed_p"],
            "bh_q": row["official_bh_q"],
            "by_q": float(by_values[index]),
            "bh_pass": bool(row["official_bh_q"] <= 0.05),
            "by_pass": bool(by_values[index] <= 0.05),
        }
        for index, row in enumerate(stable_rows)
    ]
    fdr_csv = OUTPUT_ROOT / "competition_revision_fdr_sensitivity_2026-12-13.csv"
    write_csv(fdr_csv, fdr_rows)
    fdr_summary = {
        "tests": test_count,
        "bh_passed_tests": sum(row["bh_pass"] for row in fdr_rows),
        "by_passed_tests": sum(row["by_pass"] for row in fdr_rows),
        "bh_unique_directions": len(
            {
                tuple(sorted(row["direction"].split("->")))
                for row in fdr_rows
                if row["bh_pass"]
            }
        ),
        "by_unique_directions": len(
            {
                tuple(sorted(row["direction"].split("->")))
                for row in fdr_rows
                if row["by_pass"]
            }
        ),
        "by_directions": sorted(
            {
                row["direction"]
                for row in fdr_rows
                if row["by_pass"]
            }
        ),
    }

    payload = {
        "selected_pairs": [f"{a}-{b}" for a, b in pairs],
        "architecture_split_summary": summary_rows,
        "all_pair_summary": all_pair_summary,
        "control_summary": control_summary,
        "fixed_effects": fixed_effects,
        "conditional_groups": [
            index_to_class[index] for index in [20, 25, 28]
        ],
        "conditional_parameter_delta": {
            "absolute": 1676928 - 1668961,
            "relative": (1676928 - 1668961) / 1668961,
        },
        "pair_csv": str(pair_csv),
        "pair_mean_csv": str(pair_mean_csv),
        "all_pair_csv": str(all_pair_csv),
        "control_csv": str(control_csv),
        "selection_csv": str(selection_csv),
        "fdr_csv": str(fdr_csv),
        "fdr_summary": fdr_summary,
    }
    (OUTPUT_ROOT / "competition_revision_summary_2026-12-13.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Competition Revision Analysis",
        "",
        "Date: 2026-12-13",
        "",
        "## Main comparison",
        "",
        "Restricted two-class balanced accuracy minus full 33-class balanced "
        "accuracy on the same objects.",
        "",
        "| Architecture | Split | Zero-margin BA | Validation-threshold BA | "
        "Full BA | Competition loss | Loss 95% CI | Third-class rate | "
        "Recoverable rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['architecture']} | {row['split']} | "
            f"{row['zero_margin_ba'] * 100:.2f}% | "
            f"{row['validation_threshold_ba'] * 100:.2f}% | "
            f"{row['full_ba'] * 100:.2f}% | "
            f"{row['competition_loss'] * 100:.2f} pp | "
            f"[{row['competition_loss_ci_low'] * 100:.2f}, "
            f"{row['competition_loss_ci_high'] * 100:.2f}] | "
            f"{row['third_class_rate'] * 100:.2f}% | "
            f"{row['recovered_rate'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## All-pair distribution",
            "",
            "| Architecture | Split | Pairs | All mean loss | Selected mean loss | "
            "Selected percentile |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in all_pair_summary:
        lines.append(
            f"| {row['architecture']} | {row['split']} | "
            f"{row['pair_count']} | {row['all_mean_loss'] * 100:.2f} pp | "
            f"{row['selected_mean_loss'] * 100:.2f} pp | "
            f"{row['selected_percentile'] * 100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Matched-cost controls",
            "",
            "| Split | Method | Restricted BA | Full BA | Competition loss | "
            "OA change vs ordinary 6 | OA change 95% CI | fixes/harms |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in control_summary:
        lines.append(
            f"| {row['split']} | {row['method']} | "
            f"{row['restricted_ba'] * 100:.2f}% | "
            f"{row['full_ba'] * 100:.2f}% | "
            f"{row['competition_loss'] * 100:.2f} pp | "
            + (
                f"{fixed_effects[row['split']]['delta']['oa'] * 100:+.3f} pp | "
                f"[{fixed_effects[row['split']]['delta_ci95']['oa'][0] * 100:+.3f}, "
                f"{fixed_effects[row['split']]['delta_ci95']['oa'][1] * 100:+.3f}] | "
                f"{fixed_effects[row['split']]['fixes']}/"
                f"{fixed_effects[row['split']]['harms']} |"
                if row["method"] == "mixed6"
                else " | | |"
            )
        )
    lines.extend(
        [
            "",
            "## Conditional-head scope",
            "",
            "- Random conditional group: rex, straight, vertical_back.",
            "- Parameter increase: 7,967 parameters, or 0.48% relative to the "
            "ordinary PointNet++ model.",
            "- The conditional model shares the same backbone and adds one "
            "linear group head; it does not add an additional point encoder.",
            "",
            "## Multiple-testing dependence sensitivity",
            "",
            f"- Benjamini-Hochberg retained {fdr_summary['bh_passed_tests']} "
            f"of {test_count} tests, covering "
            f"{fdr_summary['bh_unique_directions']} unique directions.",
            f"- Benjamini-Yekutieli, valid under arbitrary dependence, retained "
            f"{fdr_summary['by_passed_tests']} tests, covering "
            f"{fdr_summary['by_unique_directions']} unique directions.",
            "",
        ]
    )
    report = OUTPUT_ROOT / "competition_revision_summary_2026-12-13.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    payload["report"] = str(report)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
