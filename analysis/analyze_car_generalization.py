from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CAR_ROOT = ROOT / "work" / "car"
OUTPUT_ROOT = ROOT / "outputs"
RESULTS = {
    "pointnet2_ssg": CAR_ROOT / "results" / "car" / "pointnet2_ssg_controlled",
    "dgcnn": CAR_ROOT / "results" / "car" / "dgcnn_controlled",
}
MODEL_NAMES = ("pointnet2_ssg", "dgcnn")


def load(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.int64),
        "predictions": data["predictions"].astype(np.int64),
        "logits": data["logits"].astype(np.float64),
        "object_ids": data["object_ids"].astype(str),
    }


def stable_directions(
    validation_by_seed: list[dict[str, np.ndarray]],
    class_names: list[str],
) -> list[dict[str, object]]:
    directions = []
    num_classes = len(class_names)
    for first in range(num_classes):
        support = np.mean(
            [np.sum(model["labels"] == first) for model in validation_by_seed]
        )
        if support < 20:
            continue
        for second in range(num_classes):
            if first == second:
                continue
            rates = []
            for model in validation_by_seed:
                denominator = np.sum(model["labels"] == first)
                rates.append(
                    np.sum(
                        (model["labels"] == first)
                        & (model["predictions"] == second)
                    )
                    / denominator
                )
            rates = np.asarray(rates, dtype=float)
            if (
                np.mean(rates) >= 0.05
                and np.min(rates) >= 0.03
                and np.sum(rates >= 0.05) >= 2
            ):
                directions.append(
                    {
                        "first": first,
                        "second": second,
                        "direction": f"{class_names[first]}->{class_names[second]}",
                        "support": int(round(support)),
                        "mean_rate": float(np.mean(rates)),
                        "min_rate": float(np.min(rates)),
                        "max_rate": float(np.max(rates)),
                    }
                )
    return directions


def pair_metrics(
    model: dict[str, np.ndarray],
    first: int,
    second: int,
) -> dict[str, float]:
    mask = np.isin(model["labels"], [first, second])
    labels = model["labels"][mask]
    logits = model["logits"][mask]
    full_prediction = logits.argmax(axis=1)
    restricted_prediction = np.where(
        logits[:, first] >= logits[:, second],
        first,
        second,
    )
    full_correct = full_prediction == labels
    restricted_correct = restricted_prediction == labels
    outside = ~np.isin(full_prediction, [first, second])
    true_outranks_sibling = np.where(
        labels == first,
        logits[:, first] > logits[:, second],
        logits[:, second] > logits[:, first],
    )
    recoverable = outside & true_outranks_sibling

    def balanced(values: np.ndarray) -> float:
        return float(
            0.5
            * (
                np.mean(values[labels == first])
                + np.mean(values[labels == second])
            )
        )

    full_ba = balanced(full_correct)
    restricted_ba = balanced(restricted_correct)
    outside_rate = balanced(outside)
    recovered_rate = balanced(recoverable)
    return {
        "full_ba": full_ba,
        "restricted_ba": restricted_ba,
        "competition_loss": restricted_ba - full_ba,
        "outside_class_rate": outside_rate,
        "recovered_rate": recovered_rate,
        "recovered_among_outside": (
            recovered_rate / outside_rate
            if outside_rate > 0
            else float("nan")
        ),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metadata = json.loads(
        (
            CAR_ROOT
            / "data"
            / "fg3d"
            / "Car_1024"
            / "dataset.json"
        ).read_text(encoding="utf-8")
    )
    class_names = [
        name
        for name, _ in sorted(
            metadata["class_to_idx"].items(),
            key=lambda item: item[1],
        )
    ]
    validation = {}
    test = {}
    stable = {}
    for architecture in MODEL_NAMES:
        validation[architecture] = [
            load(RESULTS[architecture] / f"seed_{seed}" / "predictions_val.npz")
            for seed in range(5)
        ]
        test[architecture] = [
            load(RESULTS[architecture] / f"seed_{seed}" / "predictions_test.npz")
            for seed in range(5)
        ]
        stable[architecture] = stable_directions(
            validation[architecture],
            class_names,
        )

    stable_sets = {
        architecture: {
            (row["first"], row["second"])
            for row in rows
        }
        for architecture, rows in stable.items()
    }
    common = sorted(
        stable_sets["pointnet2_ssg"] & stable_sets["dgcnn"]
    )

    per_seed_rows = []
    for architecture in MODEL_NAMES:
        for seed, model in enumerate(test[architecture]):
            for first, second in common:
                result = pair_metrics(model, first, second)
                per_seed_rows.append(
                    {
                        "architecture": architecture,
                        "seed": seed,
                        "direction": f"{class_names[first]}->{class_names[second]}",
                        **result,
                    }
                )

    summary_rows = []
    for architecture in MODEL_NAMES:
        subset = [
            row
            for row in per_seed_rows
            if row["architecture"] == architecture
        ]
        summary_rows.append(
            {
                "architecture": architecture,
                "direction_count": len(common),
                "full_ba": float(np.mean([row["full_ba"] for row in subset])),
                "restricted_ba": float(
                    np.mean([row["restricted_ba"] for row in subset])
                ),
                "competition_loss": float(
                    np.mean([row["competition_loss"] for row in subset])
                ),
                "outside_class_rate": float(
                    np.mean([row["outside_class_rate"] for row in subset])
                ),
                "recovered_rate": float(
                    np.mean([row["recovered_rate"] for row in subset])
                ),
                "recovered_among_outside": float(
                    np.mean(
                        [row["recovered_among_outside"] for row in subset]
                    )
                ),
            }
        )

    per_seed_csv = OUTPUT_ROOT / "car_generalization_per_seed_2026-12-13.csv"
    write_csv(per_seed_csv, per_seed_rows)
    summary_csv = OUTPUT_ROOT / "car_generalization_summary_2026-12-13.csv"
    write_csv(summary_csv, summary_rows)
    stable_rows = []
    for architecture in MODEL_NAMES:
        for row in stable[architecture]:
            stable_rows.append(
                {
                    "architecture": architecture,
                    "direction": row["direction"],
                    "support": row["support"],
                    "mean_rate": row["mean_rate"],
                    "min_rate": row["min_rate"],
                    "max_rate": row["max_rate"],
                    "common": (row["first"], row["second"]) in common,
                }
            )
    stable_csv = OUTPUT_ROOT / "car_generalization_stable_directions_2026-12-13.csv"
    write_csv(stable_csv, stable_rows)

    payload = {
        "dataset": "FG3D Car",
        "seeds_per_architecture": 5,
        "selection_split": "validation",
        "evaluation_split": "official test",
        "stable_direction_counts": {
            architecture: len(rows)
            for architecture, rows in stable.items()
        },
        "common_direction_count": len(common),
        "common_directions": [
            f"{class_names[first]}->{class_names[second]}"
            for first, second in common
        ],
        "summary": summary_rows,
        "per_seed_csv": str(per_seed_csv),
        "summary_csv": str(summary_csv),
        "stable_csv": str(stable_csv),
    }
    (OUTPUT_ROOT / "car_generalization_2026-12-13.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# FG3D Car Generalization",
        "",
        "Directions were selected on Car validation across five seeds and "
        "evaluated once on the Car official test.",
        "",
        f"Common stable directions: {len(common)}",
        "",
        "| Architecture | Directions | Full BA | Restricted BA | "
        "Competition loss | Outside-class rate | Recovered rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['architecture']} | {row['direction_count']} | "
            f"{row['full_ba'] * 100:.2f}% | "
            f"{row['restricted_ba'] * 100:.2f}% | "
            f"{row['competition_loss'] * 100:.2f} pp | "
            f"{row['outside_class_rate'] * 100:.2f}% | "
            f"{row['recovered_rate'] * 100:.2f}% |"
        )
    report = OUTPUT_ROOT / "car_generalization_2026-12-13.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["report"] = str(report)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
