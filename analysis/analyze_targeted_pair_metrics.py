from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work" / "results" / "Chair_clean70_15_15"
CONTROL = RESULTS / "clean_controls"
OUTPUT = ROOT / "outputs"
COMPETITION = OUTPUT / "competition_revision_summary_2026-12-13.json"
FILES = {
    "internal_test": "predictions_test.npz",
    "official_test": "predictions_official_test.npz",
}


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


def pair_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    first: int,
    second: int,
) -> dict[str, float]:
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
    true_outranks_sibling = np.where(
        y == first,
        z[:, first] > z[:, second],
        z[:, second] > z[:, first],
    )
    recovered = outside & true_outranks_sibling

    def balanced(values: np.ndarray) -> float:
        return float(
            0.5
            * (
                np.mean(values[y == first])
                + np.mean(values[y == second])
            )
        )

    full_ba = balanced(full_correct)
    restricted_ba = balanced(restricted_correct)
    outside_rate = balanced(outside)
    recovered_rate = balanced(recovered)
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
            ROOT
            / "work"
            / "data"
            / "Chair_clean70_15_15"
            / "dataset.json"
        ).read_text(encoding="utf-8")
    )
    class_to_index = metadata["class_to_idx"]
    pair_names = json.loads(
        COMPETITION.read_text(encoding="utf-8")
    )["selected_pairs"]
    pairs = [
        (
            class_to_index[name.split("-")[0]],
            class_to_index[name.split("-")[1]],
            name,
        )
        for name in pair_names
    ]

    rows = []
    for split, filename in FILES.items():
        ordinary = [
            load(
                (
                    RESULTS / "pointnet2_ssg" / f"seed_{seed}" / filename
                    if seed < 3
                    else CONTROL
                    / "ordinary_extra"
                    / f"seed_{seed}"
                    / filename
                )
            )
            for seed in range(6)
        ]
        targeted = [
            load(
                CONTROL
                / "conditional_targeted_directions"
                / f"seed_{seed}"
                / filename
            )
            for seed in range(3)
        ]
        aligned = align(ordinary + targeted)
        ordinary_aligned = aligned[:6]
        targeted_aligned = aligned[6:]
        labels = ordinary_aligned[0]["labels"]
        methods = {
            "ordinary6": ordinary_aligned,
            "targeted3": targeted_aligned,
            "mixed6": ordinary_aligned[:3] + targeted_aligned,
        }
        for method, models in methods.items():
            scores = np.mean(
                [softmax(model["logits"]) for model in models],
                axis=0,
            )
            for first, second, pair_name in pairs:
                rows.append(
                    {
                        "split": split,
                        "method": method,
                        "pair": pair_name,
                        **pair_metrics(labels, scores, first, second),
                    }
                )

    csv_path = OUTPUT / "targeted_pair_metrics_2026-12-14.csv"
    write_csv(csv_path, rows)
    summary = []
    for split in FILES:
        for method in ("ordinary6", "targeted3", "mixed6"):
            subset = [
                row
                for row in rows
                if row["split"] == split and row["method"] == method
            ]
            summary.append(
                {
                    "split": split,
                    "method": method,
                    "full_ba": float(
                        np.mean([row["full_ba"] for row in subset])
                    ),
                    "restricted_ba": float(
                        np.mean([row["restricted_ba"] for row in subset])
                    ),
                    "competition_loss": float(
                        np.mean(
                            [row["competition_loss"] for row in subset]
                        )
                    ),
                    "outside_class_rate": float(
                        np.mean(
                            [row["outside_class_rate"] for row in subset]
                        )
                    ),
                }
            )
    summary_path = OUTPUT / "targeted_pair_metrics_summary_2026-12-14.csv"
    write_csv(summary_path, summary)
    payload = {
        "csv": str(csv_path),
        "summary_csv": str(summary_path),
        "summary": summary,
    }
    (OUTPUT / "targeted_pair_metrics_2026-12-14.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
