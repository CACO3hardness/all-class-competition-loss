from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work" / "results" / "Chair_clean70_15_15"
OUTPUT = ROOT / "outputs"
DATASET = ROOT / "work" / "data" / "Chair_clean70_15_15" / "dataset.json"
STABLE = OUTPUT / "stable_direction_statistics_2026-11-08.json"
BOOTSTRAPS = 5000
RNG = np.random.default_rng(20261213)


def load(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.int64),
        "predictions": data["predictions"].astype(np.int64),
        "object_ids": data["object_ids"].astype(str),
    }


def align(models: list[dict[str, np.ndarray]]) -> list[dict[str, np.ndarray]]:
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
                "object_ids": np.asarray(object_ids),
            }
        )
    return aligned


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metadata = json.loads(DATASET.read_text(encoding="utf-8"))
    class_to_index = metadata["class_to_idx"]
    stable_rows = json.loads(STABLE.read_text(encoding="utf-8"))["rows"]

    architecture_models = {}
    for architecture in ("pointnet2_ssg", "dgcnn"):
        architecture_models[architecture] = align(
            [
                load(
                    RESULTS
                    / architecture
                    / f"seed_{seed}"
                    / "predictions_official_test.npz"
                )
                for seed in range(3)
            ]
        )

    reference_ids = architecture_models["pointnet2_ssg"][0]["object_ids"]
    for architecture in ("pointnet2_ssg", "dgcnn"):
        if not np.array_equal(
            reference_ids,
            architecture_models[architecture][0]["object_ids"],
        ):
            raise RuntimeError("Object ordering differs across architectures")

    labels = architecture_models["pointnet2_ssg"][0]["labels"]
    for architecture in ("pointnet2_ssg", "dgcnn"):
        for model in architecture_models[architecture]:
            if not np.array_equal(labels, model["labels"]):
                raise RuntimeError("Labels differ across aligned models")

    tests = []
    for row in stable_rows:
        first_name, second_name = row["direction"].split("->")
        first = class_to_index[first_name]
        second = class_to_index[second_name]
        models = architecture_models[row["architecture"]]
        seed_rates = []
        for model in models:
            mask = labels == first
            seed_rates.append(
                float(
                    np.mean(
                        model["predictions"][mask] == second
                    )
                )
            )
        observed = max(seed_rates)
        tests.append(
            {
                "architecture": row["architecture"],
                "direction": row["direction"],
                "first": first,
                "second": second,
                "observed_worst_rate": observed,
                "centered_observed": observed - 0.05,
                "seed_rates": seed_rates,
                "bh_pass": bool(row["official_bh_q"] <= 0.05),
                "by_pass": bool(row["official_bh_q"] * len(stable_rows) * np.sum(1 / np.arange(1, len(stable_rows) + 1)) <= 0.05),
            }
        )

    count = len(labels)
    max_statistics = np.empty(BOOTSTRAPS, dtype=float)
    bootstrap_rates = np.empty(
        (BOOTSTRAPS, len(tests)),
        dtype=float,
    )
    for replication in range(BOOTSTRAPS):
        sample = RNG.integers(0, count, count)
        sampled_labels = labels[sample]
        for index, test in enumerate(tests):
            mask = sampled_labels == test["first"]
            worst = 0.0
            for model in architecture_models[test["architecture"]]:
                if np.any(mask):
                    rate = float(
                        np.mean(
                            model["predictions"][sample][mask]
                            == test["second"]
                        )
                    )
                else:
                    rate = 0.0
                worst = max(worst, rate)
            centered = worst - test["centered_observed"]
            bootstrap_rates[replication, index] = centered
        max_statistics[replication] = float(
            np.max(bootstrap_rates[replication])
        )

    rows = []
    for index, test in enumerate(tests):
        joint_p = (
            1
            + np.sum(
                max_statistics >= test["centered_observed"]
            )
        ) / (BOOTSTRAPS + 1)
        rows.append(
            {
                "architecture": test["architecture"],
                "direction": test["direction"],
                "internal_seed_rates": ";".join(
                    f"{value:.4f}" for value in test["seed_rates"]
                ),
                "observed_worst_rate": test["observed_worst_rate"],
                "bh_pass": test["bh_pass"],
                "object_cluster_maxstat_p": float(joint_p),
                "maxstat_fwer_pass": bool(joint_p <= 0.05),
            }
        )
    csv_path = OUTPUT / "cluster_fwer_direction_tests_2026-12-13.csv"
    write_csv(csv_path, rows)
    unique_all = {
        row["direction"]
        for row in rows
        if row["maxstat_fwer_pass"]
    }
    unique_tests = sum(row["maxstat_fwer_pass"] for row in rows)
    payload = {
        "bootstrap_replicates": BOOTSTRAPS,
        "tests": len(rows),
        "method": (
            "Object-level max-statistic bootstrap. Each replicate resamples "
            "one shared object set and recomputes all 28 architecture-direction "
            "worst-seed rates, preserving dependence across tests."
        ),
        "passing_tests": int(unique_tests),
        "passing_directions": sorted(unique_all),
        "csv": str(csv_path),
    }
    (OUTPUT / "cluster_fwer_direction_tests_2026-12-13.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# Object-Level Cluster FWER Analysis",
        "",
        payload["method"],
        "",
        f"Bootstrap replicates: {BOOTSTRAPS}",
        f"Passing tests: {unique_tests}",
        f"Passing unique directions: {len(unique_all)}",
        "",
        "## Passing directions",
        "",
    ]
    lines.extend(f"- `{name}`" for name in payload["passing_directions"])
    report = OUTPUT / "cluster_fwer_direction_tests_2026-12-13.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["report"] = str(report)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
