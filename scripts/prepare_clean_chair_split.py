from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a deterministic object-level train/val/test split from the "
            "official FG3D training objects. The official test split remains "
            "untouched and is excluded from development."
        )
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    return parser.parse_args()


def allocate(count: int, fraction: float) -> int:
    if count <= 1:
        return 0
    return min(count - 1, max(1, int(round(count * fraction))))


def main() -> None:
    args = parse_args()
    if args.validation_fraction <= 0 or args.test_fraction <= 0:
        raise ValueError("Validation and test fractions must be positive.")
    if args.validation_fraction + args.test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1.")

    with (args.source_dir / "manifest.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        source_rows = list(csv.DictReader(handle))
    metadata = json.loads(
        (args.source_dir / "dataset.json").read_text(encoding="utf-8")
    )

    official_train = [
        row for row in source_rows if row["official_split"] == "train"
    ]
    official_test = [
        row for row in source_rows if row["official_split"] == "test"
    ]
    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in official_train:
        by_class[row["class_name"]].append(row)

    rng = random.Random(args.seed)
    assigned_split: dict[str, str] = {}
    for class_name in sorted(by_class):
        rows = sorted(by_class[class_name], key=lambda row: row["object_id"])
        rng.shuffle(rows)
        n_total = len(rows)
        n_test = allocate(n_total, args.test_fraction)
        n_val = allocate(n_total, args.validation_fraction)
        while n_total - n_test - n_val < 1 and (n_test > 1 or n_val > 1):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        for index, row in enumerate(rows):
            if index < n_test:
                assigned_split[row["object_id"]] = "test"
            elif index < n_test + n_val:
                assigned_split[row["object_id"]] = "val"
            else:
                assigned_split[row["object_id"]] = "train"

    output_rows: list[dict[str, str]] = []
    for row in source_rows:
        output = dict(row)
        output["cloud_rel"] = str(
            (args.source_dir / row["cloud_rel"]).resolve()
        )
        if row["official_split"] == "train":
            output["split"] = assigned_split[row["object_id"]]
        else:
            output["split"] = "official_test"
        output_rows.append(output)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(source_rows[0])
    with (args.output_dir / "manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    split_counts = Counter(
        row["split"]
        for row in output_rows
        if row["official_split"] == "train"
    )
    class_split_counts = {
        split: Counter(
            row["class_name"]
            for row in output_rows
            if row["official_split"] == "train" and row["split"] == split
        )
        for split in ("train", "val", "test")
    }
    output_metadata = dict(metadata)
    output_metadata.update(
        {
            "split_protocol": "deterministic stratified object-level 70/15/15",
            "split_seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "test_fraction": args.test_fraction,
            "num_train": split_counts["train"],
            "num_val": split_counts["val"],
            "num_test": split_counts["test"],
            "num_official_test": len(official_test),
            "split_source": {
                "development_pool": "official train objects only",
                "official_test": "untouched external confirmation only",
            },
        }
    )
    (args.output_dir / "dataset.json").write_text(
        json.dumps(output_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report = {
        "source_dir": str(args.source_dir),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "fractions": {
            "train": 1.0 - args.validation_fraction - args.test_fraction,
            "val": args.validation_fraction,
            "test": args.test_fraction,
        },
        "counts": dict(split_counts),
        "official_test": len(official_test),
        "class_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in class_split_counts.items()
        },
        "minimum_target_class_counts": {
            name: {
                split: class_split_counts[split].get(name, 0)
                for split in ("train", "val", "test")
            }
            for name in ("armchair", "ball", "easy", "high", "morris")
        },
    }
    (args.output_dir / "split_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
