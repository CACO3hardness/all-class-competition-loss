from __future__ import annotations

import argparse
from pathlib import Path

from diagnostic.data import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract, index, and sample one FG3D category."
    )
    parser.add_argument(
        "category",
        choices=("Airplane", "Chair", "Car"),
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "fg3d"
        / "downloads",
    )
    parser.add_argument("--extract-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()

    data_root = Path(__file__).resolve().parents[1] / "data" / "fg3d"
    extract_dir = args.extract_dir or data_root / f"{args.category}_off"
    output_dir = (
        args.output_dir or data_root / f"{args.category}_{args.num_points}"
    )
    manifest = prepare_dataset(
        download_dir=args.download_dir,
        extract_dir=extract_dir,
        output_dir=output_dir,
        num_points=args.num_points,
        val_fraction=args.val_fraction,
        category=args.category,
    )
    print(f"Prepared manifest: {manifest}")


if __name__ == "__main__":
    main()
