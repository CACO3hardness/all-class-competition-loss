from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "work" / "results" / "Chair_clean70_15_15"
OUTPUT_ROOT = ROOT / "outputs"
CROSS_ARCH_SUMMARY = OUTPUT_ROOT / "cross_architecture_diagnosis_2026-11-08.json"
RNG = np.random.default_rng(20261108)
BOOTSTRAP_REPLICATES = 5000


def load_predictions(
    architecture: str,
    seed: int,
    official_test: bool,
) -> tuple[np.ndarray, np.ndarray]:
    filename = (
        "predictions_official_test.npz"
        if official_test
        else "predictions_test.npz"
    )
    data = np.load(
        RESULTS_ROOT / architecture / f"seed_{seed}" / filename,
        allow_pickle=True,
    )
    return data["labels"].astype(np.int64), data["predictions"].astype(np.int64)


def bootstrap_rate_ci(
    seed_events: np.ndarray,
) -> tuple[float, float]:
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    support = seed_events.shape[1]
    for index in range(BOOTSTRAP_REPLICATES):
        object_indices = RNG.integers(0, support, support)
        samples[index] = float(
            np.mean(seed_events[:, object_indices])
        )
    return (
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    )


def bh_adjust(pvalues: list[float]) -> list[float]:
    values = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 1.0
    count = len(values)
    for rank_index in range(count - 1, -1, -1):
        index = int(order[rank_index])
        rank = rank_index + 1
        running = min(running, values[index] * count / rank)
        adjusted[index] = running
    return adjusted.tolist()


def main() -> None:
    summary = json.loads(CROSS_ARCH_SUMMARY.read_text(encoding="utf-8"))
    directions = [
        (first, second)
        for first, second in summary["common_stable_directions"]
    ]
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
    internal = {
        architecture: [
            load_predictions(architecture, seed, official_test=False)
            for seed in range(3)
        ]
        for architecture in ("pointnet2_ssg", "dgcnn")
    }
    external = {
        architecture: [
            load_predictions(architecture, seed, official_test=True)
            for seed in range(3)
        ]
        for architecture in ("pointnet2_ssg", "dgcnn")
    }

    rows = []
    for architecture in ("pointnet2_ssg", "dgcnn"):
        for first_name, second_name in directions:
            first = int(class_to_index[first_name])
            second = int(class_to_index[second_name])
            internal_rates = []
            internal_support = 0
            internal_events = []
            for labels, predictions in internal[architecture]:
                mask = labels == first
                internal_support = int(mask.sum())
                internal_events.append(
                    predictions[mask] == second
                )
                internal_rates.append(
                    float(np.mean(predictions[mask] == second))
                )
            external_rates = []
            external_counts = []
            external_support = 0
            external_events = []
            for labels, predictions in external[architecture]:
                mask = labels == first
                external_support = int(mask.sum())
                count = int(np.sum(predictions[mask] == second))
                external_events.append(
                    predictions[mask] == second
                )
                external_counts.append(count)
                external_rates.append(count / external_support)
            worst_count = min(external_counts)
            pvalue = float(
                binomtest(
                    worst_count,
                    external_support,
                    p=0.05,
                    alternative="greater",
                ).pvalue
            )
            internal_ci = bootstrap_rate_ci(
                np.stack(internal_events, axis=0),
            )
            external_ci = bootstrap_rate_ci(
                np.stack(external_events, axis=0),
            )
            rows.append(
                {
                    "architecture": architecture,
                    "direction": f"{first_name}->{second_name}",
                    "internal_support": internal_support,
                    "internal_mean_rate": float(np.mean(internal_rates)),
                    "internal_min_rate": float(np.min(internal_rates)),
                    "internal_max_rate": float(np.max(internal_rates)),
                    "internal_ci95_low": internal_ci[0],
                    "internal_ci95_high": internal_ci[1],
                    "official_support": external_support,
                    "official_mean_rate": float(np.mean(external_rates)),
                    "official_min_rate": float(np.min(external_rates)),
                    "official_max_rate": float(np.max(external_rates)),
                    "official_ci95_low": external_ci[0],
                    "official_ci95_high": external_ci[1],
                    "official_worst_seed_p": pvalue,
                }
            )

    adjusted = bh_adjust(
        [float(row["official_worst_seed_p"]) for row in rows]
    )
    for row, qvalue in zip(rows, adjusted):
        row["official_bh_q"] = qvalue
        row["official_confirmed"] = bool(
            qvalue < 0.05
            and row["official_mean_rate"] >= 0.05
        )

    output_csv = OUTPUT_ROOT / "stable_direction_statistics_2026-11-08.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 14 个共同稳定方向的区间与外部确认",
        "",
        "日期：2026-11-08",
        "",
        "## 方法",
        "",
        "- 稳定方向由 clean internal test 的跨 seed、跨架构规则冻结。",
        "- internal 95% CI 使用对象级参数 bootstrap，并保留三个 seed。",
        "- 官方 test 只用于冻结方向的外部确认和多重检验校正。",
        "- 二项检验使用三个 seed 中最保守的 seed，零假设为混淆率不超过 5%。",
        "- BH-FDR 对 28 个 architecture-direction 检验统一校正。",
        "",
        "## 结果",
        "",
        "| 架构 | 方向 | Internal mean [95% CI] | Official mean [95% CI] | "
        "min seed | BH q | confirmed |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['architecture']} | `{row['direction']}` | "
            f"{row['internal_mean_rate'] * 100:.2f}% "
            f"[{row['internal_ci95_low'] * 100:.2f}, "
            f"{row['internal_ci95_high'] * 100:.2f}] | "
            f"{row['official_mean_rate'] * 100:.2f}% "
            f"[{row['official_ci95_low'] * 100:.2f}, "
            f"{row['official_ci95_high'] * 100:.2f}] | "
            f"{row['official_min_rate'] * 100:.2f}% | "
            f"{row['official_bh_q']:.3g} | "
            f"{'yes' if row['official_confirmed'] else 'no'} |"
        )
    confirmed = [row for row in rows if row["official_confirmed"]]
    lines.extend(
        [
            "",
            "## 汇总",
            "",
            f"- 28 个架构方向检验中，BH-FDR 后外部确认：{len(confirmed)} 个。",
            f"- 外部确认的 unique 类对数量："
            f"{len({row['direction'] for row in confirmed})}。",
            "",
            "完整数值见 CSV。对于未通过外部确认的方向，论文应保留为"
            "internal-stable but externally weaker，不能强行宣称普遍成立。",
            "",
            "## 注意",
            "",
            "该检验是条件性外部确认：方向及其阈值已经由内部数据冻结，"
            "因此适合检验稳定性，不等价于完全独立的方向发现。",
            "",
        ]
    )
    report = OUTPUT_ROOT / "stable_direction_statistics_2026-11-08.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "rows": rows,
        "confirmed_count": len(confirmed),
        "confirmed_unique_directions": len(
            {row["direction"] for row in confirmed}
        ),
        "csv": str(output_csv),
        "report": str(report),
    }
    (OUTPUT_ROOT / "stable_direction_statistics_2026-11-08.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
