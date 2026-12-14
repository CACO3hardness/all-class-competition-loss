from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "figures_revision_2026-12-13"
SOURCE_ROOT = OUTPUT_ROOT / "source_data"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "DejaVu Sans",
            "sans-serif",
        ],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

COLORS = {
    "pointnet": "#4E79A7",
    "dgcnn": "#F28E2B",
    "confirmed": "#2A9D8F",
    "neutral": "#A8A8A8",
    "dark": "#273043",
    "light": "#DCE6F2",
    "warm_light": "#F7E1C6",
    "gap": "#B07A38",
    "internal": "#4E79A7",
    "external": "#E15759",
}

PERCENT = FuncFormatter(lambda value, _position: f"{value:.0f}%")


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.15,
        1.12,
        label,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_figure(
    figure: plt.Figure,
    stem: str,
    *,
    multipanel: bool,
) -> None:
    base = OUTPUT_ROOT / stem
    figure.canvas.draw()
    figure.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    figure.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure1_workflow() -> None:
    figure, axis = plt.subplots(figsize=(6.6, 2.85))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    stages = [
        (
            0.04,
            "Frozen evaluation",
            "7,786 train\n1,669 validation\n1,669 internal test",
            COLORS["light"],
        ),
        (
            0.28,
            "Stable directions",
            "3 seeds\n2 architectures\n14 shared directions",
            COLORS["light"],
        ),
        (
            0.52,
            "Restricted vs\nfull decision",
            "pair BA under\n2 vs 33 classes",
            COLORS["warm_light"],
        ),
        (
            0.76,
            "Held-out\nconfirmation",
            "7 pass BH FDR\n4 survive BY",
            COLORS["confirmed"],
        ),
    ]
    for x, title, body, color in stages:
        box = FancyBboxPatch(
            (x, 0.45),
            0.19,
            0.34,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            linewidth=0.8,
            edgecolor=COLORS["dark"],
            facecolor=color,
            alpha=0.95,
        )
        axis.add_patch(box)
        axis.text(
            x + 0.095,
            0.70,
            title,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="white" if color == COLORS["confirmed"] else COLORS["dark"],
        )
        axis.text(
            x + 0.095,
            0.54,
            body,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if color == COLORS["confirmed"] else COLORS["dark"],
        )
    for x in (0.235, 0.475, 0.715):
        arrow = FancyArrowPatch(
            (x, 0.62),
            (x + 0.035, 0.62),
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color=COLORS["dark"],
        )
        axis.add_patch(arrow)
    axis.add_patch(
        FancyBboxPatch(
            (0.14, 0.12),
            0.72,
            0.20,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            linewidth=0.9,
            edgecolor=COLORS["gap"],
            facecolor="#FAF5EC",
        )
    )
    axis.text(
        0.50,
        0.25,
        "Matched-cost control: ordinary seed aggregation vs. random conditional head",
        ha="center",
        va="center",
        fontsize=8,
        color=COLORS["dark"],
    )
    axis.text(
        0.50,
        0.17,
        "Target: quantify decisions lost\nwhen outside classes compete",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=COLORS["gap"],
    )
    save_figure(figure, "figure1_diagnostic_workflow", multipanel=False)


def load_stable_rows() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "stable_direction_statistics_2026-11-08.json"
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def figure2_confusion() -> None:
    rows = load_stable_rows()
    directions = sorted({row["direction"] for row in rows})
    data = {}
    for direction in directions:
        pn = next(
            row
            for row in rows
            if row["architecture"] == "pointnet2_ssg"
            and row["direction"] == direction
        )
        dg = next(
            row
            for row in rows
            if row["architecture"] == "dgcnn"
            and row["direction"] == direction
        )
        data[direction] = {
            "pn_internal": pn["internal_mean_rate"] * 100,
            "dg_internal": dg["internal_mean_rate"] * 100,
            "pn_internal_min": pn["internal_min_rate"] * 100,
            "pn_internal_max": pn["internal_max_rate"] * 100,
            "dg_internal_min": dg["internal_min_rate"] * 100,
            "dg_internal_max": dg["internal_max_rate"] * 100,
            "pn_external": pn["official_mean_rate"] * 100,
            "dg_external": dg["official_mean_rate"] * 100,
            "pn_external_min": pn["official_min_rate"] * 100,
            "pn_external_max": pn["official_max_rate"] * 100,
            "dg_external_min": dg["official_min_rate"] * 100,
            "dg_external_max": dg["official_max_rate"] * 100,
            "confirmed": pn["official_confirmed"]
            or dg["official_confirmed"],
        }

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(6.6, 3.35),
    )
    figure.subplots_adjust(
        left=0.13,
        right=0.98,
        bottom=0.30,
        top=0.94,
        wspace=0.40,
    )
    axis = axes[0]
    for direction in directions:
        values = data[direction]
        marker = "o" if values["confirmed"] else "o"
        face = (
            COLORS["confirmed"]
            if values["confirmed"]
            else "white"
        )
        axis.scatter(
            values["pn_internal"],
            values["dg_internal"],
            s=28,
            marker=marker,
            facecolor=face,
            edgecolor=COLORS["confirmed"] if values["confirmed"] else COLORS["neutral"],
            linewidth=0.8,
            zorder=3,
        )
        axis.errorbar(
            values["pn_internal"],
            values["dg_internal"],
            xerr=[
                [values["pn_internal"] - values["pn_internal_min"]],
                [values["pn_internal_max"] - values["pn_internal"]],
            ],
            yerr=[
                [values["dg_internal"] - values["dg_internal_min"]],
                [values["dg_internal_max"] - values["dg_internal"]],
            ],
            fmt="none",
            ecolor=COLORS["neutral"],
            elinewidth=0.5,
            capsize=1.5,
            zorder=2,
        )
    maximum = 45
    axis.plot(
        [0, maximum],
        [0, maximum],
        color=COLORS["neutral"],
        linestyle="--",
        linewidth=0.65,
        zorder=1,
    )
    axis.set_xlim(0, maximum)
    axis.set_ylim(0, maximum)
    axis.set_aspect("equal")
    axis.set_xlabel("PointNet++ internal confusion rate")
    axis.set_ylabel("DGCNN internal confusion rate")
    axis.yaxis.set_major_formatter(PERCENT)
    axis.xaxis.set_major_formatter(PERCENT)
    axis.text(
        0.04,
        0.96,
        "rho = 0.745\nTop-20 overlap 15/20",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=COLORS["dark"],
    )
    axis.scatter(
        [],
        [],
        s=24,
        facecolor="white",
        edgecolor=COLORS["neutral"],
        linewidth=0.8,
        label="Direction",
    )
    axis.scatter(
        [],
        [],
        s=24,
        facecolor=COLORS["confirmed"],
        edgecolor=COLORS["confirmed"],
        linewidth=0.8,
        label="Held-out FDR",
    )
    axis.legend(loc="lower right")
    panel_label(axis, "a")

    axis = axes[1]
    confirmed = [
        direction
        for direction in directions
        if data[direction]["confirmed"]
    ]
    confirmed.sort(
        key=lambda direction: (
            data[direction]["pn_external"]
            + data[direction]["dg_external"]
        )
    )
    y = np.arange(len(confirmed))
    height = 0.34
    axis.barh(
        y + height / 2,
        [data[d]["pn_external"] for d in confirmed],
        height,
        color=COLORS["pointnet"],
        label="PointNet++",
        xerr=[
            [
                data[d]["pn_external"] - data[d]["pn_external_min"]
                for d in confirmed
            ],
            [
                data[d]["pn_external_max"] - data[d]["pn_external"]
                for d in confirmed
            ],
        ],
        capsize=1.5,
        error_kw={"elinewidth": 0.6, "ecolor": COLORS["dark"]},
    )
    axis.barh(
        y - height / 2,
        [data[d]["dg_external"] for d in confirmed],
        height,
        color=COLORS["dgcnn"],
        label="DGCNN",
        xerr=[
            [
                data[d]["dg_external"] - data[d]["dg_external_min"]
                for d in confirmed
            ],
            [
                data[d]["dg_external_max"] - data[d]["dg_external"]
                for d in confirmed
            ],
        ],
        capsize=1.5,
        error_kw={"elinewidth": 0.6, "ecolor": COLORS["dark"]},
    )
    axis.set_yticks(
        y,
        [
            direction.replace("->", " to ").replace("_", " ")
            for direction in confirmed
        ],
    )
    axis.set_xlabel("Held-out confusion rate")
    axis.xaxis.set_major_formatter(PERCENT)
    axis.set_xlim(0, 46)
    axis.legend(loc="lower right")
    panel_label(axis, "b")

    source_rows = []
    for direction in directions:
        source_rows.append({"direction": direction, **data[direction]})
    write_csv(SOURCE_ROOT / "figure2_source.csv", source_rows)
    save_figure(figure, "figure2_stable_confusion", multipanel=True)


def load_probe_summary() -> dict[str, dict[str, float]]:
    output = {}
    internal_path = ROOT / "outputs" / "clean_probe_vs_network_2026-11-08.csv"
    with internal_path.open(newline="", encoding="utf-8") as handle:
        internal = list(csv.DictReader(handle))
    for architecture in ("pointnet2_ssg", "dgcnn"):
        output[f"{architecture}_internal"] = {
            "margin_auc": np.mean(
                [float(row[f"{architecture}_network_margin_auc"]) for row in internal]
            ),
            "margin_auc_sd": np.std(
                [float(row[f"{architecture}_network_margin_auc"]) for row in internal],
                ddof=1,
            ),
            "exact_ba": np.mean(
                [
                    float(row[f"{architecture}_exact_balanced_accuracy"])
                    for row in internal
                ]
            ),
            "exact_ba_sd": np.std(
                [
                    float(row[f"{architecture}_exact_balanced_accuracy"])
                    for row in internal
                ],
                ddof=1,
            ),
            "pair_sub": np.mean(
                [float(row[f"{architecture}_pair_substitution"]) for row in internal]
            ),
            "pair_sub_sd": np.std(
                [float(row[f"{architecture}_pair_substitution"]) for row in internal],
                ddof=1,
            ),
            "third_class": np.mean(
                [float(row[f"{architecture}_third_class_rate"]) for row in internal]
            ),
            "third_class_sd": np.std(
                [float(row[f"{architecture}_third_class_rate"]) for row in internal],
                ddof=1,
            ),
        }
    official_path = ROOT / "outputs" / "official_test_probe_metrics_2026-11-08.csv"
    with official_path.open(newline="", encoding="utf-8") as handle:
        official = list(csv.DictReader(handle))
    for architecture in ("pointnet2_ssg", "dgcnn"):
        rows = [row for row in official if row["architecture"] == architecture]
        output[f"{architecture}_external"] = {
            "margin_auc": np.mean(
                [float(row["network_margin_auc"]) for row in rows]
            ),
            "margin_auc_sd": np.std(
                [float(row["network_margin_auc"]) for row in rows],
                ddof=1,
            ),
            "exact_ba": np.mean(
                [
                    float(row["network_exact_balanced_accuracy"])
                    for row in rows
                ]
            ),
            "exact_ba_sd": np.std(
                [
                    float(row["network_exact_balanced_accuracy"])
                    for row in rows
                ],
                ddof=1,
            ),
            "pair_sub": np.mean(
                [float(row["pair_substitution"]) for row in rows]
            ),
            "pair_sub_sd": np.std(
                [float(row["pair_substitution"]) for row in rows],
                ddof=1,
            ),
            "third_class": np.mean(
                [float(row["third_class_rate"]) for row in rows]
            ),
            "third_class_sd": np.std(
                [float(row["third_class_rate"]) for row in rows],
                ddof=1,
            ),
        }
    return output


def figure3_gap() -> None:
    summary = load_probe_summary()
    order = [
        ("pointnet2_ssg_internal", "PN++\nInternal"),
        ("dgcnn_internal", "DGCNN\nInternal"),
        ("pointnet2_ssg_external", "PN++\nHeld-out"),
        ("dgcnn_external", "DGCNN\nHeld-out"),
    ]
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(6.6, 3.35),
    )
    figure.subplots_adjust(
        left=0.11,
        right=0.98,
        bottom=0.34,
        top=0.94,
        wspace=0.30,
    )
    axis = axes[0]
    x = np.arange(len(order))
    width = 0.34
    axis.bar(
        x - width / 2,
        [summary[key]["margin_auc"] for key, _ in order],
        width,
        color=COLORS["gap"],
        label="Margin AUC",
        yerr=[summary[key]["margin_auc_sd"] for key, _ in order],
        capsize=2,
        error_kw={"elinewidth": 0.6, "ecolor": COLORS["dark"]},
    )
    axis.bar(
        x + width / 2,
        [summary[key]["exact_ba"] for key, _ in order],
        width,
        color=COLORS["neutral"],
        label="Exact pair BA",
        yerr=[summary[key]["exact_ba_sd"] for key, _ in order],
        capsize=2,
        error_kw={"elinewidth": 0.6, "ecolor": COLORS["dark"]},
    )
    for index, (key, _) in enumerate(order):
        gap = (
            summary[key]["margin_auc"] - summary[key]["exact_ba"]
        ) * 100
        axis.text(
            index,
            max(
                summary[key]["margin_auc"] + summary[key]["margin_auc_sd"],
                summary[key]["exact_ba"] + summary[key]["exact_ba_sd"],
            )
            + 0.025,
            f"Gap\n{gap:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8,
            color=COLORS["gap"],
            fontweight="bold",
        )
    axis.set_xticks(x, [label for _, label in order])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Score")
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
    )
    panel_label(axis, "a")

    axis = axes[1]
    axis.bar(
        x - width / 2,
        [summary[key]["pair_sub"] * 100 for key, _ in order],
        width,
        color=COLORS["pointnet"],
        label="Pair substitution",
        yerr=[
            summary[key]["pair_sub_sd"] * 100
            for key, _ in order
        ],
        capsize=2,
        error_kw={"elinewidth": 0.6, "ecolor": COLORS["dark"]},
    )
    axis.bar(
        x + width / 2,
        [summary[key]["third_class"] * 100 for key, _ in order],
        width,
        color=COLORS["dgcnn"],
        label="Third-class prediction",
        yerr=[
            summary[key]["third_class_sd"] * 100
            for key, _ in order
        ],
        capsize=2,
        error_kw={"elinewidth": 0.6, "ecolor": COLORS["dark"]},
    )
    axis.set_xticks(x, [label for _, label in order])
    axis.set_ylabel("Pair-object predictions")
    axis.yaxis.set_major_formatter(PERCENT)
    axis.set_ylim(0, 24)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
    )
    panel_label(axis, "b")

    source_rows = []
    for key, label in order:
        source_rows.append(
            {
                "combination": key,
                "display_label": label.replace("\n", " "),
                **summary[key],
            }
        )
    write_csv(SOURCE_ROOT / "figure3_source.csv", source_rows)
    save_figure(figure, "figure3_separability_utilization_gap", multipanel=True)


def load_intervention() -> dict[str, object]:
    path = ROOT / "outputs" / "clean_intervention_comparison_2026-11-08.json"
    return json.loads(path.read_text(encoding="utf-8"))


def figure4_matched_cost() -> None:
    data = load_intervention()
    rows = data["rows"]
    method_map = {
        "ordinary6": "Ordinary 6",
        "conditional3": "Conditional 3",
        "hetero6_ord0_2_cond": "Mixed 6",
    }
    split_map = {
        "internal_test": "Internal",
        "official_test": "Held-out",
    }
    values = {
        (row["method"], row["split"]): row["oa"] * 100
        for row in rows
        if row["method"] in method_map
    }
    methods = ["ordinary6", "conditional3", "hetero6_ord0_2_cond"]
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(6.6, 3.4),
    )
    figure.subplots_adjust(
        left=0.17,
        right=0.98,
        bottom=0.29,
        top=0.93,
        wspace=0.38,
    )
    axis = axes[0]
    y = np.arange(len(methods))
    for offset, split, color, marker in (
        (-0.10, "internal_test", COLORS["internal"], "o"),
        (0.10, "official_test", COLORS["external"], "s"),
    ):
        axis.scatter(
            [values[(method, split)] for method in methods],
            y + offset,
            s=34,
            color=color,
            marker=marker,
            label=split_map[split],
            zorder=3,
        )
    axis.set_yticks(y, [method_map[method] for method in methods])
    axis.set_xlim(78.0, 80.9)
    axis.set_xlabel("Overall accuracy")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}%"))
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
    )
    axis.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    axis.set_axisbelow(True)
    panel_label(axis, "a")

    axis = axes[1]
    internal_ord = values[("ordinary6", "internal_test")]
    external_ord = values[("ordinary6", "official_test")]
    internal_combos = data["seed_combinations"]["internal_test"]
    external_combos = {
        row["ordinary_seeds"]: row
        for row in data["seed_combinations"]["official_test"]
    }
    xs = []
    ys = []
    for row in internal_combos:
        key = row["ordinary_seeds"]
        ys.append((row["oa"] * 100) - internal_ord)
        xs.append(
            external_combos[key]["oa"] * 100 - external_ord
        )
    axis.axhline(0, color=COLORS["neutral"], linewidth=0.7)
    axis.axvline(0, color=COLORS["neutral"], linewidth=0.7)
    axis.scatter(
        xs,
        ys,
        s=24,
        facecolor=COLORS["confirmed"],
        edgecolor="white",
        linewidth=0.5,
        alpha=0.9,
        zorder=3,
    )
    axis.set_xlabel("Held-out OA change vs. Ordinary 6")
    axis.set_ylabel("Internal OA change vs. Ordinary 6")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.2f}"))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.2f}"))
    axis.set_title("20 ordinary-seed subsets", loc="left")
    panel_label(axis, "b")

    source_rows = [
        {
            "ordinary_seeds": row["ordinary_seeds"],
            "internal_delta_oa_pp": ys[index],
            "external_delta_oa_pp": xs[index],
        }
        for index, row in enumerate(internal_combos)
    ]
    with (SOURCE_ROOT / "figure4_subset_source.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    with (SOURCE_ROOT / "figure4_summary_source.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "split", "oa_percent"])
        for (method, split), value in values.items():
            writer.writerow([method_map[method], split_map[split], value])
    save_figure(figure, "figure4_matched_cost", multipanel=True)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    figure1_workflow()
    figure2_confusion()
    figure3_gap()
    figure4_matched_cost()
    print(
        json.dumps(
            {
                "figures": [
                    str(OUTPUT_ROOT / "figure1_diagnostic_workflow.pdf"),
                    str(OUTPUT_ROOT / "figure2_stable_confusion.pdf"),
                    str(OUTPUT_ROOT / "figure3_separability_utilization_gap.pdf"),
                    str(OUTPUT_ROOT / "figure4_matched_cost.pdf"),
                ],
                "source_data": str(SOURCE_ROOT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
