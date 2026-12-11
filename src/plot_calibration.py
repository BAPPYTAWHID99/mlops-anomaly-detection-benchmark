"""Plot score sensitivity to brightness/contrast perturbations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _find_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str:
    lookup = {column.casefold(): column for column in frame.columns}
    for name in names:
        if name.casefold() in lookup:
            return lookup[name.casefold()]
    raise ValueError(f"Missing required column; expected one of {', '.join(names)}")


def _dataset_label(value: str) -> str:
    key = "".join(character for character in value.casefold() if character.isalnum())
    if key == "mvtecad":
        return "MVTec AD"
    if key in {"mvtecad2", "mvtecadii"}:
        return "MVTec AD 2"
    return value


def plot_calibration(
    report_path: str | Path = "results/benchmark_report.csv",
    output_path: str | Path = "results/figure_calibration.pdf",
) -> tuple[Path, Path]:
    report_path = Path(report_path)
    if not report_path.is_file():
        raise FileNotFoundError(f"Benchmark report does not exist: {report_path}")
    frame = pd.read_csv(report_path)
    if frame.empty:
        raise ValueError(f"Benchmark report contains no rows: {report_path}")

    category_column = _find_column(frame, ("category",))
    dataset_column = _find_column(frame, ("dataset",))
    change_column = _find_column(
        frame,
        (
            "calibration_abs_percent_change",
            "Calibration_Drop_Percent",
            "calibration_drop_percent",
            "calibration_abs_score_delta",
        ),
    )
    if change_column.casefold() == "calibration_abs_score_delta":
        unit_label = "Absolute anomaly-score change (score units)"
    elif change_column.casefold() == "calibration_drop_percent":
        unit_label = "Calibration drop (%)"
    else:
        unit_label = "Absolute anomaly-score change from baseline (%)"
    plot_data = pd.DataFrame(
        {
            "dataset": frame[dataset_column].astype(str),
            "category": frame[category_column].astype(str),
            "score_change": pd.to_numeric(frame[change_column], errors="coerce"),
        }
    ).dropna(subset=["score_change"])
    if plot_data.empty:
        raise ValueError("No rows have numeric calibration stability values.")
    plot_data["dataset"] = plot_data["dataset"].map(_dataset_label)
    group_columns = ["dataset", "category"]
    if "perturbation" in frame.columns:
        plot_data["perturbation"] = frame.loc[plot_data.index, "perturbation"].fillna(
            "shift"
        ).astype(str)
        group_columns.append("perturbation")
    else:
        plot_data["perturbation"] = "shift"
    plot_data["label"] = plot_data["dataset"] + " / " + plot_data["category"]
    plot_data.loc[
        plot_data["perturbation"].ne("shift"), "label"
    ] += "\n" + plot_data.loc[
        plot_data["perturbation"].ne("shift"), "perturbation"
    ]
    grouped = (
        plot_data.groupby(["label"] + group_columns[2:], sort=True)["score_change"]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped["std"] = grouped["std"].fillna(0.0)

    positions = np.arange(len(grouped))
    width = 0.38
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(
        figsize=(max(7.0, len(grouped) * 0.62), 4.5),
        constrained_layout=True,
    )
    axis.bar(
        positions - width / 2,
        np.zeros(len(grouped)),
        width,
        label="Unperturbed baseline (0%)",
        color="#9aa0a6",
        edgecolor="black",
        linewidth=0.4,
    )
    axis.bar(
        positions + width / 2,
        grouped["mean"],
        width,
        yerr=grouped["std"],
        capsize=3,
        label="Mean absolute score change",
        color="#3b78a5",
        edgecolor="black",
        linewidth=0.4,
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(positions, grouped["label"], rotation=35, ha="right")
    axis.set_ylabel(unit_label)
    axis.set_xlabel("Dataset and category")
    axis.legend(frameon=True)
    axis.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
    axis.grid(axis="x", visible=False)
    axis.spines[["top", "right"]].set_visible(False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".pdf":
        raise ValueError("The calibration figure output path must use the .pdf extension.")
    png_path = output_path.with_suffix(".png")
    figure.savefig(output_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path, png_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/benchmark_report.csv")
    parser.add_argument("--output", default="results/figure_calibration.pdf")
    args = parser.parse_args()
    pdf_path, png_path = plot_calibration(args.input, args.output)
    print(f"Saved calibration plots: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
