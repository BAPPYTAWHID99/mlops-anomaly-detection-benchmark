"""Plot AUROC versus inference latency from the benchmark report."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _column(frame: pd.DataFrame, candidates: tuple[str, ...], metric: str) -> str:
    columns = {column.casefold(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.casefold() in columns:
            return columns[candidate.casefold()]
    raise ValueError(
        f"Could not find a {metric} column. Expected one of: {', '.join(candidates)}"
    )


def _dataset_label(value: str) -> str:
    key = "".join(character for character in value.casefold() if character.isalnum())
    if key == "mvtecad":
        return "MVTec AD"
    if key in {"mvtecad2", "mvtecadii"}:
        return "MVTec AD 2"
    return value


def plot_tradeoff(
    report_path: str | Path = "results/benchmark_report.csv",
    output_stem: str | Path = "results/figure_tradeoff",
) -> tuple[Path, Path]:
    report_path = Path(report_path)
    if not report_path.is_file():
        raise FileNotFoundError(f"Benchmark report does not exist: {report_path}")
    frame = pd.read_csv(report_path)
    if frame.empty:
        raise ValueError(f"Benchmark report contains no rows: {report_path}")

    latency_column = _column(
        frame,
        ("inference_latency_ms_mean", "Latency_ms", "latency_ms", "latency_mean_ms"),
        "inference latency",
    )
    auroc_column = _column(frame, ("image_auroc", "AUROC"), "image AUROC")
    category_column = _column(frame, ("category",), "category")
    dataset_column = _column(frame, ("dataset",), "dataset")
    plot_data = frame.copy()
    plot_data["_latency_ms"] = pd.to_numeric(plot_data[latency_column], errors="coerce")
    plot_data["_auroc"] = pd.to_numeric(plot_data[auroc_column], errors="coerce")
    plot_data["_category"] = plot_data[category_column].astype(str)
    plot_data["_dataset"] = plot_data[dataset_column].astype(str).map(_dataset_label)
    plot_data = plot_data.dropna(subset=["_latency_ms", "_auroc"])
    if plot_data.empty:
        raise ValueError("No rows have numeric latency and AUROC values.")

    dataset_order = [
        value
        for value in ("MVTec AD", "MVTec AD 2")
        if value in set(plot_data["_dataset"])
    ]
    markers = {"MVTec AD": "o", "MVTec AD 2": "s"}
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    figure, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    sns.scatterplot(
        data=plot_data,
        x="_latency_ms",
        y="_auroc",
        hue="_dataset",
        style="_dataset",
        hue_order=dataset_order,
        style_order=dataset_order,
        markers=markers,
        palette="colorblind",
        s=85,
        edgecolor="black",
        linewidth=0.45,
        ax=axis,
    )
    for _, row in plot_data.iterrows():
        axis.annotate(
            row["_category"],
            (row["_latency_ms"], row["_auroc"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7,
        )
    axis.set_xlabel("Mean inference latency (ms)")
    axis.set_ylabel("Image-level AUROC")
    axis.set_ylim(0.0, 1.04)
    axis.legend(title="Dataset", frameon=True)
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    sns.despine(ax=axis)

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return pdf_path, png_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/benchmark_report.csv")
    parser.add_argument("--output-stem", default="results/figure_tradeoff")
    args = parser.parse_args()
    pdf_path, png_path = plot_tradeoff(args.input, args.output_stem)
    print(f"Saved trade-off plots: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
