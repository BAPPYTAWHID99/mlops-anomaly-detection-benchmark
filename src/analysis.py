"""Summarize benchmark CSVs and write paper-ready LaTeX tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TABLE_METRICS = (
    "image_auroc",
    "pixel_auroc",
    "pro_auc",
    "inference_latency_ms_mean",
    "inference_latency_ms_p50",
    "inference_latency_ms_p95",
    "baseline_rss_mb",
    "peak_rss_mb",
)


def generate_tables(
    report_path: str | Path = "results/benchmark_report.csv",
    output_path: str | Path = "results/tables.tex",
) -> Path:
    report_path = Path(report_path)
    if not report_path.is_file():
        raise FileNotFoundError(f"Benchmark report does not exist: {report_path}")
    report = pd.read_csv(report_path)
    if report.empty:
        raise ValueError(f"Benchmark report contains no rows: {report_path}")
    if "dataset" not in report.columns:
        raise ValueError("Benchmark report must contain a 'dataset' column.")

    metrics = [column for column in TABLE_METRICS if column in report.columns]
    metrics.append("calibration_abs_percent_change")
    metrics = [column for column in metrics if column in report.columns]
    if not metrics:
        raise ValueError("Benchmark report contains no recognized metric columns.")
    for column in metrics:
        report[column] = pd.to_numeric(report[column], errors="coerce")

    grouped = report.groupby("dataset", dropna=False)[metrics]
    means = grouped.mean()
    standard_deviations = grouped.std(ddof=1).fillna(0.0)

    quality_resource_metrics = [column for column in metrics if column != "calibration_abs_percent_change"]
    table_one = pd.DataFrame(index=means.index)
    for metric in quality_resource_metrics:
        table_one[f"{metric} (mean)"] = means[metric]
        table_one[f"{metric} (std)"] = standard_deviations[metric]
    table_two = pd.DataFrame(
        {
            "Mean absolute score change (%)": means["calibration_abs_percent_change"],
            "Standard deviation (%)": standard_deviations[
                "calibration_abs_percent_change"
            ],
        }
    ) if "calibration_abs_percent_change" in means else pd.DataFrame(index=means.index)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as destination:
        destination.write(
            table_one.to_latex(
                caption="Predictive quality and deployment resource metrics "
                "(mean and standard deviation across categories).",
                label="tab:quality-deployment",
                float_format=lambda value: f"{value:.4f}",
                escape=True,
            )
        )
        destination.write("\n\n")
        if not table_two.empty:
            destination.write(
                table_two.to_latex(
                    caption="Calibration stability under the configured image "
                    "perturbation (absolute score change in percent).",
                    label="tab:calibration-stability",
                    float_format=lambda value: f"{value:.4f}",
                    escape=True,
                )
            )
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/benchmark_report.csv")
    parser.add_argument("--output", default="results/tables.tex")
    args = parser.parse_args()
    path = generate_tables(args.input, args.output)
    print(f"Wrote LaTeX tables to {path}")


if __name__ == "__main__":
    main()
