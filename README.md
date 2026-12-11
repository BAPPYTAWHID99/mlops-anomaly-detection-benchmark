# MLOps Reliability: Deployment-Aware Anomaly Detection Benchmark

This repository provides a reproducible CPU benchmark for a frozen ImageNet
ResNet-18 feature extractor with per-location streaming diagonal-Gaussian
statistics. It evaluates image/pixel AUROC and PRO, inference latency, process
RSS, and score sensitivity to controlled brightness or contrast shifts.

## Environment setup

Run in the project root using Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install matching CPU-only PyTorch packages first (no CUDA runtime).
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The first default run downloads the pretrained ResNet-18 weights. Run with
network access once to cache them, or use `--no-pretrained` for a random,
untrained feature extractor (not directly comparable with the pretrained
protocol).

## Dataset layout and handling

The default `--data-root dataset` expects:

```text
dataset/
  mvtec_anomaly_detection/<category>/{train/good,test/<defect>,ground_truth/<defect>}/
  mvtec_ad_2/<category>/{train/good,validation/good,test_public/{good,bad,ground_truth/bad}}/
```

Images are resized to 224x224 and ImageNet-normalized as they are read. The
datasets stream images from disk rather than caching decoded pixels. MVTec AD 2
`test_public` is the only test split used for evaluation; selecting either
unlabeled private split is rejected. Missing dataset/category directories or
defect masks raise explicit errors.

## Run a benchmark

```powershell
python main.py --dataset mvtec_ad2 --category can
python main.py --dataset mvtec_ad --category bottle
```

The default run uses at most 100 training and 100 stratified test images, with
10 deterministic random test images used for calibration stability. Set either
image limit to `0` for the full category. Use `--category all` to process every
category; CPU execution may take a long time. Relevant options include
`--batch-size`, `--cpu-threads`, `--seed`, `--perturbation brightness|contrast`,
and `--output`.

Each category result is appended to `results/benchmark_report.csv`. Inference
latency times model calls only (image decoding is outside the timed interval).
Peak memory is the maximum sampled **absolute process RSS**, including Python
and model baseline memory; it is not incremental model-only memory or an OS
high-water mark. Calibration stability is the absolute percentage change in
image score under a fixed 20% brightness or contrast perturbation; it is a
sensitivity measure, not probabilistic calibration error.

## Generate paper tables

```powershell
python -m src.analysis
```

This reads the accumulated CSV, calculates means and standard deviations by
dataset across recorded category runs, and writes LaTeX tables to
`results/tables.tex`. Supply `--input` and `--output` to use alternate paths.

## Generate paper figures

After running the benchmark, generate the accuracy/latency scatter and
calibration sensitivity chart:

```powershell
python -m src.plot_tradeoff
python -m src.plot_calibration
```

The scripts write vector PDF figures and high-resolution PNG previews to
`results/`. The calibration chart shows the unperturbed baseline as zero and the
benchmark's measured mean absolute score change under the configured shift;
this avoids representing an unmeasured second condition as a measurement.

Generate the qualitative normal/defective examples with actual model scores:

```powershell
python -m src.plot_qualitative --dataset mvtec_ad --category bottle
```

For MVTec AD 2, use `--dataset mvtec_ad2 --category can`. The diagram snippet
for the paper is in `paper/methodology_figure.tex`; its required TikZ packages
are listed at the top of that file.

## Implementation notes

The feature statistics are updated online using Welford's algorithm and store
only the per-location mean and second moment; training feature tensors are
discarded batch by batch. Thus fit memory does not grow with the number of
training examples. Frozen model weights and features remain on CPU. Keep batch
size modest to bound activation memory.

The MVTec datasets are distributed under their respective CC BY-NC-SA 4.0
licenses. Consult the dataset license/readme files and cite the original
publications when using the data in research.
