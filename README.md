# AMKIES — Adaptive Multi-Kernel Image Enhancement and Segmentation

Course project for *Image Processing and Computer Vision* (NED University, CS & IT – Data Science, Fall 2025).
Student: Shuaat Mallick (DSW-023/25) · Instructor: Dr. Adnan Ahmed.

A hybrid classical / deep-learning framework that **analyses** local image statistics, **enhances** degraded
images with content-aware mixtures of classical convolution kernels fused with wavelet features, and
**segments** the result with an edge-aware U-Net — evaluated jointly on image fidelity, segmentation quality,
boundary accuracy and efficiency.

```
degraded ──► local analysis ──► adaptive kernel mixture ──► spatial ⊕ wavelet attention fusion ──► enhanced ──► edge-aware U-Net ──► mask + boundaries
```

* `docs/ARCHITECTURE.md` – how every block works and maps to the proposal
* `docs/DATASETS.md` – Cityscapes / CamVid / synthetic data preparation
* `docs/PROPOSAL_TRACEABILITY.md` – proposal item → code
* `docs/REPORT_TEMPLATE.md` – skeleton of the final technical report

## 1. Setup

Python ≥ 3.10. Create a virtual environment **outside** OneDrive-synced folders (pip upgrades inside synced
folders can corrupt themselves), install PyTorch for your hardware, then the rest:

```bash
python -m venv %USERPROFILE%\.venvs\amkies            # Windows (this project was developed with C:\Users\<you>\.venvs\amkies)
%USERPROFILE%\.venvs\amkies\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu    # or .../whl/cu124 for an NVIDIA GPU
pip install -r requirements.txt
python -m pytest tests -q                              # 48 tests, ~1 min on CPU
```

## 2. Quick start (no dataset needed)

```bash
# 20-second end-to-end smoke run on procedurally generated scenes
python scripts/train.py --config configs/smoke_synthetic.yaml --out outputs/smoke

# the real synthetic experiment (3 stages, ~1 h on an 8-core CPU, minutes on a GPU)
python scripts/train.py --config configs/synthetic_full.yaml --out outputs/synthetic_full

# interactive demo: analysis maps, kernel-mixture maps, effective kernel at any pixel, enhancement, segmentation, baselines
streamlit run app/streamlit_app.py
```

Every run writes to `outputs/<run>/`: `config.yaml`, `train.log`, `history.csv`, `checkpoints/{best,last,best_<stage>}.pt`,
`figures/training_curves.png` and `evaluation/{results.md,results.csv,results.json,per_sample.csv,failure_cases.json,figures/*.png}`
(qualitative grid, kernel-mixture maps, effective kernels, analysis maps, worst-case samples).

## 3. Real data

```bash
python scripts/download_camvid.py                      # free urban-scene dataset (11 classes)
python scripts/train.py --config configs/camvid.yaml

# Cityscapes (primary benchmark; registration required – see docs/DATASETS.md)
python scripts/prepare_cityscapes.py --root data/cityscapes --height 256 --width 512
python scripts/train.py --config configs/cityscapes.yaml
```

Degradations (low light, Poisson-Gaussian noise, low contrast) are synthesised on the fly from clean images with
the original masks retained; validation degradations are deterministic.

## 4. Experiments

| What | Command |
|---|---|
| Classical baselines (PSNR/SSIM/runtime of gamma, CLAHE, Retinex, bilateral, …) | `python scripts/run_classical_baselines.py --config configs/synthetic_full.yaml` |
| Evaluate a checkpoint on every input mode (ours / degraded / clean / classical→U-Net) | `python scripts/evaluate.py --checkpoint outputs/synthetic_full/checkpoints/best.pt [--lpips]` |
| Ablation suite (proposal §7.3, incl. fair `CLAHE → U-Net` baselines) | `python scripts/run_ablations.py --base configs/synthetic_full.yaml --out outputs/ablations [--epoch-scale 0.5]` |
| Parameters / FLOPs / latency of all variants | `python scripts/benchmark_efficiency.py --size 256 512` |
| Kernel-mixture & effective-kernel figures | `python scripts/visualize_kernels.py --checkpoint outputs/synthetic_full/checkpoints/best.pt` |
| Everything above in one go | `python scripts/reproduce.py --config configs/synthetic_full.yaml` (`--quick` for a 5-minute dry run) |

An interrupted run continues from its last checkpoint (model, optimizer, scheduler, stage and epoch are stored in
`checkpoints/last.pt`): `python scripts/train.py --resume-run outputs/synthetic_full`.

Any config value can be overridden on the command line, e.g.
`-o data.degradation.profile=lowlight training.stages.0.epochs=20 model.enhancement.wavelet=db2`.

## 5. Results

See `outputs/synthetic_full/evaluation/results.md` after the run (the table lists the same segmentation network
applied to degraded, classically enhanced, AMKIES-enhanced and clean inputs) and `outputs/ablations/ablations.md`.
Results obtained in this repository so far are summarised in `docs/RESULTS.md`.

## 6. Repository layout

```
amkies/
  classical/      kernel bank, spatial filters, enhancement baselines (gamma, CLAHE, Retinex, …)
  analysis/       local image analysis (contrast, gradient, texture, illumination, noise)
  models/         wavelet DWT, adaptive kernel generation, branches, attention fusion, enhancement net, edge-aware U-Net, framework
  losses/         enhancement (Charbonnier/SSIM/edge), segmentation (CE/Dice/boundary), regularisation, joint
  metrics/        PSNR/SSIM/LPIPS, confusion-matrix metrics, Boundary F1 / HD95, params/FLOPs/latency
  data/           degradations, synthetic scenes, Cityscapes / CamVid / folder loaders, paired dataset, dataloaders
  engine/         staged trainer, multi-mode evaluator, reporting, experiment runner
  visualization/  qualitative grids, kernel-mixture maps, effective kernels, training curves
  config.py       defaults + YAML + CLI overrides
configs/          default, smoke, synthetic_full, cityscapes, camvid, ablations/*.yaml
scripts/          train, evaluate, run_classical_baselines, run_ablations, benchmark_efficiency, visualize_kernels, data prep
app/              Streamlit demo
tests/            pytest suite (kernels, wavelets, models, data, losses, metrics, training)
docs/             architecture, datasets, traceability, report template, results
```

## 7. Hardware notes

Developed and verified on an 8-core laptop CPU (no CUDA). All configs run on CPU; `configs/cityscapes.yaml` is
sized for a single 8–12 GB GPU (mixed precision switches on automatically on CUDA). For GPU training elsewhere
(Colab / Kaggle), clone the repo, install `requirements.txt`, upload the dataset cache and run the same commands.
