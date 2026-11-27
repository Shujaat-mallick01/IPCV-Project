# Proposal → implementation traceability

Every item of the project proposal (NED University, CS&IT – Data Science, Fall 2025, course *Image Processing and
Computer Vision*) and where it is realised in this repository.

## 3. Project objectives

| Objective | Where | Status |
|---|---|---|
| Implement & benchmark classical operations (Gaussian, median, bilateral, CLAHE, Sobel, Laplacian) | `amkies/classical/`, `scripts/run_classical_baselines.py` | done |
| Local analysis module (contrast, texture, gradient, illumination, noise) | `amkies/analysis/local_features.py` | done (torch, differentiable; LBP/GLCM offline) |
| Kernel-generation network: spatially varying mixture weights + optional residual kernels | `amkies/models/kernel_generation.py` | done |
| Spatial + DWT branches fused with attention → enhanced image | `amkies/models/branches.py`, `wavelet.py`, `fusion.py`, `enhancement.py` | done |
| Edge-aware segmentation decoder, joint / staged optimisation | `amkies/models/segmentation.py`, `amkies/engine/trainer.py` | done |
| Evaluation (image quality, segmentation, boundary, efficiency), reproducible code, checkpoints, reports, demo | `amkies/metrics/`, `amkies/engine/reporting.py`, `app/streamlit_app.py` | done |

## 4. Scope of work

| Component | Where |
|---|---|
| Dataset preparation (Cityscapes + supplementary, split hygiene) | `amkies/data/cityscapes.py`, `camvid.py`, `folder.py`, `scripts/prepare_cityscapes.py`, `scripts/download_camvid.py`, `docs/DATASETS.md` |
| Degradation generation (low light, noise, low contrast; labels retained) | `amkies/data/degradations.py`, `amkies/data/dataset.py` |
| Classical baselines (gamma, CLAHE, Retinex, Gaussian, median, bilateral) | `amkies/classical/enhancement.py` |
| Local image analysis | `amkies/analysis/local_features.py` |
| Adaptive kernel generation (normalised mixture weights + residual kernel) | `amkies/models/kernel_generation.py` |
| Spatial / frequency branches (residual conv; 2-D DWT LL/LH/HL/HH) | `amkies/models/branches.py`, `amkies/models/wavelet.py` |
| Feature fusion (channel and/or spatial attention) | `amkies/models/fusion.py` |
| Image enhancement (residual head; pixel + SSIM + edge losses) | `amkies/models/enhancement.py`, `amkies/losses/enhancement.py` |
| Edge-aware segmentation (U-Net + boundary head; CE, Dice, boundary losses) | `amkies/models/segmentation.py`, `amkies/losses/segmentation.py` |
| Evaluation & ablation (PSNR, SSIM, LPIPS, mIoU, Dice, Boundary F1, efficiency) | `amkies/metrics/`, `scripts/run_ablations.py`, `configs/ablations/` |
| Interactive demo (inputs, analysis maps, enhanced output, masks) | `app/streamlit_app.py` |

## 5.1 Solution architecture layers → modules

1. Image input → `PairedSegmentationDataset` (crop / resize, degradation)
2. Local image analysis → `LocalImageAnalysis`
3. Adaptive kernel generation → `GatingNetwork` + `AdaptiveKernelConv` (+ `GlobalMixture` for the fixed-bank ablation)
4. Spatial and frequency branches → `SpatialBranch`, `WaveletBranch` (`DWT2D`)
5. Attention fusion and enhancement → `AttentionFusion` + residual head in `EnhancementNet`
6. Edge-aware segmentation → `EdgeAwareUNet`

## 5.2 Technology stack

Python 3.12, PyTorch, OpenCV, NumPy/SciPy, scikit-image (LBP, GLCM), PyWavelets (wavelet filters), Albumentations
(joint image/mask augmentation), Matplotlib (figures), Streamlit (demo), Git (`.gitignore`, `pyproject.toml`).

## 6.1 Training objectives

| Objective | Implementation |
|---|---|
| Enhancement = pixel + SSIM + edge-map consistency | `EnhancementLoss` (Charbonnier / L1, 1-SSIM, Sobel-gradient L1), weights in `loss.enhancement` |
| Segmentation = CE + Dice + boundary term | `SegmentationLoss` (CE with ignore index, soft Dice, boundary-head BCE with positive weighting, optional boundary-weighted CE) |
| Joint = both + kernel regularisation (smoothness, entropy, residual stability) | `RegularizationLoss` (TV, entropy, residual L2) combined in `JointLoss`; active terms chosen per training stage |

## 6.2 Key output files

| File / folder | Produced by |
|---|---|
| Source code repository | this repo (`amkies/`, `scripts/`, `app/`, `tests/`) |
| Model checkpoints | `outputs/<run>/checkpoints/{best,last,best_<stage>}.pt` |
| Evaluation tables and figures | `outputs/<run>/evaluation/results.{md,csv,json}`, `outputs/<run>/evaluation/figures/*.png`, `outputs/ablations/ablations.md` |
| Documented failure cases | `outputs/<run>/evaluation/per_sample.csv` (per-image PSNR/SSIM/mIoU/BF1/HD95), `failure_cases.json`, `figures/failure_cases.png` (worst validation samples) |
| Held-out degradation tests (Sec. 9) | rows `model@lowlight`, `degraded@noise`, … in `results.md` (`evaluation.degradation_profiles`) |
| Kernel-mixture visualisations | `evaluation/figures/kernel_mixture.png`, `effective_kernels.png`, `analysis_maps.png`, `scripts/visualize_kernels.py` |
| Streamlit application | `app/streamlit_app.py` |
| Technical report | `docs/REPORT_TEMPLATE.md` (skeleton with the tables to fill from `outputs/`) |

## 7. Experimental design

* 7.1 Baselines: classical (`evaluation.classical_baselines`), U-Net on degraded input (`segmentation_only` ablation and the
  `degraded` evaluation mode), oracle on clean input (`clean` mode), component ablations (below).
* 7.2 Metrics: `amkies/metrics/` – PSNR, SSIM, LPIPS (opt-in), mIoU, Dice, per-class IoU, Boundary F1 (class-agnostic +
  per-class), HD95, parameters, FLOPs, latency / FPS, peak GPU memory.
* 7.3 Ablations (`configs/ablations/`): `fixed_kernels`, `no_residual_kernel`, `no_wavelet`, `no_attention`, `no_boundary`,
  `enhancement_only`, `segmentation_only`, `joint_only`, `staged_only`, `seg_on_degraded`, `full`, plus two *fair* classical
  baselines in which the same U-Net is trained on classically pre-enhanced inputs: `unet_on_clahe`, `unet_on_gamma_median`
  (`data.preprocess`).

## 8. Risk mitigation realised

| Risk | Mitigation in code |
|---|---|
| High compute | small crops, light backbones (32-ch), stride-4 kernel prediction, AMP on CUDA, staged training, down-scaled Cityscapes cache |
| Unstable adaptive kernels | softmax-normalised weights, identity-biased init, zero-init head, TV + entropy + residual-norm regularisers |
| Enhancement harms segmentation | task-aware joint stage; every run reports segmentation on degraded vs enhanced inputs side by side |
| Dataset mismatch | configurable degradation profiles, `mixed` training, evaluation on single-degradation profiles via `-o data.degradation.profile=...` |
| Insufficient paired references | synthetic paired degradations; LPIPS optional; no-reference metrics deliberately not used |
