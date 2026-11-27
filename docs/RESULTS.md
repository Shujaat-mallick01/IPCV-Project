# Results obtained in this repository

All numbers below were produced on an 8-core laptop CPU (no GPU) with the code in this repository; every table is
copied from files under `outputs/` and can be regenerated with the commands in the README. Hardware limits forced
small images and short schedules, so the absolute values are not comparable with published Cityscapes numbers; the
*relative* comparisons (same network, different inputs; same setting, one component removed) are the point.

## 1. Synthetic urban-scene benchmark (`configs/synthetic_full.yaml`)

Setting: 600 training / 100 validation procedurally generated scenes, 128×128, 6 classes, *mixed* degradation
(low light p=0.8, Poisson-Gaussian noise p=0.8, low contrast p=0.5; ranges in the config). Validation
degradations are deterministic. Training: enhancement 8 epochs → segmentation 8 epochs → joint 6 epochs,
AdamW 1e-3 with cosine decay per stage, batch 8. Total ≈ 2.5 h of CPU time.

### 1.1 Classical baselines on the degraded validation images (`outputs/classical_baselines/`)

PSNR / SSIM of the classically enhanced image against the clean reference (100 images):

| method | PSNR (dB) | SSIM | ms / image |
|---|---:|---:|---:|
| none (degraded input) | 10.58 | 0.280 | 0.2 |
| gamma 0.5 | 13.01 | 0.466 | 0.5 |
| auto-gamma | 17.90 | 0.497 | 3.0 |
| auto-gamma + median | **18.75** | **0.634** | 4.1 |
| histogram equalisation | 14.90 | 0.363 | 1.6 |
| CLAHE | 10.97 | 0.330 | 4.3 |
| CLAHE + bilateral | 11.02 | 0.361 | 6.8 |
| SSR / MSR / MSRCR Retinex | 14.28 / 14.09 / 17.06 | 0.439 / 0.431 / 0.426 | 23 / 92 / 92 |
| Gaussian / median / bilateral | 10.48 / 10.42 / 11.25 | 0.360 / 0.338 / 0.357 | 1.1 / 1.4 / 4.7 |
| unsharp mask | 9.96 | 0.226 | 1.9 |

Illumination-restoring methods help most; local-contrast methods (CLAHE) and sharpening amplify the noise.

### 1.2 Main comparison: the same trained network fed with different inputs (`outputs/synthetic_full/evaluation/results.md`)

| input to the segmentation network | PSNR | SSIM | mIoU | Dice | Boundary F1 | BF1 per class | HD95 (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| degraded (no enhancement) | 10.58 | 0.280 | 0.699 | 0.813 | 0.782 | 0.722 | 16.8 |
| gamma → U-Net | 13.01 | 0.466 | 0.775 | 0.869 | 0.822 | 0.788 | 12.2 |
| CLAHE → U-Net | 10.97 | 0.330 | 0.605 | 0.742 | 0.715 | 0.656 | 19.3 |
| MSR Retinex → U-Net | 14.09 | 0.431 | 0.626 | 0.758 | 0.689 | 0.654 | 18.9 |
| bilateral → U-Net | 11.25 | 0.357 | 0.732 | 0.836 | 0.795 | 0.740 | 13.8 |
| CLAHE + bilateral → U-Net | 11.02 | 0.361 | 0.632 | 0.764 | 0.736 | 0.681 | 17.4 |
| **AMKIES enhanced → U-Net (ours)** | **24.19** | **0.827** | **0.940** | **0.968** | **0.974** | **0.960** | **2.7** |
| clean reference → U-Net (oracle) | – | – | 0.976 | 0.988 | 0.993 | 0.988 | 0.7 |

* The learned enhancement recovers 13.6 dB over the degraded input and 5.4 dB over the best classical method, and
  closes most of the gap to the clean oracle in segmentation (mIoU 0.699 → 0.940 vs 0.976) and boundary quality
  (HD95 16.8 → 2.7 px vs 0.7 px).
* The classical rows above feed the *jointly trained* U-Net with inputs it never saw during training, so they
  under-estimate what a classical pipeline can do; the fair "classical + U-Net trained on that input" baselines
  (`unet_on_clahe`, `unet_on_gamma_median`) are part of the ablation suite in Section 3.
* Per-class IoU (ours vs degraded): sky 0.99 vs 0.58, ground 0.98 vs 0.89, building 0.98 vs 0.54, object 0.90 vs 0.61,
  pole 0.80 vs 0.64, road 0.98 vs 0.95 — the thin *pole* class remains the hardest.
* Staged vs joint: the segmentation stage alone reached mIoU 0.912; the joint stage raised it to 0.940 while also
  improving PSNR (24.0 → 24.2 dB), i.e. task-aware fine-tuning of the enhancement did not sacrifice fidelity.

Figures: `outputs/synthetic_full/evaluation/figures/qualitative.png`, `kernel_mixture.png`, `effective_kernels.png`,
`analysis_maps.png`, `failure_cases.png`; `outputs/synthetic_full/figures/training_curves.png`.

### 1.3 What the adaptive kernels learned

* The dominant-kernel map is spatially structured: the strong unsharp kernel (`sharpen_2.0`) dominates flat, dark
  ground/road regions, the identity kernel dominates the sky, and the Laplacian-sharpen kernel is selected along
  object/building boundaries.
* Materialised effective kernels (`effective_kernels.png`) are sharpening kernels with centre weights 2.0–2.8 and
  negative 4-neighbourhoods, with kernel sums 0.85–0.98 (a slight attenuation of the dark input before the residual
  head brightens it). Zero-sum directional kernels receive little weight on this data.
* The residual-kernel gate stays close to zero: on this benchmark the fixed bank is sufficient (consistent with the
  `no_residual_kernel` ablation).

### 1.4 Failure cases (`failure_cases.png`, `failure_cases.json`)

The four worst validation images (mIoU 0.75–0.81, PSNR 21–23 dB) are all *severe low light + noise* samples. Small
objects and thin poles disappear in the enhanced image, and building outlines are partly fused. These are the
cases where the enhancement must hallucinate structure that the input no longer contains.

### 1.5 Efficiency (CPU, 128×128 input, measured while other jobs ran — treat latency as an upper bound)

| model | params | GFLOPs | latency |
|---|---:|---:|---:|
| enhancement network alone | 0.111 M | 2.59 | 163 ms |
| full AMKIES (enhancement + U-Net) | 2.052 M | 7.67 | 421 ms |

The adaptive-kernel enhancement adds ~0.11 M parameters; most of the cost is the U-Net.

## 2. Held-out single-degradation profiles (`outputs/synthetic_full/evaluation_profiles/results.md`)

The model trained on the *mixed* profile, evaluated on validation sets degraded with one factor only
(proposal §9, "test on held-out degradations"). Same 100 scenes, deterministic parameters.

| profile | input | PSNR | SSIM | mIoU | Boundary F1 | HD95 (px) |
|---|---|---:|---:|---:|---:|---:|
| low light only | degraded | 8.33 | 0.321 | 0.866 | 0.925 | 7.7 |
| low light only | **AMKIES** | **26.08** | **0.938** | **0.971** | **0.992** | **1.0** |
| noise only | degraded | 26.64 | 0.539 | 0.967 | 0.981 | 1.5 |
| noise only | **AMKIES** | **27.26** | **0.847** | **0.973** | **0.993** | **0.8** |
| low contrast only | degraded | 18.96 | 0.890 | 0.956 | 0.980 | 2.0 |
| low contrast only | **AMKIES** | **21.94** | **0.918** | **0.971** | **0.990** | **1.1** |
| mixed (training profile) | degraded | 10.58 | 0.280 | 0.699 | 0.782 | 16.8 |
| mixed (training profile) | **AMKIES** | **24.19** | **0.827** | **0.940** | **0.974** | **2.7** |

Low light is by far the most damaging factor for segmentation and the one the enhancement fixes most (+17.8 dB,
mIoU 0.866 → 0.971). Noise alone barely affects PSNR but halves SSIM; the enhancement restores SSIM from 0.54 to 0.85.
LPIPS (AlexNet) on the mixed profile: 0.502 degraded → 0.143 enhanced (`outputs/synthetic_full/evaluation/results.md`).

## 3. Ablation study

_(filled from `outputs/ablations/ablations.md`)_

## 4. CamVid (real urban scenes, 11 classes)

_(filled from `outputs/camvid/evaluation/results.md`)_

## 5. Efficiency of the architecture variants

_(filled from `outputs/efficiency/`)_
