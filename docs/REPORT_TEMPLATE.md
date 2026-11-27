# Adaptive Multi-Kernel Image Enhancement and Segmentation — Technical Report (template)

Student: Shuaat Mallick (DSW-023/25) · Course: Image Processing and Computer Vision · Instructor: Dr. Adnan Ahmed
Department of CS & IT (Data Science), NED University of Engineering & Technology · Fall 2025

> Fill the bracketed items from `outputs/<run>/evaluation/results.md`, `outputs/ablations/ablations.md`,
> `outputs/classical_baselines/classical_baselines.md` and the figures under `outputs/<run>/evaluation/figures/`.

## Abstract
[150 words: problem, method (adaptive kernel mixtures + spatial/wavelet fusion + edge-aware U-Net), main numbers.]

## 1. Introduction and problem statement
Fixed kernels treat smooth, textured, noisy, dark and boundary regions alike; enhancement and segmentation are
usually optimised separately. Research questions (proposal §3): RQ1 adaptive vs fixed kernels; RQ2 spatial + wavelet
features; RQ3 edge-aware enhancement for segmentation under low light / noise; RQ4 component contributions and cost.

## 2. Related work
[Classical filtering (Gaussian/bilateral/CLAHE/Retinex), dynamic / conditional convolution, wavelet CNNs, attention
fusion (CBAM), boundary-aware segmentation (U-Net variants, boundary losses), low-light enhancement benchmarks.]

## 3. Method
3.1 Local image analysis — five descriptors (Fig. `analysis_maps.png`).
3.2 Adaptive kernel generation — bank of K = 12 kernels, gating network, residual kernel, efficient O(K) formulation
(`docs/ARCHITECTURE.md`). Fig. `kernel_mixture.png`, `effective_kernels.png`.
3.3 Spatial and wavelet branches, attention fusion, residual reconstruction.
3.4 Edge-aware segmentation with a boundary head.
3.5 Objectives: L_enh = λ_pix·Charbonnier + λ_ssim·(1−SSIM) + λ_edge·L_edge; L_seg = CE + λ_dice·Dice + λ_b·BCE_boundary;
L_joint = L_enh + L_seg + λ_tv·TV(w) + λ_ent·H(w) + λ_res·‖K_res‖².
3.6 Staged training protocol: enhancement → segmentation → joint.

## 4. Experimental setup
Datasets (§DATASETS.md): [Cityscapes 19 classes at 256×512 cache / CamVid 11 classes / synthetic].
Degradations: mixed profile with ranges [γ ∈ …, scale ∈ …, σ_read ∈ …, σ_shot ∈ …, α ∈ …].
Training: [epochs per stage, batch, LR, hardware, wall-clock time].
Metrics: PSNR, SSIM, LPIPS, mIoU, Dice, Boundary F1 (tolerance 2 px), HD95, params, GFLOPs, latency.

## 5. Results
### 5.1 Classical baselines (enhancement quality only)
[Table from `classical_baselines.md`.]

### 5.2 Main comparison — same segmentation network, different inputs
| Input to segmentation | PSNR | SSIM | mIoU | Dice | BF1 | HD95 |
|---|---|---|---|---|---|---|
| degraded (no enhancement) | | | | | | |
| CLAHE | | | | | | |
| MSR Retinex | | | | | | |
| CLAHE + bilateral | | | | | | |
| **AMKIES enhanced (ours)** | | | | | | |
| clean (oracle upper bound) | | | | | | |

### 5.3 Ablations (proposal §7.3)
[Table from `ablations.md`: full / fixed_kernels / no_residual_kernel / no_wavelet / no_attention / no_boundary /
enhancement_only / segmentation_only / joint_only / staged_only / seg_on_degraded.]

### 5.4 Efficiency
[Table from `scripts/benchmark_efficiency.py`: params, GFLOPs, latency per variant.]

### 5.5 Qualitative analysis
[`qualitative.png`; dominant-kernel maps; discuss where smoothing vs sharpening vs directional kernels are chosen
(dark flat regions → Gaussian; edges → sharpen / directional; noisy regions → larger Gaussians).]

### 5.6 Failure cases and limitations
[Over-smoothing of fine poles; colour casts under severe low light; degradation mismatch; CPU latency.]

## 6. Discussion
Answer RQ1–RQ4 with the numbers above. Comment on the enhancement-helps-segmentation question explicitly
(compare row "degraded" vs "AMKIES" vs "clean").

## 7. Conclusion and future work
[Learned analysis features end-to-end, larger kernel banks, real low-light data (LOL-v2, SIDD), transformer decoders.]

## References
[Cityscapes (Cordts et al. 2016), CamVid (Brostow et al. 2009), U-Net (Ronneberger et al. 2015), CBAM (Woo et al. 2018),
SSIM (Wang et al. 2004), LPIPS (Zhang et al. 2018), Immerkær noise estimation (1996), MSRCR (Jobson et al. 1997), CLAHE
(Zuiderveld 1994), dynamic convolution (Chen et al. 2020), wavelet CNNs (Liu et al. 2018).]

## Appendix
A. Full configuration files. B. Per-class IoU tables (`results.json`). C. Reproduction commands (README).
