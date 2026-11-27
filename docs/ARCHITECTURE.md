# Architecture

```
degraded RGB x ──► LocalImageAnalysis ──► a(p) = [contrast, gradient, texture, illumination, noise]
      │                                          │
      │                                          ▼
      │                               GatingNetwork (stride-4 conv net, bilinear upsample)
      │                                 w(p) = softmax(logits / T)   α(p) = σ(gate)
      │                                          │
      ├──────────────────────► AdaptiveKernelConv(x, w, α) ──► x_adapt
      │                        K_eff(p) = Σ_k w_k(p) K_k + α(p) K_res
      │                                          │
      ├──[x, x_adapt, a]──► SpatialBranch (residual conv blocks) ──┐
      │                                                            ├─► AttentionFusion (channel + spatial) ──► head ──► r
      └──────── x_adapt ──► WaveletBranch (DWT: LL,LH,HL,HH → conv → up) ─┘
                                                                     enhanced = x + r
enhanced ──► EdgeAwareUNet ──► class logits  +  boundary logits (boundary prob. is fed back into the class head)
```

## Modules (file → proposal item)

| Proposal component | Implementation | Notes |
|---|---|---|
| Classical baselines (Sec. 3, 7.1) | `amkies/classical/enhancement.py`, `filters.py` | gamma, auto-gamma, hist-eq, CLAHE, SSR/MSR/MSRCR Retinex, Gaussian, median, bilateral, unsharp, two pipelines |
| Candidate kernel bank (Sec. 6) | `amkies/classical/kernel_bank.py` | 12 default 5×5 kernels: identity, 3 Gaussians, box, 2 unsharp, Laplacian-sharpen, Sobel x/y, 2 diagonals; extensible by name |
| Local image analysis (Sec. 4, 6) | `amkies/analysis/local_features.py` | fixed differentiable convolutions: local std, Scharr magnitude, |Laplacian| energy, Gaussian illumination, Immerkær noise; LBP/GLCM offline |
| Adaptive kernel generation (Sec. 6) | `amkies/models/kernel_generation.py` | gating net predicts K softmax weights + residual gate at 1/4 resolution; efficient O(K) depthwise implementation; `effective_kernels()` materialises K_eff for inspection; `GlobalMixture` = fixed-bank ablation |
| Spatial / frequency branches (Sec. 5.1 L4) | `amkies/models/branches.py`, `wavelet.py` | DWT as fixed strided conv built from PyWavelets filters (haar/dbN/symN), exact inverse; learned transposed-conv alignment |
| Attention fusion (Sec. 5.1 L5) | `amkies/models/fusion.py` | CBAM-style channel + spatial attention; `concat` / `sum` ablations |
| Enhancement head (Sec. 6) | `amkies/models/enhancement.py` | zero-initialised residual head → the network starts as the identity |
| Edge-aware segmentation (Sec. 5.1 L6) | `amkies/models/segmentation.py` | U-Net (configurable depth) + boundary head; boundary probability concatenated into the class head |
| Losses (Sec. 6.1) | `amkies/losses/` | Charbonnier + (1-SSIM) + Sobel-edge; CE + soft Dice + boundary BCE (+ boundary-weighted CE); entropy / TV / residual-norm regularisers; stage-aware `JointLoss` |
| Staged / joint optimisation (Sec. 6) | `amkies/engine/trainer.py` | stages = list of {modules to train, active losses, selection metric}; frozen modules kept in eval mode; cosine LR, AMP on CUDA; `last.pt` holds optimizer/scheduler/stage/epoch so runs can be resumed (`--resume-run`) |
| Metrics (Sec. 7.2) | `amkies/metrics/` | PSNR, SSIM, LPIPS (optional), mIoU / Dice / per-class IoU, Boundary F1 (class-agnostic and per-class), HD95, params / FLOPs / latency / memory |
| Evaluation modes & ablations (Sec. 7) | `amkies/engine/evaluator.py`, `configs/ablations/` | the same segmentation net is evaluated on degraded / clean / classical-enhanced / AMKIES-enhanced inputs; `data.preprocess` trains a U-Net directly on classically enhanced inputs for a fair baseline |
| Failure-case reporting (Sec. 6.2, 9) | `amkies/engine/reporting.py` | per-sample metrics CSV, worst-k validation samples re-rendered as `failure_cases.png`, per-degradation-profile rows in the results table |
| Visualisation & demo (Sec. 6.2) | `amkies/visualization/`, `app/streamlit_app.py` | kernel-mixture maps, effective kernels, analysis maps, qualitative grids, training curves |

## Efficient adaptive convolution

Materialising a k×k kernel per pixel costs O(H·W·k²) memory and is slow. Because the effective kernel is a
*linear* combination of fixed bank kernels, the response is computed as

```
y(p) = Σ_k w_k(p) · (K_k * x)(p)  +  α(p) · (K_res * x)(p)
```

i.e. K depthwise convolutions with the bank (one `conv2d` with `groups=C`), followed by a per-pixel weighted
sum. This is exactly equivalent (verified in `tests/test_kernel_generation.py` against materialised kernels)
and costs O(K) convolutions regardless of image size. Weights are predicted at stride 4 and upsampled.

## Initialisation and stability

* Gating bias starts at +2 on the identity kernel and −3 on the residual gate, so early training behaves like
  a plain residual network; the mixture departs from identity only where it helps.
* The enhancement head is zero-initialised: `enhanced = x` at step 0 (`tests/test_models.py`).
* Kernel-weight TV regularisation keeps kernel fields spatially smooth; the residual kernel is L2-penalised.

## Default sizes

| Config | Enhancement params | Segmentation params | GFLOPs @128×128 (CPU) |
|---|---|---|---|
| `configs/default.yaml` (32 ch, U-Net 32-256) | 0.11 M | 1.94 M | 7.7 |

Run `python scripts/benchmark_efficiency.py --size 256 512` for the full table over all ablation variants.
