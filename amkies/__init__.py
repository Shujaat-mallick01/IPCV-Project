"""AMKIES: Adaptive Multi-Kernel Image Enhancement and Segmentation framework.

A hybrid classical / deep-learning computer-vision framework that

1. analyses local image statistics (contrast, gradient, texture, illumination, noise),
2. predicts spatially varying mixture weights over a bank of classical convolution
   kernels (plus an optional learnable residual kernel),
3. extracts complementary spatial and wavelet-domain features and fuses them with
   attention to reconstruct an enhanced image, and
4. feeds the result to an edge-aware U-Net segmentation network with a boundary head.

Developed for the Image Processing and Computer Vision course project
(NED University, Department of CS & IT, Data Science, Fall 2025).
"""

__version__ = "0.1.0"
