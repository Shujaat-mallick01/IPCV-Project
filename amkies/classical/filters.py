"""Classical spatial filters (OpenCV / NumPy) operating on float32 images in [0, 1]."""
import cv2
import numpy as np


def _to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _to_f32(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def gaussian_filter(img: np.ndarray, sigma: float = 1.0, ksize: int = 0) -> np.ndarray:
    return cv2.GaussianBlur(img.astype(np.float32), (ksize, ksize), sigma)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return _to_f32(cv2.medianBlur(_to_u8(img), ksize))


def bilateral_filter(img: np.ndarray, d: int = 7, sigma_color: float = 0.1, sigma_space: float = 5.0) -> np.ndarray:
    return cv2.bilateralFilter(img.astype(np.float32), d, sigma_color, sigma_space)


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return img.astype(np.float32)


def sobel_magnitude(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    g = _gray(img)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ksize)
    return np.sqrt(gx ** 2 + gy ** 2)


def scharr_magnitude(img: np.ndarray) -> np.ndarray:
    g = _gray(img)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    return np.sqrt(gx ** 2 + gy ** 2)


def laplacian(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    return cv2.Laplacian(_gray(img), cv2.CV_32F, ksize=ksize)


def apply_kernel(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlate an image with an arbitrary kernel (per channel, reflect borders)."""
    return cv2.filter2D(img.astype(np.float32), -1, kernel.astype(np.float32), borderType=cv2.BORDER_REFLECT)
