# GoPro 指标口径参考 megvii-research/NAFNet，许可证见 pytorch/LICENSE。
"""NumPy/OpenCV 版 NAFNet GoPro 图像量化、PSNR 和 3D SSIM。"""

import cv2
import numpy as np


def tensor2img(rgb):
    """将 (1, 3, H, W) FP32 RGB 张量裁剪、舍入并转为 HWC BGR uint8。"""
    if rgb.ndim != 4 or rgb.shape[:2] != (1, 3) or rgb.dtype != np.float32:
        raise ValueError(f"tensor2img: 预期 (1, 3, H, W) float32，实际 {rgb.shape} {rgb.dtype}")
    if not np.isfinite(rgb).all():
        raise ValueError("tensor2img: 张量包含 NaN 或 Inf")
    bgr = rgb[0, ::-1].transpose(1, 2, 0)
    return np.rint(np.clip(bgr, 0, 1) * np.float32(255)).astype(np.uint8)


def _check_images(restored, target):
    if (restored.shape != target.shape or restored.ndim != 3 or restored.shape[-1] != 3
            or restored.dtype != np.uint8 or target.dtype != np.uint8):
        raise ValueError(f"预期匹配的 HWC uint8 BGR 图像，实际 {restored.shape} {restored.dtype} "
                         f"和 {target.shape} {target.dtype}")


def psnr(restored, target):
    """按单张 HWC uint8 BGR 图计算官方 GoPro PSNR，单位 dB。"""
    _check_images(restored, target)
    difference = restored.astype(np.float64) - target
    mse = np.mean(difference * difference)
    peak = 1.0 if restored.max() <= 1 else 255.0
    return float(20 * np.log10(peak / np.sqrt(mse))) if mse else float("inf")


_GAUSSIAN = cv2.getGaussianKernel(11, 1.5).ravel()
# 官方在 H、W 和颜色轴上都做 11 点复制补边高斯卷积。
_CHANNEL_WEIGHTS = np.zeros((3, 3), dtype=np.float64)
for _channel in range(3):
    np.add.at(_CHANNEL_WEIGHTS[_channel], np.clip(_channel + np.arange(-5, 6), 0, 2), _GAUSSIAN)


def _gaussian_3d(image):
    filtered = cv2.sepFilter2D(image, -1, _GAUSSIAN, _GAUSSIAN, borderType=cv2.BORDER_REPLICATE)
    return filtered @ _CHANNEL_WEIGHTS.T


def ssim(restored, target):
    """按官方 3D 高斯和复制边界计算整图 SSIM，使用 float64 可分离卷积。"""
    _check_images(restored, target)
    peak = 1.0 if restored.max() <= 1 else 255.0
    c1 = (0.01 * peak) ** 2
    c2 = (0.03 * peak) ** 2
    x, y = restored.astype(np.float64), target.astype(np.float64)
    mean_x, mean_y = _gaussian_3d(x), _gaussian_3d(y)
    mean_x2, mean_y2, mean_xy = mean_x * mean_x, mean_y * mean_y, mean_x * mean_y
    variance_x = _gaussian_3d(x * x) - mean_x2
    variance_y = _gaussian_3d(y * y) - mean_y2
    covariance = _gaussian_3d(x * y) - mean_xy
    similarity = ((2 * mean_xy + c1) * (2 * covariance + c2)
                  / ((mean_x2 + mean_y2 + c1) * (variance_x + variance_y + c2)))
    return float(similarity.mean())
