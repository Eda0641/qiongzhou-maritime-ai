"""
琼州海峡港口海事图像去雾与能见度评估模块（训练与网页推理共用）。

提供两种轻量高效的增强方式：
1. CLAHE (Contrast Limited Adaptive Histogram Equalization) - 速度极快，适合实时演示
2. Dark Channel Prior (暗通道先验去雾) - 经典物理去雾模型，适合消融对比
同时提供基于图像对比度与暗通道均值的能见度/雾浓度评分函数。
"""

from __future__ import annotations

import cv2
import numpy as np


def estimate_fog_metrics(image_bgr: np.ndarray) -> dict[str, float]:
    """计算图像亮度、对比度与暗通道均值，用于量化评估雾浓度。"""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("输入图像为空")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    contrast_std = float(np.std(gray))
    mean_brightness = float(np.mean(gray))

    # 缩小尺寸计算暗通道，兼顾速度与准确性
    small = cv2.resize(image_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    dark_channel = np.min(small, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dark_eroded = cv2.erode(dark_channel, kernel)
    dark_mean = float(np.mean(dark_eroded))

    # 综合雾浓度指数（越高越浓）
    fog_score = max(0.0, min(100.0, (dark_mean / 255.0) * 65.0 + max(0.0, (55.0 - contrast_std) / 55.0) * 35.0))
    return {
        "contrast_std": round(contrast_std, 2),
        "mean_brightness": round(mean_brightness, 2),
        "dark_channel_mean": round(dark_mean, 2),
        "fog_score": round(fog_score, 2),
    }


def classify_visibility(fog_score: float) -> str:
    """根据雾浓度评分划分能见度等级。"""
    if fog_score < 28.0:
        return "晴朗 (Clear)"
    if fog_score < 45.0:
        return "轻雾 (Light Fog)"
    return "浓雾 (Heavy Fog)"


def clahe_enhance(image_bgr: np.ndarray, clip_limit: float = 2.5, tile_size: int = 8) -> np.ndarray:
    """基于 LAB 色彩空间的自适应直方图均衡化去雾增强。"""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def dcp_dehaze(
    image_bgr: np.ndarray,
    omega: float = 0.85,
    t_min: float = 0.15,
    patch_size: int = 15,
) -> np.ndarray:
    """经典暗通道先验（Dark Channel Prior）去雾算法（带降采样加速透射率估计）。"""
    img_float = image_bgr.astype(np.float32) / 255.0
    h, w = img_float.shape[:2]

    # 降采样估计大气光与透射率，在 1080p 图像上保持毫秒级速度
    scale_w, scale_h = max(160, w // 4), max(90, h // 4)
    small = cv2.resize(img_float, (scale_w, scale_h), interpolation=cv2.INTER_AREA)

    dark = np.min(small, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_eroded = cv2.erode(dark, kernel)

    # 选取暗通道最亮的 0.1% 像素估计大气光 A
    num_pixels = dark_eroded.size
    top_k = max(1, int(num_pixels * 0.001))
    flat_dark = dark_eroded.ravel()
    indices = np.argpartition(flat_dark, -top_k)[-top_k:]
    flat_img = small.reshape(-1, 3)
    atmospheric_light = np.max(flat_img[indices], axis=0)
    atmospheric_light = np.clip(atmospheric_light, 0.1, 0.98)

    normed = small / atmospheric_light
    normed_dark = cv2.erode(np.min(normed, axis=2), kernel)
    transmission_small = 1.0 - omega * normed_dark
    transmission_small = cv2.GaussianBlur(transmission_small, (15, 15), 0)
    transmission_small = np.clip(transmission_small, t_min, 1.0)

    transmission = cv2.resize(transmission_small, (w, h), interpolation=cv2.INTER_LINEAR)[..., np.newaxis]
    recovered = (img_float - atmospheric_light) / transmission + atmospheric_light
    recovered = np.clip(recovered * 255.0, 0, 255).astype(np.uint8)
    return recovered


def enhance_maritime_image(image_bgr: np.ndarray, method: str = "dcp_clahe") -> np.ndarray:
    """
    统一的海事图像去雾增强入口。

    Args:
        image_bgr: OpenCV BGR 图像
        method: 'dcp_clahe'（暗通道+轻度CLAHE，推荐）、'dcp'、'clahe' 或 'none'
    """
    if method == "none":
        return image_bgr.copy()
    if method == "clahe":
        return clahe_enhance(image_bgr)
    if method == "dcp":
        return dcp_dehaze(image_bgr)
    if method == "dcp_clahe":
        dehazed = dcp_dehaze(image_bgr, omega=0.75, t_min=0.2)
        return clahe_enhance(dehazed, clip_limit=1.8)
    raise ValueError(f"不支持的去雾方法: {method}")
