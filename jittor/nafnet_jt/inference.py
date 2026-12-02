"""图像解码、RGB NCHW 转换及 Jittor 整图推理。"""

import cv2
import jittor as jt
import numpy as np

from .checkpoint import load_weights
from .models import NAFNetLocal


def decode_image(data, source):
    """将压缩图像字节解码为 HWC BGR uint8。"""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{source}: 图像解码失败")
    return image


def image_to_model(image):
    """将 HWC BGR uint8 转为 (1, 3, H, W) RGB FP32 [0,1]。"""
    rgb = image[:, :, ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(rgb, dtype=np.float32) / np.float32(255)


def restoration_model(weights, *, ordered=False):
    """加载已转换的 width32 权重，返回 eval 模式的模型。"""
    return load_weights(NAFNetLocal(ordered=ordered), weights).eval()


def predict(model, image):
    """输入 FP32 RGB NCHW 整图，返回裁回原尺寸的原始 NumPy 浮点输出。"""
    with jt.no_grad():
        output = model(jt.array(image)).numpy()
    if output.shape != image.shape or output.dtype != np.float32 or not np.isfinite(output).all():
        raise ValueError(f"预测应是有限的 FP32 {image.shape}，实际 {output.shape} {output.dtype}")
    return output
