"""图像解码、RGB NCHW 转换及 Jittor 整图推理。"""

import jittor as jt
import numpy as np

from .checkpoint import load_weights
from .models import NAFNetLocal


from tools.gopro_data import decode_image, image_to_model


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
