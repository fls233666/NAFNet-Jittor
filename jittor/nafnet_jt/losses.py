# PSNRLoss 的数学定义来自 megvii-research/NAFNet，许可证见 LICENSE。
"""GoPro 使用的 Jittor PSNRLoss。"""

import math

import jittor as jt
from jittor import nn


class PSNRLoss(nn.Module):
    """按图计算 log(MSE + epsilon)，对 RGB FP32 NCHW batch 取平均。"""

    def __init__(self, loss_weight=1.0, epsilon=1e-8):
        super().__init__()
        self.scale = loss_weight * 10 / math.log(10)
        self.epsilon = epsilon

    def execute(self, prediction, target):
        """输入同形状 NCHW 张量，返回可微的 FP32 标量。"""
        if prediction.ndim != 4 or prediction.shape != target.shape:
            raise ValueError(f"PSNRLoss: 预期同形状 NCHW，实际 {prediction.shape}/{target.shape}")
        difference = prediction - target
        mse = (difference * difference).mean((1, 2, 3))
        return jt.log(mse + self.epsilon).mean() * self.scale
