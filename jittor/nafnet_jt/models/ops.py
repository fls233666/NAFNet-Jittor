# NAFNet LayerNorm2d 和 SimpleGate 改编自 megvii-research/NAFNet。
# Copyright (c) 2022 megvii-model. All Rights Reserved. 许可证见 仓库根目录的 LICENSE。
"""NAFBlock 使用的通道归一化和门控。"""

import jittor as jt


class LayerNorm2d(jt.Module):
    """独立归一化每个 NCHW 空间位置的 C 个通道，保留输入形状。

    输入为浮点张量，常用 FP32。weight、bias 均为长度 C 的可训练参数。
    例如 LayerNorm2d(32) 接收 (N, 32, H, W) 的特征。
    """

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = jt.ones((channels,), dtype="float32")
        self.bias = jt.zeros((channels,), dtype="float32")
        self.eps = eps

    def execute(self, x):
        """使用总体方差和 Jittor 原生自动微分。"""
        if x.ndim != 4 or x.shape[1] != self.weight.shape[0]:
            raise ValueError(f"LayerNorm2d: 预期 NCHW 且 C={self.weight.shape[0]}，实际 {x.shape}")
        batch, channels, height, width = x.shape
        if channels % 4 == 0:
            # 沿通道交错成四组再相加，对应参考 CUDA 归约的分组。
            # 在近零方差时，FP32 均值的舍入差会被 1/sqrt(eps) 放大。
            channels_in_groups = x.reshape(batch, channels // 4, 4, height, width)
            group_sums = channels_in_groups.sum(1)
            channel_sum = group_sums[:, 0:1] + group_sums[:, 1:2]
            channel_sum = channel_sum + group_sums[:, 2:3]
            channel_sum = channel_sum + group_sums[:, 3:4]
            mean = channel_sum / channels
        else:
            mean = x.mean(dim=1, keepdims=True)
        centered = x - mean
        variance = (centered * centered).mean(dim=1, keepdims=True)
        normalized = centered / jt.sqrt(variance + self.eps)
        weight = self.weight.reshape(1, -1, 1, 1)
        bias = self.bias.reshape(1, -1, 1, 1)
        return normalized * weight + bias


class SimpleGate(jt.Module):
    """将浮点 NCHW 输入沿通道均分并相乘，输出 (N, C/2, H, W)。"""

    def execute(self, x):
        """例如输入 (1, 8, 7, 5) 时，前后各四个通道逐元素相乘。"""
        if x.ndim != 4 or x.shape[1] % 2:
            raise ValueError(f"SimpleGate: 预期偶数通道的 NCHW 张量，实际 {x.shape}")
        half_channels = x.shape[1] // 2
        left = x[:, :half_channels]
        right = x[:, half_channels:]
        return left * right
