# NAFNet LayerNorm2d 和 SimpleGate 改编自 megvii-research/NAFNet。
# Copyright (c) 2022 megvii-model. All Rights Reserved. 许可证见 pytorch/LICENSE。
"""NAFBlock 使用的通道归一化和门控。"""

import jittor as jt
from jittor import nn

from . import ordered_fp32


class Conv2d(nn.Conv2d):
    """保留 Jittor 的参数和默认卷积，可选择固定累加顺序用于 FP32 前向对照。"""

    def __init__(self, *args, ordered=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.ordered = ordered
        self.deterministic_backward = False

    def execute(self, x):
        """输入和输出为 NCHW 张量，固定顺序模式要求 CUDA FP32。"""
        if self.ordered:
            if self.dilation != (1, 1) or (self.groups != 1 and not self.is_depthwise_conv):
                raise ValueError("固定累加顺序模式支持无膨胀的标准卷积和逐通道卷积")
            return ordered_fp32.convolution(
                x, self.weight, self.bias, self.stride, self.padding, self.is_depthwise_conv,
            )
        if self.training and jt.flags.use_cuda and not jt.flags.no_grad:
            if self.groups == 1 or (self.is_depthwise_conv and self.deterministic_backward):
                return self._matrix_convolution(x)
        return super().execute(x)

    def _matrix_convolution(self, x):
        # 普通 CUDA 训练走矩阵乘法，避开 Jittor 广播卷积反向的非法访存。
        batch, channels, height, width = x.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding
        dilation_h, dilation_w = self.dilation
        out_h = (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
        area = kernel_h * kernel_w
        positions = out_h * out_w
        if self.deterministic_backward:
            # 每个卷积偏移的切片内部无地址重叠。自动微分先还原各切片，
            # 再合并梯度，避免 unfold 和原生 depthwise 反向中的 CUDA 原子加法。
            padded = nn.pad(x, (pad_w, pad_w, pad_h, pad_h)) if pad_h or pad_w else x
            windows = []
            for row in range(kernel_h):
                top = row * dilation_h
                for column in range(kernel_w):
                    left = column * dilation_w
                    windows.append(padded[:, :, top:top + out_h * stride_h:stride_h,
                                          left:left + out_w * stride_w:stride_w])
            patches = jt.stack(windows, dim=2)
        else:
            patches = nn.unfold(x, self.kernel_size, self.dilation, self.padding, self.stride)
        if self.is_depthwise_conv:
            patches = patches.reshape(batch * channels, area, positions)
            weights = self.weight.reshape(1, channels, area).broadcast((batch, channels, area))
            weights = weights.reshape(batch * channels, 1, area)
        else:
            patches = patches.reshape(batch, channels * area, positions)
            weights = self.weight.reshape(1, self.out_channels, channels * area)
            weights = weights.broadcast((batch, self.out_channels, channels * area))
        output = nn.bmm(weights, patches).reshape(batch, self.out_channels, out_h, out_w)
        if self.bias is not None:
            output = output + self.bias.reshape(1, -1, 1, 1)
        return output


class PointwiseConv2d(Conv2d):
    """对 NCHW 的每个位置做独立的通道矩阵乘法，保留标准 1×1 卷积参数。"""

    def __init__(self, in_channels, out_channels, bias=True, ordered=False):
        super().__init__(in_channels, out_channels, 1, bias=bias, ordered=ordered)

    def execute(self, x):
        """输入 (N, Cin, H, W)，输出 (N, Cout, H, W)。"""
        if self.ordered:
            return super().execute(x)
        batch, channels, height, width = x.shape
        # 相同权重作用在每张图上。CUDA bmm 可直接调用 Jittor 的 cuBLAS 实现。
        pixels = x.reshape(batch, channels, height * width)
        matrix = self.weight.reshape(1, self.out_channels, self.in_channels)
        matrix = matrix.broadcast((batch, self.out_channels, self.in_channels))
        output = nn.bmm(matrix, pixels).reshape(batch, self.out_channels, height, width)
        if self.bias is not None:
            output = output + self.bias.reshape(1, -1, 1, 1)
        return output


class GlobalAvgPool2d(nn.Module):
    """将 FP32 NCHW 的空间维归约为 1×1，用于固定顺序前向。"""

    def execute(self, x):
        return ordered_fp32.spatial_mean(x)


class LayerNorm2d(jt.Module):
    """独立归一化每个 NCHW 空间位置的 C 个通道，保留输入形状。

    输入为浮点张量，常用 FP32。weight、bias 均为长度 C 的可训练参数。
    例如 LayerNorm2d(32) 接收 (N, 32, H, W) 的特征。
    """

    def __init__(self, channels, eps=1e-6, ordered=False):
        super().__init__()
        self.weight = jt.ones((channels,), dtype="float32")
        self.bias = jt.zeros((channels,), dtype="float32")
        self.eps = eps
        self.ordered = ordered

    def execute(self, x):
        """使用总体方差和 Jittor 原生自动微分。"""
        if x.ndim != 4 or x.shape[1] != self.weight.shape[0]:
            raise ValueError(f"LayerNorm2d: 预期 NCHW 且 C={self.weight.shape[0]}，实际 {x.shape}")
        if self.ordered:
            return ordered_fp32.channel_normalization(x, self.weight, self.bias, self.eps)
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
