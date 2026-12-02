# 局部池化规则改编自 megvii-research/NAFNet。
# Copyright (c) 2022 megvii-model. All Rights Reserved. 许可证见 pytorch/LICENSE。
"""NAFNetLocal 的精确滑窗平均池化。"""

from jittor import nn

from . import ordered_fp32


class LocalAvgPool2d(nn.Module):
    """使用固定 (height, width) 窗口池化任意浮点 NCHW 特征。

    两个维度都被覆盖时返回 (N, C, 1, 1)。其余情况逐维截断窗口，
    返回滑窗均值。auto_pad=True 时复制边缘，使输出与输入形状一致。
    """

    def __init__(self, kernel_size, auto_pad=True, ordered=False):
        super().__init__()
        if len(kernel_size) != 2 or min(kernel_size) < 1:
            raise ValueError(f"LocalAvgPool2d: 窗口须为两个正整数，实际 {kernel_size}")
        self.kernel_size = tuple(kernel_size)
        self.auto_pad = auto_pad
        self.ordered = ordered

    def execute(self, x):
        """例如窗口 (6, 4) 池化 (1, 2, 5, 9) 时，窗口截断至 (5, 4)。"""
        height, width = x.shape[-2:]
        kernel_h, kernel_w = self.kernel_size
        if kernel_h >= height and kernel_w >= width:
            if self.ordered:
                return ordered_fp32.spatial_mean(x)
            # 分两次归约可缩短 FP32 求和链，尤其是靠近局部窗口上界的输入。
            row_mean = x.mean(dim=3, keepdims=True)
            return row_mean.mean(dim=2, keepdims=True)

        kernel_h = min(height, kernel_h)
        kernel_w = min(width, kernel_w)
        # 积分图的左边、上边加零，滑窗总和可用四角差分直接得到。
        integral = ordered_fp32.integral_image(x) if self.ordered else x.cumsum(dim=3).cumsum(dim=2)
        integral = nn.pad(integral, (1, 0, 1, 0))
        top_left = integral[:, :, :-kernel_h, :-kernel_w]
        top_right = integral[:, :, :-kernel_h, kernel_w:]
        bottom_left = integral[:, :, kernel_h:, :-kernel_w]
        bottom_right = integral[:, :, kernel_h:, kernel_w:]
        window_sum = bottom_right + top_left - top_right - bottom_left
        area = kernel_h * kernel_w
        pooled = window_sum * (1.0 / area) if self.ordered else window_sum / area
        if not self.auto_pad:
            return pooled

        pad_h = height - pooled.shape[2]
        pad_w = width - pooled.shape[3]
        # 差为奇数时，官方把额外的一个像素放在右侧或下侧。
        padding = (pad_w // 2, (pad_w + 1) // 2, pad_h // 2, (pad_h + 1) // 2)
        return nn.pad(pooled, padding, mode="replicate")
