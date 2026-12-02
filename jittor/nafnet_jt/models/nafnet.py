# 网络结构改编自 megvii-research/NAFNet。
# Copyright (c) 2022 megvii-model. All Rights Reserved. 许可证见 pytorch/LICENSE。
"""NAFBlock、NAFNet 与 GoPro 使用的 NAFNetLocal。"""

import jittor as jt
from jittor import nn

from . import ordered_fp32
from .local_arch import LocalAvgPool2d
from .ops import Conv2d, GlobalAvgPool2d, LayerNorm2d, PointwiseConv2d, SimpleGate


class NAFBlock(nn.Module):
    """对 (N, C, H, W) 浮点特征应用两条残差分支，输出形状不变。"""

    def __init__(self, channels, dw_expand=2, ffn_expand=2, drop_out_rate=0.0, ordered=False):
        super().__init__()
        self.ordered = ordered
        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand
        self.conv1 = PointwiseConv2d(channels, dw_channels, ordered=ordered)
        self.conv2 = Conv2d(dw_channels, dw_channels, 3, padding=1, groups=dw_channels, ordered=ordered)
        self.conv3 = PointwiseConv2d(dw_channels // 2, channels, ordered=ordered)
        self.sca = nn.Sequential(
            GlobalAvgPool2d() if ordered else nn.AdaptiveAvgPool2d(1),
            PointwiseConv2d(dw_channels // 2, dw_channels // 2, ordered=ordered),
        )
        self.sg = SimpleGate()
        self.conv4 = PointwiseConv2d(channels, ffn_channels, ordered=ordered)
        self.conv5 = PointwiseConv2d(ffn_channels // 2, channels, ordered=ordered)
        self.norm1 = LayerNorm2d(channels, ordered=ordered)
        self.norm2 = LayerNorm2d(channels, ordered=ordered)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate else nn.Identity()
        # Jittor 会注册模块属性上的 Var。零系数让两条残差分支从恒等映射起步。
        self.beta = jt.zeros((1, channels, 1, 1), dtype="float32")
        self.gamma = jt.zeros((1, channels, 1, 1), dtype="float32")

    def execute(self, inp):
        """先执行深度卷积和通道注意力，再执行前馈分支。"""
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = ordered_fp32.add_scaled_residual(x, inp, self.beta) if self.ordered else inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        if self.ordered:
            return ordered_fp32.add_scaled_residual(x, y, self.gamma)
        return y + x * self.gamma


class NAFNet(nn.Module):
    """编码器/解码器接收 RGB FP32 [0,1] NCHW，输出同尺寸的原始浮点值。

    enc_blk_nums 和 dec_blk_nums 指定每级 NAFBlock 数量，二者级数相同。
    默认结构为 GoPro-width32，宽度、级数和块数可用于构造更小的测试模型。
    """

    def __init__(self, img_channel=3, width=32, middle_blk_num=1,
                 enc_blk_nums=(1, 1, 1, 28), dec_blk_nums=(1, 1, 1, 1), ordered=False):
        super().__init__()
        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError(f"NAFNet: 编解码级数必须一致，实际 {enc_blk_nums} / {dec_blk_nums}")
        self.ordered = ordered
        self.intro = Conv2d(img_channel, width, 3, padding=1, ordered=ordered)
        self.ending = Conv2d(width, img_channel, 3, padding=1, ordered=ordered)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        channels = width
        for blocks in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(channels, ordered=ordered) for _ in range(blocks)]))
            self.downs.append(Conv2d(channels, channels * 2, 2, stride=2, ordered=ordered))
            channels *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(channels, ordered=ordered) for _ in range(middle_blk_num)])
        for blocks in dec_blk_nums:
            self.ups.append(nn.Sequential(
                PointwiseConv2d(channels, channels * 2, bias=False, ordered=ordered), nn.PixelShuffle(2),
            ))
            channels //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(channels, ordered=ordered) for _ in range(blocks)]))
        self.padder_size = 2 ** len(self.encoders)

    def check_image_size(self, x):
        """仅在 NCHW 的右侧和下侧加零，使 H/W 可整除总下采样倍率。"""
        height, width = x.shape[-2:]
        pad_h = -height % self.padder_size
        pad_w = -width % self.padder_size
        return nn.pad(x, (0, pad_w, 0, pad_h)) if pad_h or pad_w else x

    def execute(self, inp):
        """例如输入 (1, 3, 79, 113) 时补到 80×128，最后裁回 79×113。"""
        if self.ordered and (self.training or not jt.flags.no_grad or not jt.flags.use_cuda
                             or str(inp.dtype) != "float32"):
            raise ValueError("固定累加顺序前向要求 CUDA FP32、eval() 和 no_grad()")
        height, width = inp.shape[-2:]
        padded = self.check_image_size(inp)
        x = self.intro(padded)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)

        x = self.middle_blks(x)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            x = up(x)
            x = decoder(x + skip)

        prediction = self.ending(x) + padded
        return prediction[:, :, :height, :width]


class NAFNetLocal(NAFNet):
    """以固定 train_size 标定局部 SCA 池化的 NAFNet，输入输出同 NAFNet。

    官方 GoPro 的 train_size 为 (1, 3, 256, 256)。实际训练裁剪可独立设置。
    fast_imp=False 使用精确池化。
    """

    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        super().__init__(*args, **kwargs)
        if fast_imp:
            raise ValueError("NAFNetLocal 当前支持精确模式 fast_imp=False")
        if len(train_size) != 4 or min(train_size) < 1 or train_size[1] != self.intro.in_channels:
            raise ValueError(f"NAFNetLocal: 预期正尺寸 NCHW 且 C={self.intro.in_channels}，实际 {train_size}")
        self.train_size = tuple(train_size)
        self.fast_imp = fast_imp
        train_h, train_w = train_size[-2:]
        base_h, base_w = train_h * 3 // 2, train_w * 3 // 2
        self.base_size = (base_h, base_w)
        padded_h = train_h + (-train_h % self.padder_size)
        padded_w = train_w + (-train_w % self.padder_size)

        # 官方用一次参考前向记录各级特征尺寸。尺寸仅由 padding 和下采样倍率决定。
        stages = [*self.encoders, self.middle_blks, *self.decoders]
        levels = list(range(len(self.encoders) + 1))
        levels.extend(reversed(range(len(self.decoders))))
        for stage, level in zip(stages, levels):
            feature_h = padded_h // (2 ** level)
            feature_w = padded_w // (2 ** level)
            window = (feature_h * base_h // train_h, feature_w * base_w // train_w)
            for block in stage:
                block.sca.add_module("0", LocalAvgPool2d(window, ordered=self.ordered))
