"""用固定归约顺序复验 NAFNet 的 CUDA FP32 前向。

归约和前缀和分组依据 PyTorch 2.7 的 CUDA Reduce.cuh 和 ScanUtils.cuh。这里使用 Jittor 的 jt.code，
与常规前向共享模型参数。调用方在 eval/no-grad 模式下使用。
"""

import jittor as jt


def convolution(x, weight, bias, stride, padding, depthwise=False):
    """按 C、H、W 顺序累加 FP32，返回 (N, Cout, Hout, Wout) CUDA 张量。"""
    batch, _, height, width = x.shape
    channels_out, _, kernel_h, kernel_w = weight.shape
    stride_h, stride_w = stride
    pad_h, pad_w = padding
    out_h = (height + 2 * pad_h - kernel_h) // stride_h + 1
    out_w = (width + 2 * pad_w - kernel_w) // stride_w + 1
    inputs = [x, weight, bias] if bias is not None else [x, weight]
    bias_value = "in2_p[channel_out]" if bias is not None else "0.0f"
    # 普通卷积完成乘加后再加偏置。参考深度卷积从偏置起累加。
    return jt.code([batch, channels_out, out_h, out_w], "float32", inputs, cuda_src=f"""
    __global__ static void ordered_conv(@ARGS_DEF) {{
        @PRECALC
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= out_shape0 * out_shape1 * out_shape2 * out_shape3) return;
        const int col = i % out_shape3;
        const int row = i / out_shape3 % out_shape2;
        const int channel_out = i / (out_shape3 * out_shape2) % out_shape1;
        const int batch = i / (out_shape3 * out_shape2 * out_shape1);
        constexpr bool depthwise = {str(depthwise).lower()};
        const float bias = {bias_value};
        float total = depthwise ? bias : 0.0f;
        for (int ci = 0; ci < in1_shape1; ++ci) {{
            const int channel = depthwise ? channel_out : ci;
            for (int r = 0; r < {kernel_h}; ++r) {{
                for (int s = 0; s < {kernel_w}; ++s) {{
                    const int y = row * {stride_h} + r - {pad_h};
                    const int x = col * {stride_w} + s - {pad_w};
                    if (y >= 0 && y < in0_shape2 && x >= 0 && x < in0_shape3) {{
                        total = __fmaf_rn(@in0(batch, channel, y, x), @in1(channel_out, ci, r, s), total);
                    }}
                }}
            }}
        }}
        out_p[i] = depthwise ? total : __fadd_rn(total, bias);
    }}
    const int size = out_shape0 * out_shape1 * out_shape2 * out_shape3;
    ordered_conv<<<(size + 255) / 256, 256>>>(@ARGS);
    """)


def _floor_power_of_two(size):
    return 1 << (size.bit_length() - 1)


def _reduction_block(fast_extent, slow_extent, max_threads):
    # 连续轴映射到块的 x 维。参考 FP32 CUDA 归约最多使用 512 个线程。
    fast = min(_floor_power_of_two(fast_extent), 32, max_threads)
    slow = min(_floor_power_of_two(slow_extent), max_threads // fast)
    fast = min(_floor_power_of_two(fast_extent), max_threads // slow)
    return fast, slow


def channel_normalization(x, weight, bias, eps):
    """归一化 FP32 NCHW 的每个空间位置，返回同 shape 的 CUDA 张量。"""
    batch, channels, height, width = x.shape
    plane = height * width
    vector_width = next(size for size in (4, 2, 1) if plane % size == 0)
    _, block_height = _reduction_block(batch * plane // vector_width, channels, 512 // vector_width)
    lanes = block_height if channels >= min(block_height * 16, 256) else 1

    def reduce_channels(center=None):
        inputs = [x] if center is None else [x, center]
        square = "" if center is None else """
                    term = __fsub_rn(term, in1_p[i]);
                    term = __fmul_rn(term, term);"""
        # 每个线程负责交错的四组和，再按二叉树合并通道分组。
        return jt.code([batch, 1, height, width], "float32", inputs, cuda_src=f"""
        __global__ static void channel_mean(@ARGS_DEF) {{
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            const int plane = in0_shape2 * in0_shape3;
            if (i >= out_shape0 * plane) return;
            const int base = (i / plane) * in0_shape1 * plane + i % plane;
            constexpr int lanes = {lanes};
            float partial[lanes];
            for (int lane = 0; lane < lanes; ++lane) {{
                float sums[4] = {{}};
                for (int ch = lane; ch < in0_shape1; ch += lanes) {{
                    float term = in0_p[base + ch * plane];{square}
                    sums[(ch / lanes) % 4] += term;
                }}
                partial[lane] = ((sums[0] + sums[1]) + sums[2]) + sums[3];
            }}
            for (int step = lanes / 2; step > 0; step /= 2)
                for (int lane = 0; lane < step; ++lane) partial[lane] += partial[lane + step];
            out_p[i] = partial[0] * {1 / channels:.16e}f;
        }}
        const int size = out_shape0 * out_shape2 * out_shape3;
        channel_mean<<<(size + 255) / 256, 256>>>(@ARGS);
        """)

    mean = reduce_channels()
    variance = reduce_channels(mean)
    return jt.code(x.shape, "float32", [x, mean, variance, weight, bias], cuda_src=f"""
    __global__ static void normalize_channels(@ARGS_DEF) {{
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= out_shape0 * out_shape1 * out_shape2 * out_shape3) return;
        const int plane = out_shape2 * out_shape3;
        const int channel = i / plane % out_shape1;
        const int moment = (i / (plane * out_shape1)) * plane + i % plane;
        const float std = __fsqrt_rn(in2_p[moment] + {eps:.16e}f);
        const float normalized = __fdiv_rn(in0_p[i] - in1_p[moment], std);
        out_p[i] = __fadd_rn(__fmul_rn(normalized, in3_p[channel]), in4_p[channel]);
    }}
    const int size = out_shape0 * out_shape1 * out_shape2 * out_shape3;
    normalize_channels<<<(size + 255) / 256, 256>>>(@ARGS);
    """)


def spatial_mean(x):
    """用固定 FP32 加法顺序将 NCHW 全局池化为 (N, C, 1, 1)。"""
    batch, channels, height, width = x.shape
    plane = height * width
    vectorize = plane > 128
    block_width, block_height = _reduction_block(plane // 4 if vectorize else plane, batch * channels, 512)
    per_thread = (plane + block_width - 1) // block_width
    use_block_height = per_thread >= min(block_height * 16, 256)
    threads = block_width * block_height if use_block_height else block_width
    # 连续位置先按向量分组，再合并线程块的各行与行内部分和。
    return jt.code([batch, channels, 1, 1], "float32", [x], cuda_src=f"""
    __global__ static void mean_pool(@ARGS_DEF) {{
        const int plane_index = blockIdx.x, lane = threadIdx.x;
        const int plane = in0_shape2 * in0_shape3;
        const float* data = in0_p + plane_index * plane;
        constexpr int threads = {threads}, block_width = {block_width};
        float sums[4] = {{}};
        if ({str(vectorize).lower()}) {{
            const int misalignment = ((uintptr_t)data / sizeof(float)) % 4;
            const int head = misalignment ? 4 - misalignment : 0;
            if (lane < head) sums[0] = data[lane];
            const int groups = (plane - head) / 4;
            for (int k = lane; k < groups; k += threads)
                for (int j = 0; j < 4; ++j) sums[j] += data[head + 4 * k + j];
            const int tail = head + 4 * groups + lane;
            if (tail < plane) sums[0] += data[tail];
        }} else {{
            for (int k = lane; k < plane; k += threads) sums[(k / threads) % 4] += data[k];
        }}
        __shared__ float partial[threads];
        partial[lane] = ((sums[0] + sums[1]) + sums[2]) + sums[3];
        __syncthreads();
        for (int step = threads / 2; step >= block_width; step /= 2) {{
            if (lane < step) partial[lane] += partial[lane + step];
            __syncthreads();
        }}
        for (int step = block_width / 2; step >= 32; step /= 2) {{
            if (lane < step) partial[lane] += partial[lane + step];
            __syncthreads();
        }}
        for (int step = 1; step < min(block_width, 32); step *= 2) {{
            if (lane < 32 && lane % (step * 2) == 0 && lane + step < block_width)
                partial[lane] += partial[lane + step];
            __syncthreads();
        }}
        if (lane == 0) out_p[plane_index] = partial[0] * {1 / plane:.16e}f;
    }}
    mean_pool<<<out_shape0 * out_shape1, {threads}>>>(@ARGS);
    """)


def add_scaled_residual(x, inp, scale):
    """先舍入 FP32 残差乘积，再与原 NCHW 特征相加。"""
    return jt.code(x.shape, "float32", [x, inp, scale], cuda_src="""
    __global__ static void add_residual(@ARGS_DEF) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= out_shape0 * out_shape1 * out_shape2 * out_shape3) return;
        const int channel = i / (out_shape2 * out_shape3) % out_shape1;
        out_p[i] = __fadd_rn(in1_p[i], __fmul_rn(in0_p[i], in2_p[channel]));
    }
    const int size = out_shape0 * out_shape1 * out_shape2 * out_shape3;
    add_residual<<<(size + 255) / 256, 256>>>(@ARGS);
    """)


def integral_image(x):
    """先沿宽、再沿高做 FP32 累积和，返回同尺寸 NCHW CUDA 张量。"""
    batch, channels, height, width = x.shape
    row_count = batch * channels * height
    log_width = (width - 1).bit_length()
    log_rows = (row_count - 1).bit_length()
    threads_x = 1 << min(9, max(4, (9 + log_width - log_rows) // 2))
    rows_per_block = 512 // threads_x
    # 水平扫描在每个分块中用 Sklansky 前缀树，之后传递块末端和。
    horizontal = jt.code(x.shape, "float32", [x], cuda_src=f"""
    __global__ static void horizontal_scan(@ARGS_DEF) {{
        constexpr int tile = {2 * threads_x};
        __shared__ float tiles[1024];
        float* partial = tiles + threadIdx.y * tile;
        const int row = blockIdx.x * blockDim.y + threadIdx.y;
        const int lane = threadIdx.x;
        const bool valid = row < in0_shape0 * in0_shape1 * in0_shape2;
        const int width = in0_shape3;
        float carry = 0.0f;
        for (int start = 0; start < width; start += tile) {{
            const int first = start + lane;
            const int second = first + blockDim.x;
            partial[lane] = valid && first < width ? in0_p[row * width + first] : 0.0f;
            partial[lane + blockDim.x] = valid && second < width ? in0_p[row * width + second] : 0.0f;
            if (lane == 0) partial[0] += carry;
            __syncthreads();
            for (int step = 1; step < tile; step *= 2) {{
                const int midpoint = (lane / step) * (2 * step) + step;
                partial[midpoint + lane % step] += partial[midpoint - 1];
                __syncthreads();
            }}
            if (valid && first < width) out_p[row * width + first] = partial[lane];
            if (valid && second < width) out_p[row * width + second] = partial[lane + blockDim.x];
            carry = partial[tile - 1];
            __syncthreads();
        }}
    }}
    const dim3 threads({threads_x}, {rows_per_block});
    horizontal_scan<<<{(row_count + rows_per_block - 1) // rows_per_block}, threads>>>(@ARGS);
    """)
    # 垂直扫描为每列保留一条从上到下的求和链。
    return jt.code(x.shape, "float32", [horizontal], cuda_src="""
    __global__ static void vertical_scan(@ARGS_DEF) {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        const int width = in0_shape3;
        if (index >= in0_shape0 * in0_shape1 * width) return;
        const int base = index / width * in0_shape2 * width + index % width;
        float total = 0.0f;
        for (int y = 0; y < in0_shape2; ++y) {
            const int position = base + y * width;
            total += in0_p[position];
            out_p[position] = total;
        }
    }
    const int columns = in0_shape0 * in0_shape1 * in0_shape3;
    vertical_scan<<<(columns + 255) / 256, 256>>>(@ARGS);
    """)
