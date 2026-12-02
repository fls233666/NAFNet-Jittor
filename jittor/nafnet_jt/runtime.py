"""为入口配置本机 Jittor CUDA 环境，模型本身也可在 CPU 构建。"""

import os
import re

import jittor as jt


def configure_cuda(cuda_arch=None):
    """启用 FP32 CUDA，可为 Jittor 1.3.11 指定进程内的 JIT 架构。

    cuda_arch 为整数，例如 Blackwell 12.0 对应 120。调用后再构造模型。
    """
    if not jt.has_cuda:
        raise RuntimeError("Jittor CUDA 不可用，请检查 nvcc 和 WSL CUDA 库路径")
    default_archs = list(jt.flags.cuda_archs)
    if cuda_arch is not None and default_archs != [cuda_arch]:
        # 已安装的 Jittor 将高于 90 的架构截到 90。nvcc 12.8 支持 sm_120。
        flags = re.sub(r"(?:^|\s+)-(?:arch=compute_|code=sm_)\d+\b", "", jt.flags.nvcc_flags)
        jt.flags.cuda_archs = [cuda_arch]
        jt.flags.nvcc_flags = f"{flags} -arch=compute_{cuda_arch} -code=sm_{cuda_arch}"
    jt.flags.use_cuda = 1
    jt.flags.amp_level = 0
    jt.flags.amp_reg = 0
    return {
        "jittor": jt.__version__,
        "module": jt.__file__,
        "use_cuda": jt.flags.use_cuda,
        "detected_jit_archs": default_archs,
        "active_jit_archs": list(jt.flags.cuda_archs),
        "nvcc_path": jt.flags.nvcc_path,
        "amp_level": jt.flags.amp_level,
        "amp_reg": jt.flags.amp_reg,
        "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "conv_opt": os.environ.get("conv_opt"),
        "use_cutt": jt.compile_extern.use_cutt,
        "use_cutlass": jt.compile_extern.use_cutlass,
        "cache_path": jt.flags.cache_path,
    }
