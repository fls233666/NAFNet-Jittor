"""在独立 Jittor CUDA 进程中测量 NAFNetLocal。"""

import os
from pathlib import Path
import sys
import time

STARTUP = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jittor as jt
import numpy as np

from nafnet_jt.checkpoint import load_weights
from nafnet_jt.losses import PSNRLoss
from nafnet_jt.models import NAFNetLocal
from nafnet_jt.runtime import configure_cuda
from nafnet_jt.training import AdamW, active_gradients, gradient_l2_norm
from tools.benchmark_core import run_case


def device_array(array):
    """在计时前迁移至 GPU，乘两倍精确还原此实验的 FP32 随机数组。"""
    # jt.array 由主机构造，先执行一个 GPU 算子以物化设备端输入。
    value = (jt.array(array * np.float32(0.5)) * 2).stop_grad()
    value.sync(True, False)
    return value


def prepare(mode, image, target, weights, config):
    """返回已加载共享权重的训练或推理一步，以及设备同步与结果校验。"""
    arch = os.environ.get("NAFNET_JITTOR_CUDA_ARCH")
    runtime = configure_cuda(int(arch) if arch else None)
    if "torch" in sys.modules:
        raise RuntimeError("Benchmark 进程加载了 PyTorch")
    jt.set_global_seed(config["seed"])
    model = load_weights(NAFNetLocal(), weights)
    parameters = model.parameters()
    runtime["parameter_count"] = sum(parameter.numel() for parameter in parameters)
    runtime["parameter_bytes"] = runtime["parameter_count"] * np.dtype(np.float32).itemsize
    runtime["sync_run"] = jt.flags.sync_run
    runtime["submit"] = "Var.sync(False, False) or jt.sync_all(False)"
    inputs = device_array(image)
    if mode == "inference":
        model.eval()

        def operation():
            with jt.no_grad():
                result = model(inputs)
                result.sync(False, False)
                return result
    else:
        model.train()
        targets = device_array(target)
        options = dict(config["training"])
        clip_norm = options.pop("grad_clip_norm")
        optimizer = AdamW(parameters, **options)
        criterion = PSNRLoss()

        def operation():
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            optimizer.backward(loss)
            gradients = active_gradients(optimizer)
            coefficient = (clip_norm / (gradient_l2_norm(gradients) + 1e-6)).minimum(1.0)
            for grad in gradients:
                grad.update(grad * coefficient)
            optimizer.step()
            jt.sync_all(False)
            return loss

    def validate(result):
        values = result.numpy()
        shape = image.shape if mode == "inference" else (1,)
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"{mode}: 预期有限的 FP32 {shape}，实际 {values.shape} {values.dtype}")

    return operation, lambda: jt.sync_all(True), validate, runtime


if __name__ == "__main__":
    run_case("jittor", prepare, STARTUP)
