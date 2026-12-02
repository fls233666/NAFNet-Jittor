"""严格加载 NAFNet 的 FP32 参数数组。"""

from collections.abc import Mapping

import jittor as jt
import numpy as np


def assign_parameters(model, arrays, source):
    """验证名称、shape、dtype 与有限性，再复制已注册的参数。"""
    parameters = dict(model.named_parameters())
    actual = set(arrays)
    missing = sorted(parameters.keys() - actual)
    extra = sorted(actual - parameters.keys())
    if missing or extra:
        raise ValueError(f"{source}: 参数缺失 {missing}，额外 {extra}")
    for name, parameter in parameters.items():
        value = arrays[name]
        if (not isinstance(value, np.ndarray) or value.shape != tuple(parameter.shape)
                or str(value.dtype) != str(parameter.dtype)):
            raise ValueError(f"{source}/{name}: 预期 {parameter.shape} {parameter.dtype}，"
                             f"实际 {getattr(value, 'shape', None)} {getattr(value, 'dtype', type(value))}")
        if not np.isfinite(value).all():
            raise ValueError(f"{source}/{name}: 参数包含 NaN 或 Inf")
    for name, parameter in parameters.items():
        parameter.assign(jt.array(arrays[name]))


def load_weights(model, path):
    """从本项目可信的 Jittor .pkl 文件恢复模型参数。"""
    arrays = jt.load(str(path))
    if not isinstance(arrays, Mapping):
        raise ValueError(f"{path}: 预期参数字典，实际 {type(arrays)}")
    # 部分 Jittor 版本会将框架自身保存的数组反序列化为 Var。
    arrays = {name: value.numpy() if isinstance(value, jt.Var) else value
              for name, value in arrays.items()}
    assign_parameters(model, arrays, path)
    return model
