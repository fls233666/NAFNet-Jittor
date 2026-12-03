"""严格加载 NAFNet 的 FP32 参数数组。"""

from collections.abc import Mapping
from dataclasses import asdict
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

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


def _save_new(payload, path):
    # 先完整落盘，再通过硬链接发布。已有文件在重试或并发写入时会报错。
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / "checkpoint.pkl"
        jt.save(payload, str(staging))
        with staging.open("rb") as stream:
            os.fsync(stream.fileno())
        path.hardlink_to(staging)


def save_training_checkpoint(directory, model, optimizer, schedule, step, cursor, config):
    """分别保存 FP32 模型权重和包含优化器、LR、游标及随机状态的断点。"""
    if optimizer.n_step != step:
        raise ValueError(f"训练断点步数不一致 {optimizer.n_step} / {step}")
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / f"weights_step_{step:06d}.pkl"
    state_path = directory / f"training_step_{step:06d}.pkl"
    if weights_path.exists() or state_path.exists():
        raise FileExistsError(f"{directory}: 第 {step} 步 checkpoint 已存在")

    model_state = model.state_dict(to="numpy")
    group = optimizer.param_groups[0]
    parameters = dict(model.named_parameters())
    moments = {
        name: {"m": first.numpy(), "v": second.numpy(), "step": clock}
        for name, first, second, clock in zip(
            parameters, group["m"], group["values"], optimizer.parameter_steps, strict=True)
    }
    payload = dict(
        version=1, model=model_state, optimizer=dict(step=optimizer.n_step, moments=moments),
        scheduler=dict(settings=asdict(schedule), update=step, lr=optimizer.lr),
        step=step, cursor=cursor, config=config,
        random=dict(python=random.getstate(), numpy=np.random.get_state(),
                    jittor_seed=config["experiment"]["seed"], next_update=step + 1),
    )
    _save_new(model_state, weights_path)
    _save_new(payload, state_path)
    return state_path


def restore_training_checkpoint(path, model, optimizer, schedule, config):
    """从可信训练断点恢复完整状态并返回已完成 step 和 sample plan 游标。"""
    payload = jt.load(str(path))
    if not isinstance(payload, Mapping) or payload.get("version") != 1:
        raise ValueError(f"{path}: 预期本项目的训练 checkpoint v1")
    for key in ("experiment", "model", "data", "train"):
        if payload["config"][key] != config[key]:
            raise ValueError(f"{path}: 续训配置中的 {key} 与原运行不一致")
    step, cursor = payload["step"], payload["cursor"]
    scheduler, saved_optimizer, random_state = payload["scheduler"], payload["optimizer"], payload["random"]
    if (not 1 <= step <= config["train"]["total_steps"] or cursor != step
            or scheduler != dict(settings=asdict(schedule), update=step, lr=schedule.lr_at(step))
            or saved_optimizer["step"] != step or random_state["next_update"] != step + 1
            or random_state["jittor_seed"] != config["experiment"]["seed"]):
        raise ValueError(f"{path}: optimizer step、LR 或 sample plan 游标不一致")
    parameters = dict(model.named_parameters())
    moments = saved_optimizer["moments"]
    if moments.keys() != parameters.keys():
        raise ValueError(f"{path}: 优化器状态的参数名与模型不一致")
    for name, parameter in parameters.items():
        moment = moments[name]
        if not 0 <= moment["step"] <= step:
            raise ValueError(f"{path}/{name}: AdamW step 无效 {moment['step']}")
        for key in ("m", "v"):
            value = moment[key]
            if (value.shape != tuple(parameter.shape) or str(value.dtype) != str(parameter.dtype)
                    or not np.isfinite(value).all() or (key == "v" and (value < 0).any())):
                raise ValueError(f"{path}/{name}/{key}: AdamW 状态的 shape、dtype 或值无效")
    assign_parameters(model, payload["model"], path)
    group = optimizer.param_groups[0]
    for index, name in enumerate(parameters):
        moment = moments[name]
        group["m"][index].assign(jt.array(moment["m"]).stop_grad())
        group["values"][index].assign(jt.array(moment["v"]).stop_grad())
        optimizer.parameter_steps[index] = moment["step"]
    optimizer.n_step = step
    optimizer.lr = scheduler["lr"]
    optimizer.zero_grad()
    jt.set_global_seed(random_state["jittor_seed"])
    random.setstate(random_state["python"])
    np.random.set_state(random_state["numpy"])
    jt.sync_all(True)
    return step, cursor
