"""单次训练更新及与官方 NAFNet 一致的余弦学习率。"""

from dataclasses import dataclass
import math
import time

import jittor as jt
import numpy as np


@dataclass(frozen=True)
class CosineSchedule:
    """第 1 次更新使用初始 LR，第 t 次更新使用余弦曲线的 t−1 位置。"""

    base_lr: float
    t_max: int
    eta_min: float

    def lr_at(self, update):
        """返回从 1 开始的 optimizer update 对应的学习率。"""
        if not 1 <= update <= self.t_max + 1:
            raise ValueError(f"CosineSchedule: update {update} 超出 [1, {self.t_max + 1}]")
        phase = math.pi * (update - 1) / self.t_max
        return self.eta_min + (self.base_lr - self.eta_min) * (1 + math.cos(phase)) / 2


class AdamW(jt.optim.AdamW):
    """使用 Jittor 原生 AdamW，以参数的有效更新数做 bias correction。

    固定图 NAFNet 的参数均参与反向。若参数没有梯度，应在该次反向前
    用 stop_grad() 将它标记为非活动参数。Jittor 的 grad 会把未连通的
    参数梯度补成零，因此调用方应显式冻结不参与的参数。
    """

    def __init__(self, parameters, *, lr, betas, eps, weight_decay):
        super().__init__(list(parameters), lr, eps=eps, betas=tuple(betas), weight_decay=weight_decay)
        self.parameter_steps = [0] * len(self.param_groups[0]["params"])
        self._ready = False

    def zero_grad(self):
        """开始新的有效 batch。"""
        super().zero_grad()
        self._ready = False

    def backward(self, loss):
        """复用 Jittor 原生梯度累积，保留 optimizer update 时钟。"""
        completed = self.n_step
        super().backward(loss)
        self.n_step = completed
        self._ready = True

    def step(self):
        """已有反向梯度时更新一次，每个参数的时钟独立推进。"""
        if not self._ready:
            raise RuntimeError("AdamW.step 需要先调用 backward")
        group = self.param_groups[0]
        steps = {}
        for index, parameter in enumerate(group["params"]):
            if not parameter.is_stop_grad():
                clock = self.parameter_steps[index] + 1
                steps.setdefault(clock, []).append(index)
        completed = self.n_step
        try:
            if len(steps) == 1:
                self.n_step = next(iter(steps))
                super().step()
            elif steps:
                # 只有冻结再解冻才会走到这里。原生 AdamW 每次接受一个 bias correction 步数。
                for clock, indices in steps.items():
                    self.n_step = clock
                    self.param_groups = [
                        {key: [values[i] for i in indices] for key, values in group.items()}
                    ]
                    super().step()
        finally:
            self.param_groups = [group]
            self.n_step = completed
            self.zero_grad()
        for clock, indices in steps.items():
            for index in indices:
                self.parameter_steps[index] = clock
        self.n_step += 1


def active_gradients(optimizer):
    """取得当前更新中参与训练的梯度。"""
    group = optimizer.param_groups[0]
    return [grad for param, grad in zip(group["params"], group.get("grads", ()))
            if not param.is_stop_grad()]


def gradient_l2_norm(gradients):
    """与 PyTorch 一样先求各参数的 L2 范数，再合并为设备标量。"""
    norms = jt.concat([jt.norm(grad.flatten(), 2, eps=0.0) for grad in gradients])
    return jt.norm(norms, 2, eps=0.0)


def clip_gradients(optimizer, max_norm):
    """以 FP32 计算全局 L2 范数，返回裁剪前后的实际测量值。"""
    gradients = active_gradients(optimizer)
    if not gradients:
        return 0.0, 0.0
    before = float(gradient_l2_norm(gradients).item())
    if not math.isfinite(before):
        raise ValueError(f"梯度 L2 范数非有限 {before}")
    if max_norm is None or before + 1e-6 <= max_norm:
        return before, before
    coefficient = max_norm / (before + 1e-6)
    for grad in gradients:
        grad.update(grad * coefficient)
    return before, float(gradient_l2_norm(gradients).item())


def microbatch_seed(seed, update, micro_step):
    """由全局 seed 和位置确定 Jittor 随机流，续训时可重建同一位置。"""
    sequence = np.random.SeedSequence([seed, update, micro_step])
    return int(sequence.generate_state(1)[0]) & 0x7FFFFFFF


def train_update(model, optimizer, criterion, batches, lr, grad_clip_norm, seed, update, *, snapshot=None):
    """完成一轮反向和单次 AdamW，按有效样本数归一化 microbatch。"""
    sample_count = sum(blurred.shape[0] for blurred, _ in batches)
    if not sample_count:
        raise ValueError("训练 update 的样本数为零")
    optimizer.lr = lr
    optimizer.zero_grad()
    loss_sum = 0.0
    if snapshot is not None:
        parameters = dict(model.named_parameters())
        initial = {name: param.numpy().copy() for name, param in parameters.items()}
        outputs = []
    started = time.perf_counter()
    for index, (blurred, sharp) in enumerate(batches):
        jt.set_seed(microbatch_seed(seed, update, index))
        image = jt.array(blurred).stop_grad()
        target = jt.array(sharp).stop_grad()
        prediction = model(image)
        loss = criterion(prediction, target)
        weight = blurred.shape[0] / sample_count
        value = float(loss.item())
        if not math.isfinite(value):
            raise ValueError(f"第 {update} 步 microbatch {index + 1} 的 Loss 非有限 {value}")
        loss_sum += value * weight
        optimizer.backward(loss * weight)
        if snapshot is not None:
            outputs.append(prediction.numpy().copy())
    if snapshot is not None:
        snapshot["input"] = np.concatenate([images for images, _ in batches])
        snapshot["target"] = np.concatenate([targets for _, targets in batches])
        snapshot["output"] = np.concatenate(outputs)
        snapshot["loss"] = np.float32(loss_sum)
        for name, param in parameters.items():
            if not param.is_stop_grad():
                snapshot[f"grad_before.{name}"] = param.opt_grad(optimizer).numpy().copy()
    before, after = clip_gradients(optimizer, grad_clip_norm)
    if snapshot is not None:
        for name, param in parameters.items():
            if not param.is_stop_grad():
                snapshot[f"grad_after.{name}"] = param.opt_grad(optimizer).numpy().copy()
    optimizer.step()
    jt.sync_all(True)
    if snapshot is not None:
        group = optimizer.param_groups[0]
        for index, (name, param) in enumerate(parameters.items()):
            snapshot[f"delta.{name}"] = param.numpy() - initial[name]
            snapshot[f"m.{name}"] = group["m"][index].numpy().copy()
            snapshot[f"v.{name}"] = group["values"][index].numpy().copy()
            snapshot[f"step.{name}"] = np.int64(optimizer.parameter_steps[index])
        snapshot["lr"] = np.float64(lr)
        snapshot["norm_before"] = np.float64(before)
        snapshot["norm_after"] = np.float64(after)
        snapshot["clip_coefficient"] = np.float64(1 if grad_clip_norm is None else
                                                 min(1, grad_clip_norm / (before + 1e-6)))
    return dict(loss=loss_sum, lr=lr, grad_norm_before=before, grad_norm_after=after,
                step_time_s=time.perf_counter() - started)
