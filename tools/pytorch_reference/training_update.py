"""执行官方 PyTorch 更新并按需记录逐参数训练张量。"""

import math

import numpy as np
import torch


def reference_update(model, parameters, optimizer, criterion, batches, clip_norm, *, capture):
    """完成一次更新并返回原始预测、裁剪前后梯度和实际参数更新量。"""
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    count = sum(images.shape[0] for images, _ in batches)
    predictions = []
    for images, targets in batches:
        prediction = model(images)
        loss = criterion(prediction, targets)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Loss 非有限")
        weight = images.shape[0] / count
        loss_value += weight * value
        (loss * weight).backward()
        if capture:
            predictions.append(prediction.detach().cpu().numpy())

    snapshot = {}
    if capture:
        snapshot["input"] = np.concatenate([images.cpu().numpy() for images, _ in batches])
        snapshot["target"] = np.concatenate([targets.cpu().numpy() for _, targets in batches])
        snapshot["output"] = np.concatenate(predictions)
        snapshot["loss"] = np.float32(loss_value)
        initial = {name: param.detach().cpu().clone() for name, param in parameters.items()}
        for name, param in parameters.items():
            if param.grad is not None:
                snapshot[f"grad_before.{name}"] = param.grad.detach().cpu().numpy()
    gradients = [param.grad for param in parameters.values() if param.grad is not None]
    if clip_norm is None:
        norm_before = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
    else:
        norm_before = torch.nn.utils.clip_grad_norm_(parameters.values(), clip_norm, error_if_nonfinite=True)
    norm_after = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
    if capture:
        for name, param in parameters.items():
            if param.grad is not None:
                snapshot[f"grad_after.{name}"] = param.grad.detach().cpu().numpy()
    optimizer.step()
    torch.cuda.synchronize()
    row = dict(loss=loss_value, lr=optimizer.param_groups[0]["lr"],
               grad_norm_before=norm_before.item(), grad_norm_after=norm_after.item())
    if capture:
        snapshot.update(lr=np.float64(row["lr"]), norm_before=np.float64(row["grad_norm_before"]),
                        norm_after=np.float64(row["grad_norm_after"]),
                        clip_coefficient=np.float64(1 if clip_norm is None else
                                                   min(1, clip_norm / (row["grad_norm_before"] + 1e-6))))
        for name, param in parameters.items():
            snapshot[f"delta.{name}"] = (param.detach().cpu() - initial[name]).numpy()
            state = optimizer.state.get(param)
            snapshot[f"step.{name}"] = np.int64(state["step"].item() if state else 0)
            if state:
                snapshot[f"m.{name}"] = state["exp_avg"].detach().cpu().numpy()
                snapshot[f"v.{name}"] = state["exp_avg_sq"].detach().cpu().numpy()
    return row, snapshot


def save_snapshot(directory, step, snapshot):
    """将原始比较张量保存到独立 NPZ。"""
    with (directory / f"update_{step:04d}.npz").open("xb") as stream:
        np.savez(stream, **snapshot)
