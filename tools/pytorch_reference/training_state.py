"""保存 PyTorch 参考训练状态并按公共指标验证 GoPro 整图。"""

import random
import time

import numpy as np
import torch

from tools.gopro_data import image_to_model
from tools.metrics import psnr, ssim, tensor2img


def save_checkpoint(path, model, optimizer, scheduler, config, step):
    """保存独立进程恢复所需的训练状态和三套 RNG。"""
    generator, keys, position, has_gauss, cached_gauss = np.random.get_state()
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                   config=config, step=step, cursor=step, python_rng=random.getstate(),
                   numpy_rng=(generator, keys.tolist(), position, has_gauss, cached_gauss),
                   torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    with path.open("xb") as stream:
        torch.save(payload, stream)


def restore_checkpoint(path, model, optimizer, scheduler, config):
    """恢复固定 NPZ 或有索引的样本计划，继续读取下一批。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    step = payload["step"]
    if (payload["config"] != config or payload["cursor"] != step
            or payload["scheduler"]["last_epoch"] != step - 1 or not 1 <= step < config["steps"]):
        raise ValueError(f"{path}: 续训配置、游标或调度器步数不一致")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    random.setstate(payload["python_rng"])
    generator, keys, position, has_gauss, cached_gauss = payload["numpy_rng"]
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(payload["torch_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"])
    return step


@torch.no_grad()
def validate(model, dataset, ids, step):
    """用与 Jittor 相同的量化、PSNR 和 SSIM 计算验证集均值。"""
    started = time.perf_counter()
    scores = []
    model.eval()
    try:
        for image_id in ids:
            image, target = dataset.read(image_id)
            if image.shape != (720, 1280, 3):
                raise ValueError(f"{image_id}: 预期 720×1280 整图，实际 {image.shape}")
            result = model(torch.from_numpy(image_to_model(image)).cuda()).cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError(f"{image_id}: 恢复结果非有限")
            restored = tensor2img(result)
            scores.append((psnr(restored, target), ssim(restored, target)))
    finally:
        model.train()
    mean_psnr, mean_ssim = np.mean(scores, axis=0)
    return dict(step=step, split="test", subset_id=f"first_{len(ids)}", images=len(ids),
                psnr_db=mean_psnr, ssim=mean_ssim, eval_time_s=time.perf_counter() - started,
                status="SUCCESS")
