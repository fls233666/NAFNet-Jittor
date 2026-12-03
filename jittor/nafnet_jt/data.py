"""把共享 GoPro 样本计划转为逐步训练的 NumPy batch。"""

import numpy as np

from tools.gopro_data import PairedLMDB, make_plan, planned_batch


def train_dataset(root):
    """打开 GoPro 的 blur/GT 训练子图 LMDB，不读取测试集。"""
    return PairedLMDB(root / "train/blur_crops.lmdb", root / "train/sharp_crops.lmdb")


def test_dataset(root):
    """打开 GoPro 整图测试配对 LMDB，不执行裁剪或增强。"""
    return PairedLMDB(root / "test/input.lmdb", root / "test/target.lmdb")


def validate_plan(plan, data, train, ids):
    """核对计划顺序、训练 ID 和每步的批大小。"""
    if plan["version"] != 1 or plan["patch_size"] != data["patch_size"]:
        raise ValueError("sample plan 版本或 patch_size 与配置不一致")
    if len(plan["updates"]) < train["total_steps"]:
        raise ValueError("sample plan 的步数少于 total_steps")
    ids = set(ids)
    for step, update in enumerate(plan["updates"], start=1):
        microbatches = update["microbatches"]
        if update["step"] != step or len(microbatches) != train["accumulation_steps"]:
            raise ValueError(f"sample plan 第 {step} 步的序号或累积次数不正确")
        for samples in microbatches:
            if len(samples) != data["batch_size"] or any(s["image_id"] not in ids for s in samples):
                raise ValueError(f"sample plan 第 {step} 步的 batch 大小或训练 ID 不正确")


def read_microbatches(dataset, update, patch_size):
    """同步读取单个更新所需的 NCHW FP32 批并逐样本校验哈希。"""
    return [planned_batch(dataset, samples, patch_size) for samples in update["microbatches"]]


def save_fixture(path, batches):
    """把一个更新的所有等大小 microbatch 保存为 (micro, N, C, H, W) NPZ。"""
    inputs, targets = zip(*batches)
    with path.open("xb") as stream:
        np.savez_compressed(stream, input=np.stack(inputs), target=np.stack(targets))
