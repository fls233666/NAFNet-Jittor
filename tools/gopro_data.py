"""在两套框架环境中回放同一份 GoPro 裁剪与增强计划。"""

from contextlib import ExitStack
import hashlib
from pathlib import Path

import cv2
import numpy as np


def decode_image(data, source):
    """把压缩图像字节解码为 HWC BGR uint8。"""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{source}: 图像解码失败")
    return image


def image_to_model(image):
    """把 BGR uint8 HWC 转为连续的 RGB FP32 (1, 3, H, W)，范围 [0, 1]。"""
    rgb = image[:, :, ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(rgb, dtype=np.float32) / np.float32(255)


class PairedLMDB:
    """同步读取共享 LMDB 中按同一图片 ID 索引的输入和 GT。"""

    def __init__(self, input_path, target_path):
        self.paths = (Path(input_path), Path(target_path))

    def __enter__(self):
        import lmdb

        with ExitStack() as stack:
            self.transactions = []
            for path in self.paths:
                env = lmdb.open(str(path), readonly=True, lock=False, readahead=False)
                stack.callback(env.close)
                self.transactions.append(stack.enter_context(env.begin()))
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def read(self, image_id):
        """返回两个同尺寸 BGR uint8 图像，缺少任意一侧即报错。"""
        images = []
        for txn, path in zip(self.transactions, self.paths):
            value = txn.get(image_id.encode("ascii"))
            if value is None:
                raise ValueError(f"{path}: 找不到 GoPro ID {image_id}")
            images.append(decode_image(value, f"{path}/{image_id}"))
        if images[0].shape != images[1].shape:
            raise ValueError(f"{image_id}: 输入和 GT 尺寸不同 {images[0].shape} / {images[1].shape}")
        return tuple(images)


def transform_pair(blurred, sharp, sample, patch_size):
    """成对裁剪并按水平翻转、垂直翻转、转置的顺序增强，返回两个 RGB CHW。"""
    top, left = sample["top"], sample["left"]
    height, width = blurred.shape[:2]
    if (blurred.shape != sharp.shape or min(top, left) < 0 or patch_size < 1
            or top + patch_size > height or left + patch_size > width):
        raise ValueError(f"{sample['image_id']}: 裁剪 {(top, left, patch_size)}，图像尺寸 {blurred.shape}/{sharp.shape}")

    def transform(image):
        patch = image[top:top + patch_size, left:left + patch_size]
        if sample["hflip"]:
            patch = patch[:, ::-1]
        if sample["vflip"]:
            patch = patch[::-1]
        if sample["transpose"]:
            patch = patch.transpose(1, 0, 2)
        return image_to_model(patch)[0]

    return transform(blurred), transform(sharp)


def array_sha256(array):
    """计算连续小端 FP32 的 C-order 原始字节哈希。"""
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4")).hexdigest()


def planned_batch(dataset, samples, patch_size):
    """逐样本复验输入和 GT 哈希，再堆叠为两组 NCHW FP32 数组。"""
    inputs, targets = [], []
    for sample in samples:
        image_id = sample["image_id"]
        blurred, sharp = dataset.read(image_id)
        blurred, sharp = transform_pair(blurred, sharp, sample, patch_size)
        if (array_sha256(blurred), array_sha256(sharp)) != (sample["input_sha256"], sample["target_sha256"]):
            raise ValueError(f"{image_id}: 裁剪哈希与 sample plan 不一致")
        inputs.append(blurred)
        targets.append(sharp)
    return np.stack(inputs), np.stack(targets)


def make_plan(dataset, ids, *, patch_size, batch_size, accumulation_steps,
              steps, seed, use_flip, use_rot):
    """每轮确定性洗牌，记录每个 optimizer step 的 microbatch、坐标、增强和哈希。"""
    if not ids or len(set(ids)) != len(ids) or not 1 <= patch_size <= 512:
        raise ValueError("需要唯一训练 ID，且 GoPro 裁剪尺寸必须介于 1 和 512")
    if min(batch_size, accumulation_steps, steps) < 1:
        raise ValueError("batch、累积次数和步数须为正整数")
    rng = np.random.default_rng(seed)
    epoch = 0
    order = iter(())
    updates = []
    for step in range(1, steps + 1):
        microbatches = []
        for _ in range(accumulation_steps):
            samples = []
            for _ in range(batch_size):
                index = next(order, None)
                if index is None:
                    epoch += 1
                    order = iter(rng.permutation(len(ids)))
                    index = next(order)
                image_id = ids[index]
                blurred, sharp = dataset.read(image_id)
                height, width = blurred.shape[:2]
                if patch_size > min(height, width):
                    raise ValueError(f"{image_id}: patch {patch_size} 超出 {blurred.shape}")
                sample = dict(
                    image_id=image_id, epoch=epoch,
                    top=int(rng.integers(height - patch_size + 1)),
                    left=int(rng.integers(width - patch_size + 1)),
                    hflip=bool(use_flip and rng.random() < 0.5),
                    vflip=bool(use_rot and rng.random() < 0.5),
                    transpose=bool(use_rot and rng.random() < 0.5),
                )
                blurred, sharp = transform_pair(blurred, sharp, sample, patch_size)
                sample.update(input_sha256=array_sha256(blurred), target_sha256=array_sha256(sharp))
                samples.append(sample)
            microbatches.append(samples)
        updates.append(dict(step=step, microbatches=microbatches))
    return dict(version=1, seed=seed, patch_size=patch_size, updates=updates)


def load_fixture(path):
    """读取固定更新的 FP32 microbatch，兼容早期的单个 NCHW fixture。"""
    with np.load(path, allow_pickle=False) as source:
        blurred, target = source["input"], source["target"]
    if blurred.ndim == 4:
        blurred, target = blurred[None], target[None]
    if (blurred.shape != target.shape or blurred.ndim != 5 or blurred.shape[2] != 3
            or min(blurred.shape) < 1 or blurred.dtype != np.float32 or target.dtype != np.float32):
        raise ValueError(f"{path}: 预期同形状 FP32 (micro, N, 3, H, W) 或 (N, 3, H, W)")
    return list(zip(blurred, target))
