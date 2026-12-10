"""使用固定提交的 BasicSR 和 GoPro-width32 配置运行 PyTorch 基线。"""

import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import torch

# 直接运行脚本时优先加载此检出的 BasicSR，避免解析到另一份安装。
ROOT = Path(__file__).resolve().parents[2]
TORCH_ROOT = ROOT / "pytorch"
if not (TORCH_ROOT / "basicsr").is_dir():
    raise RuntimeError("缺少官方 NAFNet checkout。按 README 将固定提交检出至 pytorch/。")
sys.path.insert(0, str(TORCH_ROOT))

from basicsr.models.archs.NAFNet_arch import NAFNetLocal
from basicsr.utils.options import parse

TEST_CONFIG = TORCH_ROOT / "options/test/GoPro/NAFNet-width32.yml"
TRAIN_CONFIG = TORCH_ROOT / "options/train/GoPro/NAFNet-width32.yml"


def configure_pytorch(seed):
    """设置单卡 FP32 基线并初始化三组随机数种子。"""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 基线需要 CUDA")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def sha256(path):
    """按块计算文件 SHA256 十六进制字符串。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model(config=TEST_CONFIG):
    """用官方网络配置构造 CPU 上的 NAFNetLocal，再由调用方搬到 CUDA。"""
    network = dict(parse(str(config), is_train=False)["network_g"])
    if network.pop("type") != "NAFNetLocal":
        raise ValueError(f"{config}: 预期 NAFNetLocal")
    return NAFNetLocal(**network)


def load_checkpoint(model, path):
    """严格加载 CPU checkpoint 的 params，返回实际顶层键和移除前缀的数量。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("params"), dict):
        raise ValueError(f"{path}: checkpoint 缺少 params 字典")
    state = {}
    stripped = 0
    for raw_name, tensor in payload["params"].items():
        name = raw_name.removeprefix("module.")
        stripped += int(name != raw_name)
        if name in state:
            raise ValueError(f"{path}: 处理 module. 前缀后参数名重复 {name}")
        state[name] = tensor
    load_state(model, state, path)
    return {"top_level_keys": list(payload), "prefixes_removed": stripped}


def load_state(model, state, source):
    """验证参数名、形状和 dtype 后加载，防止自动 dtype 转换。"""
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    extra = sorted(state.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f"{source}: 缺失键 {missing}，额外键 {extra}")
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise TypeError(f"{source}/{name}: 预期 tensor，实际 {type(tensor)}")
        template = expected[name]
        if tensor.shape != template.shape or tensor.dtype != template.dtype:
            raise ValueError(f"{source}/{name}: 预期 {template.shape} {template.dtype}，"
                             f"实际 {tensor.shape} {tensor.dtype}")
    model.load_state_dict(state, strict=True)


def load_npz_state(model, path):
    """从由本项目导出的 NumPy 权重严格恢复模型初值。"""
    with np.load(path, allow_pickle=False) as archive:
        state = {name: torch.from_numpy(archive[name]) for name in archive.files}
    load_state(model, state, path)
