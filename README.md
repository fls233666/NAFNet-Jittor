# NAFNet Jittor

Jittor 版 NAFNet 图像去模糊网络，包含 GoPro-width32 的 NAFNetLocal、精确局部平均池化及算子对齐测试。模型接收 RGB FP32 `(N, 3, H, W)` 张量并返回同尺寸的原始浮点预测。上游实现和许可证见 [NAFNet 官方仓库](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4) 和 [LICENSE](LICENSE)。

## 使用

在已配置 Jittor 的环境中进入 `jittor/`，可先用默认的 CPU 配置验证模型接口。

```bash
cd jittor
FIX_TORCH_ERROR=0 python - <<'PYTHON'
import jittor as jt
from nafnet_jt.models import NAFNetLocal

model = NAFNetLocal().eval()
with jt.no_grad():
    output = model(jt.zeros((1, 3, 32, 48), dtype="float32"))
    print(output.numpy().shape)
PYTHON
```

模型默认随机初始化。参数名沿用官方结构，`NAFNetLocal` 默认以 256×256 参考尺寸设置窗口。模型入口见 [nafnet.py](jittor/nafnet_jt/models/nafnet.py)。

## GPU 对齐测试

测试依赖 NumPy、PyYAML、已有的 Jittor CUDA 环境和迁移工作区中导出的参考 NPZ。将相关参考文件放入仓库根目录的 `artifacts/baseline/` 和 `artifacts/alignment/phase2/`。预期路径见 [test_phase2.py](jittor/tests/test_phase2.py)，验收阈值见 [alignment.yml](configs/alignment.yml)。

对于已验证的 WSL、CUDA 12.8、Jittor 1.3.11 和 RTX 5060 环境，在 `jittor/` 目录执行以下命令。其他 GPU 应按本机情况配置架构和 CUDA 路径。

```bash
LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PATH="/usr/local/cuda/bin:$PATH" nvcc_path=/usr/local/cuda/bin/nvcc \
  cache_name=nafnet_phase2_sm120 cuda_arch=120 conv_opt=1 \
  use_cutt=0 use_cutlass=0 FIX_TORCH_ERROR=0 NVIDIA_TF32_OVERRIDE=0 \
  NAFNET_JITTOR_CUDA_ARCH=120 python -u -m unittest discover -s tests -v
```
