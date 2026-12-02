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

## Phase 3 权重转换和推理

使用迁移工作区的 PyTorch 环境从 GoPro-width32 checkpoint 导出 `pretrained_weights.npz` 和同名 `.manifest.json`，放入 `artifacts/baseline/`。转换脚本校验张量名、shape、dtype 和数量，并重新读取生成的 Jittor 权重逐字节核对。seed 42 的随机初值也可通过同一入口转换，使用独立的文件名。

在仓库根目录运行下面的命令。推理和前向对齐使用前一节的 CUDA 环境变量。

```bash
export FIX_TORCH_ERROR=0
phase3=artifacts/alignment/phase3
python jittor/convert_weights.py \
  --input artifacts/baseline/pretrained_weights.npz --output "$phase3/pretrained_weights.pkl"

python jittor/demo.py --weights "$phase3/pretrained_weights.pkl" \
  --input path/to/blur.png --output "$phase3/restored.png"

python jittor/export_reference.py --config configs/phase3_forward.yml \
  --output "$phase3/repro_forward"

python jittor/evaluate.py --weights "$phase3/pretrained_weights.pkl" \
  --dataset datasets/GoPro/test --manifest artifacts/baseline/dataset_manifest.json \
  --output "$phase3/repro_gopro" --save-images
```

前向验收依赖配置列出的参考 NPZ、权重和清单。准备好对应文件后，`phase3_forward.yml` 会启用固定 FP32 累加顺序，输出原始张量和逐层 CSV。实测 8 个固定用例的原始输出和 240 个中间张量逐元素一致。 [前向配置](configs/phase3_forward.yml)

GoPro 评估读取配对的 `input.lmdb` 和 `target.lmdb` 并输出逐图 CSV。正式验收用固定的官方 BasicSR 指标对两边的恢复 PNG 评分，再用 `tools/compare_gopro.py` 按图像 ID 对照。Jittor 常规 FP32 推理在 1,111 张 720×1280 整图上得到平均 PSNR 32.870477 dB 和 SSIM 0.96058157。Jittor 独立评估使用 NumPy/OpenCV 的 3D SSIM，低对比度样本的分数可与官方实现有差异。 [逐图对照脚本](tools/compare_gopro.py)
