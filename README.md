# NAFNet Jittor

用 Jittor 实现 GoPro 单图运动去模糊模型 NAFNetLocal-width32，并在同一张 GPU 上与官方 PyTorch 实现比较。论文为 Chen 等的 *Simple Baselines for Image Restoration*（ECCV 2022）。 [项目 GitHub](https://github.com/fls233666/NAFNet-Jittor) · [论文](https://arxiv.org/abs/2204.04676) · [Jittor 实现](jittor/nafnet_jt/models/nafnet.py)

## 环境配置

实测环境为 WSL2 Ubuntu 24.04、RTX 5060 Laptop GPU（8,151 MiB）、Python 3.10 和 CUDA Toolkit 12.8.93。Jittor 1.3.11.0 与 PyTorch 2.7.1+cu128 在两个 Conda 环境中分别运行。以下命令从本仓库根目录执行。已有对应环境时，直接激活即可。

```bash
conda create -n nafnet_jittor python=3.10 pip
conda activate nafnet_jittor
python -m pip install jittor==1.3.11.0 numpy==1.26.4 opencv-python==4.10.0.84 lmdb pyyaml

conda create -n nafnet python=3.10 pip
conda activate nafnet
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 opencv-python==4.10.0.84 scikit-image==0.22.0 scipy==1.11.4 \
  lmdb pyyaml pillow addict future requests tensorboard tqdm yapf

git clone https://github.com/megvii-research/NAFNet.git pytorch
git -C pytorch checkout 2b4af71ebe098a92a75910c233a3965a3e93ede4
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
```

以下 WSL 参数用于本机 RTX 5060 的 Jittor CUDA 进程。其他设备请按实际 CUDA 路径和计算能力调整。

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/usr/local/cuda/bin:$PATH" nvcc_path=/usr/local/cuda/bin/nvcc
export cuda_arch=120 NAFNET_JITTOR_CUDA_ARCH=120 conv_opt=1
export use_cutt=0 use_cutlass=0 FIX_TORCH_ERROR=0 NVIDIA_TF32_OVERRIDE=0
```

## GoPro 数据与权重

下载作者发布的 `GOPRO_Large.zip` 至 `datasets/downloads/`，并将官方 width32 预训练权重放到 `artifacts/baseline/NAFNet-GoPro-width32.pth`。数据准备脚本生成 16,824 对 512×512 训练子图及 1,111 对测试整图的 LMDB。已有相同布局时直接生成清单。 [GoPro 数据下载](https://seungjunnah.github.io/Datasets/gopro.html) · [官方权重下载说明](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/docs/GoPro.md) · [数据准备脚本](tools/pytorch_reference/prepare_gopro.py) · [配对清单脚本](tools/prepare_gopro_manifest.py)

```bash
conda activate nafnet
mkdir -p artifacts/baseline
python tools/pytorch_reference/prepare_gopro.py --archive datasets/downloads/GOPRO_Large.zip \
  --archive-sha256 24532c036712515cf33803704421311c91f6a080e76049d7e5e7fd22389f128e \
  --output datasets/GoPro --workers 4
python tools/prepare_gopro_manifest.py --dataset-root datasets/GoPro \
  --checkpoint artifacts/baseline/NAFNet-GoPro-width32.pth --output artifacts/baseline/dataset_manifest.json
python tools/pytorch_reference/export_weights.py --seed 42 --output artifacts/baseline/initial_weights.npz
python tools/pytorch_reference/export_weights.py --checkpoint artifacts/baseline/NAFNet-GoPro-width32.pth \
  --output artifacts/baseline/pretrained_weights.npz

conda activate nafnet_jittor
for weights in initial_weights pretrained_weights; do
  python jittor/convert_weights.py --input "artifacts/baseline/$weights.npz" \
    --output "artifacts/alignment/phase3/$weights.pkl"
done
```

## 训练与测试

以下为 20 步对照。通过同一个样本计划固定图片、裁剪和数据增强，通过相同的种子 42 初值验证两套实现。Jittor 在第 10 步保存断点，续训进程从第 11 步继续，双方最终都对 6 张固定整图验证。完整训练的配置为 1,000 步、256×256 裁剪、batch=1、FP32。重复运行时使用新的计划文件、run ID 和输出目录。 [Jittor 训练](jittor/train.py) · [PyTorch 参考训练](tools/pytorch_reference/train_reference.py) · [Smoke 配置](configs/single_gpu_smoke_validation.yml) · [完整训练配置](configs/single_gpu_gopro_validation.yml)

```bash
mkdir -p artifacts/repro
plan=artifacts/repro/smoke_samples.json
config=configs/single_gpu_smoke_validation.yml

conda activate nafnet_jittor
python tools/prepare_sample_plan.py --config "$config" --output "$plan"
python -u jittor/train.py --config "$config" --sample-plan "$plan" --run-id jittor_smoke --max-steps 10
python -u jittor/train.py --config "$config" --run-id jittor_smoke_resume \
  --resume artifacts/runs/jittor_smoke/checkpoints/training_step_000010.pkl

conda activate nafnet
set -o pipefail
python -u tools/pytorch_reference/train_reference.py --sample-plan "$plan" \
  --train-input datasets/GoPro/train/blur_crops.lmdb --train-target datasets/GoPro/train/sharp_crops.lmdb \
  --initial-weights artifacts/baseline/initial_weights.npz --steps 20 --schedule-steps 20 \
  --snapshot-step 0 --checkpoint-every 10 --validation-root datasets/GoPro/test \
  --manifest artifacts/baseline/dataset_manifest.json --validation-images 6 --validation-every 10 \
  --validate-start --output artifacts/runs/pytorch_smoke | tee artifacts/repro/pytorch_smoke.log
```

整图测试可使用官方转换权重或训练生成的 `weights_step_*.pkl`。以下先测 6 张图并保存首张恢复结果。去掉 `--limit 6` 即可评估全部 1,111 张，使用新的输出路径。 [Jittor 测试脚本](jittor/evaluate.py) · [PyTorch 基线测试脚本](tools/pytorch_reference/evaluate.py)

```bash
conda activate nafnet_jittor
python -u jittor/evaluate.py --weights artifacts/alignment/phase3/pretrained_weights.pkl \
  --dataset datasets/GoPro/test --manifest artifacts/baseline/dataset_manifest.json \
  --output artifacts/repro/jittor_test --limit 6 --save-image-id GOPR0384_11_00-000001
```

## PyTorch / Jittor 实验对齐

官方预训练权重和随机初值各包含 664 个 FP32 张量，转换后逐字节一致。固定运算顺序下 8 个原始输出和 240 个中间张量的最大绝对误差为 0。逐参数梯度、AdamW 动量与实际参数增量等共 16,200 项对照通过。第 50 步恢复到第 100 步的独立复验中，PyTorch 逐元素一致，Jittor 的一阶动量最大差为 `6.02e-8`。 [前向 Log](docs/experiments/logs/forward_alignment.log) · [梯度 Log](docs/experiments/logs/gradient_alignment.log) · [优化器 Log](docs/experiments/logs/optimizer_alignment.log) · [短程对齐与续训 Log](docs/experiments/logs/short_train_alignment.log)

| 对齐训练 | Loss 差异 | 验证结果 |
| --- | --- | --- |
| 固定裁剪 100 步 | 平均绝对差 0.03019 | 使用同一批次 |
| 共享 GoPro 计划 1,000 步（128×128） | 末 100 步平均绝对差 0.02372 | 20 张整图的平均 PSNR 差 0.00879 dB |
| 256×256 训练 1,000 步 | 末 100 步平均绝对差 0.00952 | 20 张整图的平均 PSNR 为 26.5045 / 26.5074 dB |

### 训练 Loss 曲线

![256×256 GoPro 训练的 PyTorch 和 Jittor Loss 曲线，共 1,000 步](docs/experiments/figures/train_loss.png)

[PyTorch 训练 Log](docs/experiments/logs/torch_gopro_training.log) · [PyTorch 续训 Log](docs/experiments/logs/torch_gopro_training_resume.log) · [Jittor 训练 Log](docs/experiments/logs/jittor_gopro_training.log) · [Jittor 续训 Log](docs/experiments/logs/jittor_gopro_training_resume.log) · [逐步 Loss 和 LR](docs/experiments/metrics/train_comparison.csv)

### 短程 Loss 对齐与绝对差

![100 步固定裁剪和 1,000 步共享 GoPro 计划的双框架 Loss 曲线](docs/experiments/figures/loss_alignment.png)

![两项短程实验的 PyTorch 与 Jittor Loss 绝对差曲线](docs/experiments/figures/loss_difference.png)

[Loss 对齐 Log](docs/experiments/logs/loss_alignment.log) · [逐步差值 CSV](docs/experiments/metrics/loss_alignment.csv)

<details>
<summary>20 张固定验证整图的 PSNR / SSIM 曲线</summary>

![固定验证集的 PyTorch 和 Jittor PSNR 曲线](docs/experiments/figures/val_psnr.png)

![固定验证集的 PyTorch 和 Jittor SSIM 曲线](docs/experiments/figures/val_ssim.png)

[验证 CSV](docs/experiments/metrics/validation_comparison.csv)

</details>

## GoPro 测试结果

下表为 1,111 张 720×1280 整图的逐图均值。官方权重由同一份 BasicSR 代码评分，从零训练的最终权重使用两框架共用的 NumPy/OpenCV 指标。

| 权重 | PyTorch PSNR / SSIM | Jittor PSNR / SSIM |
| --- | ---: | ---: |
| 官方 GoPro-width32 | 32.87047732 dB / 0.9605815718 | 32.87047724 dB / 0.9605815745 |
| 从零训练 1,000 步 | 25.713198 dB / 0.86099425 | 25.715250 dB / 0.86098655 |

从零训练后的平均 PSNR 相差 0.00205 dB。下图为同一测试图的模糊输入、GT、两套恢复结果和像素差。

![GoPro 固定样例的原始输入、真值、PyTorch 和 Jittor 恢复及误差图](docs/experiments/figures/restoration_comparison.png)

[官方权重对齐 Log](docs/experiments/logs/gopro_weight_alignment.log) · [官方权重逐图 CSV](docs/experiments/metrics/pretrained_image_metrics.csv) · [从零训练逐图 CSV](docs/experiments/metrics/image_metrics_comparison.csv)

## 性能与验收

RTX 5060 上共完成 12 组 FP32 配置和 72 次独立运行。每组每框架重复 3 次，每次预热 20 步，随后各测 100 次推理或 50 次训练。表中的 P50 由原始延迟合并计算，吞吐取独立重复的中位数。

| 测试（batch=1） | PyTorch P50 / 吞吐 | Jittor P50 / 吞吐 |
| --- | ---: | ---: |
| 720×1280 整图推理 | 340.03 ms / 2.95 张/s | 1,212.92 ms / 0.86 张/s |
| 256×256 训练更新 | 131.53 ms / 7.44 张/s | 218.02 ms / 4.46 张/s |

256×256 训练探测中两边均完成 batch=6，batch=7、8 超时。可选 10,000 步训练和 1080p 测试未运行。 [PyTorch 性能 Log](docs/experiments/logs/benchmark_pytorch.log) · [Jittor 性能 Log](docs/experiments/logs/benchmark_jittor.log) · [逐配置性能 CSV](docs/experiments/metrics/benchmark_comparison.csv) · [逐进程性能 CSV](docs/experiments/metrics/benchmark_summary.csv) · [批量探测](docs/experiments/metrics/capacity_followup.json)

### 时间对比

柱高和误差条分别为 3 次独立运行的均值和样本标准差。两张图分别比较推理延迟和单次训练更新耗时，单位为毫秒。

![PyTorch 与 Jittor 在不同输入尺寸和 batch 下的推理延迟](docs/experiments/figures/inference_time.png)

![PyTorch 与 Jittor 的单次训练更新耗时](docs/experiments/figures/training_time.png)

### 空间占用对比

显存图展示整卡采样峰值，横线为各框架运行前的显存基线。整卡读数包含桌面等其他进程的占用，CPU RSS 则只计 Benchmark 主进程。两项均以 MiB 计。

![PyTorch 与 Jittor 推理时的整卡显存峰值及运行前基线](docs/experiments/figures/inference_gpu_memory.png)

![PyTorch 与 Jittor 训练时的整卡显存峰值及运行前基线](docs/experiments/figures/training_gpu_memory.png)

![PyTorch 与 Jittor 在推理和训练中的主进程 RSS 峰值](docs/experiments/figures/cpu_memory.png)

![PyTorch 与 Jittor 的理论参数大小、实际模型权重和训练 checkpoint 大小](docs/experiments/figures/model_storage.png)

[模型存储实测 CSV](docs/experiments/metrics/model_storage.csv) · [19 项回归测试 Log](docs/experiments/logs/regression_tests.log) · [最终验收](docs/experiments/metrics/migration_audit.json)
