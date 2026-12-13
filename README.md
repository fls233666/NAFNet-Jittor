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

以下为 20 步对照。通过同一个样本计划固定图片、裁剪和数据增强，通过相同的种子 42 初值验证两套实现。Jittor 在第 10 步保存断点，续训进程从第 11 步继续，双方最终都对 6 张固定整图验证。正式复训使用 5,000 步、256×256 裁剪、batch=4、FP32。旧版 1,000 步结果用于对照。重复运行时使用新的计划文件、run ID 和输出目录。 [Jittor 训练](jittor/train.py) · [PyTorch 参考训练](tools/pytorch_reference/train_reference.py) · [Smoke 配置](configs/single_gpu_smoke_validation.yml) · [正式复训配置](configs/single_gpu_gopro_batch4.yml)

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

### 复现 5,000 步训练

以下命令从仓库根目录顺序运行两个框架、断点续训和完整 GoPro 评估。输出目录可以通过 `GOPRO_EXPERIMENT_DIR` 和 `GOPRO_RUNS_DIR` 指定。

```bash
bash tools/run_gopro_training.sh
conda activate nafnet_jittor
python tools/summarize_gopro_training.py --config configs/single_gpu_gopro_batch4.yml \
  --evidence artifacts/alignment/gopro_batch4_repro --runs artifacts/runs/gopro_batch4_repro \
  --output artifacts/alignment/gopro_batch4_repro/final
python tools/plot_results.py --artifacts artifacts --training-results alignment/gopro_batch4_repro/final \
  --output artifacts/figures_gopro_batch4_repro
```

各阶段的样本、权重、日志和资源记录保存在独立目录。补绘短程对齐及独立 Benchmark 图需要对应实验的原始数据。

## PyTorch / Jittor 实验对齐

官方预训练权重和随机初值各包含 664 个 FP32 张量，转换后逐字节一致。固定运算顺序下 8 个原始输出和 240 个中间张量的最大绝对误差为 0。逐参数梯度、AdamW 动量与实际参数增量等共 16,200 项对照通过。第 50 步恢复到第 100 步的独立复验中，PyTorch 逐元素一致，Jittor 的一阶动量最大差为 `6.02e-8`。 [前向 Log](docs/experiments/logs/forward_alignment.log) · [梯度 Log](docs/experiments/logs/gradient_alignment.log) · [优化器 Log](docs/experiments/logs/optimizer_alignment.log) · [短程对齐与续训 Log](docs/experiments/logs/short_train_alignment.log)

| 对齐训练 | Loss 差异 | 验证结果 |
| --- | --- | --- |
| 固定裁剪 100 步 | 平均绝对差 0.03019 | 使用同一批次 |
| 共享 GoPro 计划 1,000 步（128×128） | 末 100 步平均绝对差 0.02372 | 20 张整图的平均 PSNR 差 0.00879 dB |
| 256×256 训练 1,000 步 | 末 100 步平均绝对差 0.00952 | 20 张整图的平均 PSNR 为 26.5045 / 26.5074 dB |
| 256×256、batch=4 复训 5,000 步 | 末 100 步平均绝对差 0.05061 | 20 张整图的平均 PSNR 为 27.1735 / 27.1555 dB |

<!-- gopro-extended-results -->

### GoPro 完整训练 · batch=4、30,000 步

两框架使用相同的随机初值和样本计划，FP32，裁剪 256×256，各累计处理 120,000 个样本。训练过程中在同一组 20 张整图上验证，结束后分别评估全部 1,111 张 GoPro 测试图。以下指标均来自本次训练。 [训练和评估复核](docs/experiments/gopro_batch4_30000/metrics/summary.json)

| 指标 | PyTorch | Jittor |
| --- | ---: | ---: |
| 最终固定验证 PSNR | 29.4756 dB | 29.4841 dB |
| 全量整图 PSNR | 28.454873 dB | 28.422985 dB |
| 全量整图 SSIM | 0.90726938 | 0.90678465 |
| 训练墙钟（含验证、保存和续训） | 5.26 h | 6.35 h |
| 采样整卡显存峰值 | 7,659 MiB | 7,845 MiB |

两框架的全量平均 PSNR 相差 **0.03189 dB**。最后 100 步 Loss 的平均绝对差为 0.11281。Loss 图的浅线为原始记录，深线为 100 步移动平均。 [训练 CSV](docs/experiments/gopro_batch4_30000/metrics/train_comparison.csv) · [验证 CSV](docs/experiments/gopro_batch4_30000/metrics/validation_comparison.csv) · [全量逐图 CSV](docs/experiments/gopro_batch4_30000/metrics/image_metrics_comparison.csv) · [图表来源](docs/experiments/gopro_batch4_30000/figures/figure_manifest.json) · [分段日志](docs/experiments/gopro_batch4_30000/logs/)

![GoPro 训练 Loss 与 100 步移动平均](docs/experiments/gopro_batch4_30000/figures/train_loss.png)

![GoPro 固定验证集 PSNR](docs/experiments/gopro_batch4_30000/figures/val_psnr.png)

<details>
<summary>训练差值、SSIM、学习率、耗时、空间占用和恢复样例</summary>

![训练 Loss 绝对差](docs/experiments/gopro_batch4_30000/figures/training_loss_difference.png)

![固定验证集 SSIM](docs/experiments/gopro_batch4_30000/figures/val_ssim.png)

![学习率](docs/experiments/gopro_batch4_30000/figures/learning_rate.png)

![完整训练耗时及分项](docs/experiments/gopro_batch4_30000/figures/training_run_time.png)

![整卡显存及主进程内存](docs/experiments/gopro_batch4_30000/figures/training_run_memory.png)

![最终 checkpoint 大小](docs/experiments/gopro_batch4_30000/figures/model_storage.png)

![两套最终权重恢复的同一张 GoPro 整图](docs/experiments/gopro_batch4_30000/figures/restoration_comparison.png)

</details>

[完整图表目录](docs/experiments/gopro_batch4_30000/figures/)包含本次复训图，以及按原始实验数据重新导出的短程、算子和独立 Benchmark 图。

<!-- /gopro-extended-results -->

### GoPro 正式复训曲线

PyTorch 和 Jittor 从同一份随机初值开始，使用同一份样本计划。每个框架完成 5,000 次更新、累计 20,000 个裁剪，第 1,000 步保存后用独立进程恢复。验证固定使用 20 张整图，每 500 步测一次。图中浅线为逐步 Loss，深线为过去 100 步的移动平均。末 100 步的两框架 Loss 平均绝对差为 0.05061。

![GoPro 5,000 步正式复训 Loss 与 100 步移动平均](docs/experiments/gopro_batch4/figures/train_loss.png)

![GoPro 5,000 步复训的逐步 Loss 绝对差与移动平均](docs/experiments/gopro_batch4/figures/training_loss_difference.png)

[PyTorch 训练 Log](docs/experiments/gopro_batch4/logs/torch_start.log) · [PyTorch 续训 Log](docs/experiments/gopro_batch4/logs/torch_resume.log) · [Jittor 训练 Log](docs/experiments/gopro_batch4/logs/jt_start.log) · [Jittor 续训 Log](docs/experiments/gopro_batch4/logs/jt_resume.log) · [逐步 Loss 与 LR](docs/experiments/gopro_batch4/metrics/train_comparison.csv)

### 原短程 Loss 对齐与绝对差（100 / 1,000 步）

![100 步固定裁剪和 1,000 步共享 GoPro 计划的双框架 Loss 曲线](docs/experiments/gopro_batch4/figures/loss_alignment.png)

![两项短程实验的 PyTorch 与 Jittor Loss 绝对差曲线](docs/experiments/gopro_batch4/figures/loss_difference.png)

[Loss 对齐 Log](docs/experiments/logs/loss_alignment.log) · [逐步差值 CSV](docs/experiments/metrics/loss_alignment.csv)

<details>
<summary>20 张固定验证整图的 PSNR / SSIM 曲线</summary>

![固定验证集的 PyTorch 和 Jittor PSNR 曲线](docs/experiments/gopro_batch4/figures/val_psnr.png)

![固定验证集的 PyTorch 和 Jittor SSIM 曲线](docs/experiments/gopro_batch4/figures/val_ssim.png)

![5,000 步训练的学习率调度](docs/experiments/gopro_batch4/figures/learning_rate.png)

[验证 CSV](docs/experiments/gopro_batch4/metrics/validation_comparison.csv)

</details>

## GoPro 测试结果

下表为 1,111 张 720×1280 整图的逐图均值。官方权重由同一份 BasicSR 代码评分，从零训练的最终权重使用两框架共用的 NumPy/OpenCV 指标。

| 权重 | PyTorch PSNR / SSIM | Jittor PSNR / SSIM |
| --- | ---: | ---: |
| 官方 GoPro-width32 | 32.87047732 dB / 0.9605815718 | 32.87047724 dB / 0.9605815745 |
| 从零训练 1,000 步 · batch=1 | 25.713198 dB / 0.86099425 | 25.715250 dB / 0.86098655 |
| 从零训练 5,000 步 · batch=4 | 26.356142 dB / 0.87117625 | 26.344069 dB / 0.87087223 |

5,000 步复训后，两框架的全量平均 PSNR 相差 0.01207 dB。下图使用两套第 5,000 步权重恢复同一张整图。

![GoPro 固定样例的原始输入、真值、PyTorch 和 Jittor 恢复及误差图](docs/experiments/gopro_batch4/figures/restoration_comparison.png)

[官方权重对齐 Log](docs/experiments/logs/gopro_weight_alignment.log) · [官方权重逐图 CSV](docs/experiments/metrics/pretrained_image_metrics.csv) · [5,000 步逐图 CSV](docs/experiments/gopro_batch4/metrics/image_metrics_comparison.csv) · [1,000 步逐图 CSV](docs/experiments/metrics/image_metrics_comparison.csv)

## 性能与验收

5,000 步正式复训的端到端墙钟时间为 PyTorch 60.1 分钟、Jittor 88.9 分钟，包含启动、加载、验证、保存和断点恢复。采样到的整卡峰值为 7,638 / 7,661 MiB。下方复训占用图的横线表示每段开始前的整卡基线。

![PyTorch 与 Jittor 的 5,000 步训练墙钟和耗时分项](docs/experiments/gopro_batch4/figures/training_run_time.png)

![PyTorch 与 Jittor 的 5,000 步训练整卡显存和主进程 RSS 峰值](docs/experiments/gopro_batch4/figures/training_run_memory.png)

[5,000 步验收及耗时汇总](docs/experiments/gopro_batch4/metrics/summary.json) · [图表来源清单](docs/experiments/gopro_batch4/figures/figure_manifest.json) · [PyTorch checkpoint 复核](docs/experiments/gopro_batch4/logs/pytorch_checkpoint_check.log) · [Jittor checkpoint 复核](docs/experiments/gopro_batch4/logs/jittor_checkpoint_check.log)

### 独立 Benchmark

RTX 5060 上共完成 12 组 FP32 配置和 72 次独立运行。每组每框架重复 3 次，每次预热 20 步，随后各测 100 次推理或 50 次训练。表中的 P50 由原始延迟合并计算，吞吐取独立重复的中位数。

| 测试（batch=1） | PyTorch P50 / 吞吐 | Jittor P50 / 吞吐 |
| --- | ---: | ---: |
| 720×1280 整图推理 | 340.03 ms / 2.95 张/s | 1,212.92 ms / 0.86 张/s |
| 256×256 训练更新 | 131.53 ms / 7.44 张/s | 218.02 ms / 4.46 张/s |

256×256 训练探测中两边均完成 batch=6，batch=7、8 超时。可选 10,000 步训练和 1080p 测试未运行。 [PyTorch 性能 Log](docs/experiments/logs/benchmark_pytorch.log) · [Jittor 性能 Log](docs/experiments/logs/benchmark_jittor.log) · [逐配置性能 CSV](docs/experiments/metrics/benchmark_comparison.csv) · [逐进程性能 CSV](docs/experiments/metrics/benchmark_summary.csv) · [批量探测](docs/experiments/metrics/capacity_followup.json)

### 时间对比

柱高和误差条分别为 3 次独立运行的均值和样本标准差。两张图分别比较推理延迟和单次训练更新耗时，单位为毫秒。

![PyTorch 与 Jittor 在不同输入尺寸和 batch 下的推理延迟](docs/experiments/gopro_batch4/figures/inference_time.png)

![PyTorch 与 Jittor 的单次训练更新耗时](docs/experiments/gopro_batch4/figures/training_time.png)

### 空间占用对比

显存图展示整卡采样峰值，横线为各框架运行前的显存基线。整卡读数包含桌面等其他进程的占用，CPU RSS 则只计 Benchmark 主进程。两项均以 MiB 计。

![PyTorch 与 Jittor 推理时的整卡显存峰值及运行前基线](docs/experiments/gopro_batch4/figures/inference_gpu_memory.png)

![PyTorch 与 Jittor 训练时的整卡显存峰值及运行前基线](docs/experiments/gopro_batch4/figures/training_gpu_memory.png)

![PyTorch 与 Jittor 在推理和训练中的主进程 RSS 峰值](docs/experiments/gopro_batch4/figures/cpu_memory.png)

![PyTorch 与 Jittor 的理论参数大小、实际模型权重和训练 checkpoint 大小](docs/experiments/gopro_batch4/figures/model_storage.png)

[5,000 步 checkpoint 存储 CSV](docs/experiments/gopro_batch4/metrics/model_storage.csv) · [19 项回归测试 Log](docs/experiments/logs/regression_tests.log) · [最终验收](docs/experiments/metrics/migration_audit.json)
