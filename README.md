# NAFNet Jittor

用 Jittor 实现 GoPro 单图运动去模糊模型 NAFNetLocal-width32，并在同一张 GPU 上与官方 PyTorch 实现比较。论文为 Chen 等的 *Simple Baselines for Image Restoration*（ECCV 2022）。 [项目 GitHub](https://github.com/fls233666/NAFNet-Jittor) · [论文](https://arxiv.org/abs/2204.04676) · [Jittor 实现](jittor/nafnet_jt/models/nafnet.py)

## GoPro 去模糊示例

选取 GoPro 测试集中来自不同序列的 6 帧。恢复结果使用本项目从零训练 30,000 步、batch=4 的 NAFNetLocal-width32 Jittor 权重，以 FP32 进行整图推理。 [训练与评估记录](docs/experiments/gopro_batch4_30000/metrics/summary.json)

每组从左到右为模糊输入、模型恢复和清晰参考（GT）。上排为整图，下排为黄框标出的同一处 320×180 像素裁剪。 [样本及裁剪坐标](docs/deblurring_examples/gallery.json)

**广场摊车** · `GOPR0384_11_00-000008`

[![广场摊车的模糊输入、NAFNet 恢复与清晰参考](docs/deblurring_examples/GOPR0384_11_00-000008.png)](docs/deblurring_examples/GOPR0384_11_00-000008.png)

**街巷卷帘门** · `GOPR0385_11_01-003063`

[![街巷卷帘门的模糊输入、NAFNet 恢复与清晰参考](docs/deblurring_examples/GOPR0385_11_01-003063.png)](docs/deblurring_examples/GOPR0385_11_01-003063.png)

**花瓣和叶片** · `GOPR0396_11_00-000023`

[![花瓣和叶片的模糊输入、NAFNet 恢复与清晰参考](docs/deblurring_examples/GOPR0396_11_00-000023.png)](docs/deblurring_examples/GOPR0396_11_00-000023.png)

**路口车流** · `GOPR0410_11_00-000218`

[![路口车流的模糊输入、NAFNet 恢复与清晰参考](docs/deblurring_examples/GOPR0410_11_00-000218.png)](docs/deblurring_examples/GOPR0410_11_00-000218.png)

**林间小径** · `GOPR0862_11_00-000063`

[![林间小径的模糊输入、NAFNet 恢复与清晰参考](docs/deblurring_examples/GOPR0862_11_00-000063.png)](docs/deblurring_examples/GOPR0862_11_00-000063.png)

**商业步道** · `GOPR0881_11_01-000278`

[![商业步道的模糊输入、NAFNet 恢复与清晰参考](docs/deblurring_examples/GOPR0881_11_01-000278.png)](docs/deblurring_examples/GOPR0881_11_01-000278.png)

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

两个框架依次运行，使用同一份共享样本计划。每 1,000 步在固定 20 张整图上验证并保存 checkpoint，每 3,000 步从前段终点续训。训练结束后，用第 30,000 步的权重在相同口径下评估全部 1,111 张 GoPro 测试图。请为每次复现指定新的输出目录。 [训练配置](configs/single_gpu_gopro_batch4_long.yml) · [Jittor 训练](jittor/train.py) · [PyTorch 训练](tools/pytorch_reference/train_reference.py) · [Jittor 测试](jittor/evaluate.py) · [PyTorch 测试](tools/pytorch_reference/evaluate.py)

```bash
proof=artifacts/alignment/gopro_batch4_30000_repro
runs=artifacts/runs/gopro_batch4_30000_repro
config=configs/single_gpu_gopro_batch4_long.yml
mkdir -p "$proof"

conda activate nafnet
pytorch=$(command -v python)
python tools/prepare_sample_plan.py --config "$config" --output "$proof/sample_plan.json"

conda activate nafnet_jittor
jittor=$(command -v python)
"$pytorch" -u tools/run_extended_gopro.py --config "$config" --evidence "$proof" \
  --runs "$runs" --pytorch "$pytorch" --jittor "$jittor"
python tools/summarize_gopro_training.py --config "$config" --evidence "$proof" \
  --runs "$runs" --output "$proof/final"
python tools/plot_results.py --artifacts artifacts \
  --training-results alignment/gopro_batch4_30000_repro/final \
  --output artifacts/figures_gopro_batch4_30000_repro
```

## 数值对齐

两套初始权重各包含 664 个 FP32 张量，转换后逐字节一致。固定运算顺序下，8 个输出和 240 个中间张量的最大绝对差为 0。逐参数梯度、AdamW 动量和实际参数增量的对照记录附在下方。两框架对同一批训练裁剪按相同步数记录 Loss，完整训练从同一份随机初值开始。 [前向 Log](docs/experiments/logs/forward_alignment.log) · [梯度 Log](docs/experiments/logs/gradient_alignment.log) · [优化器 Log](docs/experiments/logs/optimizer_alignment.log)

<!-- gopro-extended-results -->

## GoPro 完整训练 · batch=4、30,000 步

两框架使用相同的随机初值和样本计划，FP32，裁剪 256×256，各累计处理 120,000 个样本。训练过程中在同一组 20 张整图上验证，结束后分别评估全部 1,111 张 GoPro 测试图。以下指标均来自本次训练。 [训练和评估复核](docs/experiments/gopro_batch4_30000/metrics/summary.json)

| 指标 | PyTorch | Jittor |
| --- | ---: | ---: |
| 最终固定验证 PSNR | 29.4756 dB | 29.4841 dB |
| 全量整图 PSNR | 28.454873 dB | 28.422985 dB |
| 全量整图 SSIM | 0.90726938 | 0.90678465 |
| 训练墙钟（含验证、保存和续训） | 5.26 h | 6.35 h |
| 采样整卡显存峰值 | 7,659 MiB | 7,845 MiB |

两框架的全量平均 PSNR 相差 **0.03189 dB**。最后 100 步 Loss 的平均绝对差为 0.11281。每张 Loss 图的上半部分显示 1,000 步后向移动平均与完整 epoch 的均值，下半部分保留逐步原始 Loss。每个完整 epoch 为 4,206 步，末尾未满一轮的数据仍显示在原始曲线和移动平均中。 [训练 CSV](docs/experiments/gopro_batch4_30000/metrics/train_comparison.csv) · [验证 CSV](docs/experiments/gopro_batch4_30000/metrics/validation_comparison.csv) · [全量逐图 CSV](docs/experiments/gopro_batch4_30000/metrics/image_metrics_comparison.csv) · [图表来源](docs/experiments/gopro_batch4_30000/figures/figure_manifest.json) · [分段日志](docs/experiments/gopro_batch4_30000/logs/)

同一指标的两张图使用相同的横纵轴范围。

![PyTorch GoPro 训练 Loss 与趋势](docs/experiments/gopro_batch4_30000/figures/train_loss_pytorch.png)

![Jittor GoPro 训练 Loss 与趋势](docs/experiments/gopro_batch4_30000/figures/train_loss_jittor.png)

![PyTorch 固定验证集 PSNR](docs/experiments/gopro_batch4_30000/figures/val_psnr_pytorch.png)

![Jittor 固定验证集 PSNR](docs/experiments/gopro_batch4_30000/figures/val_psnr_jittor.png)

<details>
<summary>训练差值、SSIM、学习率、耗时、空间占用和恢复样例</summary>

![训练 Loss 绝对差](docs/experiments/gopro_batch4_30000/figures/training_loss_difference.png)

![PyTorch 固定验证集 SSIM](docs/experiments/gopro_batch4_30000/figures/val_ssim_pytorch.png)

![Jittor 固定验证集 SSIM](docs/experiments/gopro_batch4_30000/figures/val_ssim_jittor.png)

![PyTorch 学习率](docs/experiments/gopro_batch4_30000/figures/learning_rate_pytorch.png)

![Jittor 学习率](docs/experiments/gopro_batch4_30000/figures/learning_rate_jittor.png)

![完整训练耗时及分项](docs/experiments/gopro_batch4_30000/figures/training_run_time.png)

![整卡显存及主进程内存](docs/experiments/gopro_batch4_30000/figures/training_run_memory.png)

![最终 checkpoint 大小](docs/experiments/gopro_batch4_30000/figures/model_storage.png)

![两套最终权重恢复的同一张 GoPro 整图](docs/experiments/gopro_batch4_30000/figures/restoration_comparison.png)

</details>

[完整图表目录](docs/experiments/gopro_batch4_30000/figures/)包含本次复训图，以及按原始实验数据重新导出的短程、算子和独立 Benchmark 图。

<!-- /gopro-extended-results -->

## 独立 Benchmark

RTX 5060 上共完成 12 组 FP32 配置和 72 次独立运行。每组每框架重复 3 次，每次预热 20 步，随后各测 100 次推理或 50 次训练。表中的 P50 由原始延迟合并计算，吞吐取独立重复的中位数。

| 测试（batch=1） | PyTorch P50 / 吞吐 | Jittor P50 / 吞吐 |
| --- | ---: | ---: |
| 720×1280 整图推理 | 340.03 ms / 2.95 张/s | 1,212.92 ms / 0.86 张/s |
| 256×256 训练更新 | 131.53 ms / 7.44 张/s | 218.02 ms / 4.46 张/s |

256×256 训练探测中两边均完成 batch=6，batch=7、8 超时。可选 10,000 步训练和 1080p 测试未运行。 [PyTorch 性能 Log](docs/experiments/logs/benchmark_pytorch.log) · [Jittor 性能 Log](docs/experiments/logs/benchmark_jittor.log) · [逐配置性能 CSV](docs/experiments/metrics/benchmark_comparison.csv) · [逐进程性能 CSV](docs/experiments/metrics/benchmark_summary.csv) · [批量探测](docs/experiments/metrics/capacity_followup.json)

### 时间对比

柱高和误差条分别为 3 次独立运行的均值和样本标准差。两张图分别比较推理延迟和单次训练更新耗时，单位为毫秒。

![PyTorch 与 Jittor 在不同输入尺寸和 batch 下的推理延迟](docs/experiments/gopro_batch4_30000/figures/inference_time.png)

![PyTorch 与 Jittor 的单次训练更新耗时](docs/experiments/gopro_batch4_30000/figures/training_time.png)

### 空间占用对比

显存图展示整卡采样峰值，横线为各框架运行前的显存基线。整卡读数包含桌面等其他进程的占用，CPU RSS 则只计 Benchmark 主进程。两项均以 MiB 计。

![PyTorch 与 Jittor 推理时的整卡显存峰值及运行前基线](docs/experiments/gopro_batch4_30000/figures/inference_gpu_memory.png)

![PyTorch 与 Jittor 训练时的整卡显存峰值及运行前基线](docs/experiments/gopro_batch4_30000/figures/training_gpu_memory.png)

![PyTorch 与 Jittor 在推理和训练中的主进程 RSS 峰值](docs/experiments/gopro_batch4_30000/figures/cpu_memory.png)

[迁移报告](reports/migration_report.md) · [图表与日志归档](docs/experiments/archived_training/README.md)
