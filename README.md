# NAFNet Jittor

Jittor 版 NAFNet 图像去模糊网络，包含 GoPro-width32 的 NAFNetLocal、精确局部平均池化及算子对齐测试。模型接收 RGB FP32 `(N, 3, H, W)` 张量并返回同尺寸的原始浮点预测。上游实现和许可证见 [NAFNet 官方仓库](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4) 和 [LICENSE](LICENSE)。

## 实验结果

截至 2026-12-10，环境、精度对齐、单卡训练、Benchmark 和最终交付均通过验收。实验使用 WSL2 Ubuntu 24.04.5 LTS、RTX 5060 Laptop GPU（8,151 MiB）、PyTorch 2.7.1+cu128 和 Jittor 1.3.11.0。GoPro 数据包含 2,103 对训练原图、16,824 对 512×512 训练子图和 1,111 对测试整图。 [环境记录](artifacts/environment/environment.json) · [GoPro 数据清单](artifacts/baseline/dataset_manifest.json) · [迁移报告](reports/migration_report.md)

### GoPro 整图评估

以下分数均为 1,111 张 720×1280 整图的逐图均值。官方权重两行使用同一份 BasicSR 评分代码，从零训练两行使用双方共用的 NumPy/OpenCV 评分代码。

| 权重与框架 | 平均 PSNR（dB） | 平均 SSIM |
| --- | ---: | ---: |
| 官方公开参考 | 32.8705 | 0.9606 |
| 官方权重 · PyTorch 本机 | 32.87047732 | 0.9605815718 |
| 官方权重 · Jittor 本机 | 32.87047724 | 0.9605815745 |
| 从零训练 1,000 步 · PyTorch | 25.713198 | 0.86099425 |
| 从零训练 1,000 步 · Jittor | 25.715250 | 0.86098655 |

官方权重的 PSNR 均值绝对差为 8.23e−8 dB，逐图最大差为 1.72e−5 dB，SSIM 逐图最大差为 1.79e−7。从零训练模型的 PSNR 均值绝对差为 0.002052 dB，逐图差 P95 为 0.01601 dB，最大差为 0.07308 dB。 [官方公开参考](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4#image-deblurring) · [官方权重逐图复核](artifacts/alignment/phase3/final/gopro_alignment/image_metrics_summary.json) · [从零训练逐图结果](artifacts/alignment/phase6/final/image_metrics_comparison.csv)

### 权重、前向与短程训练对齐

| 验收项目 | 实测结果 |
| --- | --- |
| 权重转换 | 官方权重及种子 42 随机初值各 664 个 FP32 张量、17,111,907 个参数。转换回读字节一致。 |
| 基础算子 | 108 项通过，覆盖卷积、归一化、局部平均池化等算子及反向。 |
| 固定顺序前向 | 8 个原始输出和 240 个中间张量的 MAE 与 MaxAbs 均为 0。 |
| 训练组件 | 共享样本计划与 NPZ 的首步输入和 GT 逐元素一致，真实 GoPro 前两步 Loss 最大绝对差 1.91e−6。 |
| 梯度与 AdamW | 非零残差 NAFBlock 和完整 width32 共 16,200 项张量比较通过。完整网络第 1、10 步的 Loss、参数增量最大绝对差分别为 7.63e−6 和 1.19e−7。 |
| 固定裁剪 100 步 | Loss 平均绝对差 0.030185，最大差 0.364662。 |
| 共享 GoPro 计划 1,000 步（128×128） | 末 100 步 Loss 平均绝对差 0.023715，20 张固定验证图的平均 PSNR 差 0.008789 dB。 |
| 第 50 步恢复至第 100 步 | PyTorch 逐元素一致。Jittor 使用无重叠切片与矩阵乘法后，一阶动量最大差为 6.02e−8，通过原阈值 1e−7。 |

常规前向的合成压力样本超差、低对比样例的 SSIM 校准差异和 Jittor 常规卷积续训的初测超差均有原始记录。 [权重转换](artifacts/alignment/phase3/weight_alignment.log) · [算子 CSV](artifacts/alignment/phase2/operator_alignment.csv) · [前向初测](artifacts/alignment/phase3/forward_alignment.log) · [指标校准](artifacts/alignment/phase3/metric_calibration.json) · [训练组件](artifacts/alignment/phase4/audit_20261203/artifact_check.json) · [短程对齐](artifacts/alignment/phase5/final/summary.json)

### 单卡从零训练与断点续训

PyTorch 和 Jittor 分别使用 256×256 裁剪、batch=1、FP32 训练。Smoke 共 20 步，从第 10 步 checkpoint 恢复。正式实验各完成 1,000 次更新，累计各 1,000 个样本，从第 500 步 checkpoint 在独立进程续训。验证表按固定子集与更新步列出。

| 实验 / 验证样本数 | 更新步 | PyTorch PSNR（dB） | Jittor PSNR（dB） | PyTorch SSIM | Jittor SSIM |
| --- | --- | --- | --- | --- | --- |
| Smoke / 6 张 | 0 | 11.5037 | 11.5037 | 0.16337080 | 0.16337078 |
| Smoke / 6 张 | 10 | 24.1013 | 24.1013 | 0.66526992 | 0.66526995 |
| Smoke / 6 张 | 20 | 25.1772 | 25.1772 | 0.79996069 | 0.79996072 |
| 正式 / 20 张 | 0 | 11.7409 | 11.7409 | 0.15852359 | 0.15852360 |
| 正式 / 20 张 | 500 | 26.4313 | 26.4385 | 0.85935142 | 0.85907294 |
| 正式 / 20 张 | 1000 | 26.5045 | 26.5074 | 0.86087398 | 0.86077356 |

正式实验最后一步 Loss 分别为 −35.35966 和 −35.36755，末 100 步的 Loss 平均绝对差为 0.009521。两段合计墙钟分别为 276.68 s 和 493.99 s，含启动、验证、保存与续训。 [逐步训练记录](artifacts/alignment/phase6/final/train_comparison.csv) · [验证记录](artifacts/alignment/phase6/final/validation_comparison.csv) · [正式训练时间拆分](artifacts/benchmark/rtx5060_fp32_20261207/final/training_run_times.csv)

### 单卡训练配置探测

四个配置均用 5 步预热和 20 步测量。表中的显存为整卡采样峰值。

| 裁剪 / batch | 平均秒/步（PyTorch / Jittor） | 吞吐（张/s） | 整卡峰值（MiB） |
| --- | --- | --- | --- |
| 64×64 / 1 | 0.1126 / 0.2506 | 8.88 / 3.99 | 3,160 / 3,054 |
| 128×128 / 1 | 0.1078 / 0.2494 | 9.27 / 4.01 | 3,156 / 3,283 |
| 256×256 / 1 | 0.1737 / 0.2984 | 5.76 / 3.35 | 3,875 / 4,131 |
| 256×256 / 2 | 0.2627 / 0.4272 | 7.61 / 4.68 | 4,996 / 5,654 |

[训练探测原始汇总](artifacts/alignment/phase6/probe_summary.csv)

### FP32 Benchmark

每组配置在同一张 GPU 上按框架独立重复 3 次。推理每个窗口测 100 次，训练测 50 次，每次运行均先预热 20 次。延迟 P50/P95 根据三次重复的逐次延迟合并计算，吞吐、整卡显存峰值和主进程 RSS 峰值取三次进程结果的中位数。每个比较单元格按 PyTorch / Jittor 顺序列出。

| 模式 | 输入 / batch | P50（ms） | P95（ms） | 吞吐（张/s） | GPU 峰值（MiB） | CPU RSS 峰值（MiB） |
| --- | --- | --- | --- | --- | --- | --- |
| 推理 | 128×128 / 1 | 18.44 / 24.11 | 31.38 / 28.67 | 57.28 / 46.31 | 3,130 / 3,043 | 1,258 / 656 |
| 推理 | 128×128 / 2 | 22.63 / 35.20 | 30.46 / 40.85 | 87.98 / 63.76 | 2,924 / 3,000 | 1,285 / 651 |
| 推理 | 256×256 / 1 | 25.78 / 47.83 | 31.62 / 54.57 | 40.52 / 22.44 | 2,921 / 3,139 | 1,361 / 649 |
| 推理 | 256×256 / 2 | 47.81 / 82.07 | 60.37 / 92.73 | 44.83 / 24.59 | 3,171 / 3,422 | 1,270 / 650 |
| 推理 | 256×256 / 4 | 78.64 / 143.02 | 95.16 / 159.47 | 49.87 / 28.98 | 3,355 / 3,579 | 1,260 / 657 |
| 推理 | 512×512 / 1 | 95.70 / 358.71 | 125.25 / 414.90 | 10.36 / 2.78 | 3,602 / 3,917 | 1,335 / 719 |
| 推理 | 512×512 / 2 | 187.94 / 722.35 | 204.48 / 772.17 | 10.64 / 2.77 | 3,831 / 4,556 | 1,334 / 792 |
| 整图推理 | 720×1280 / 1 | 340.03 / 1,212.92 | 390.58 / 1,341.17 | 2.95 / 0.86 | 4,913 / 6,700 | 1,337 / 902 |
| 整图推理 | 1080×1920 / 1 | NOT_RUN | — | — | — | — |
| 训练 | 128×128 / 1 | 79.20 / 156.55 | 96.92 / 189.91 | 12.61 / 6.29 | 3,346 / 3,349 | 1,575 / 689 |
| 训练 | 128×128 / 2 | 93.58 / 184.69 | 108.83 / 217.31 | 21.98 / 10.70 | 3,600 / 3,860 | 1,652 / 670 |
| 训练 | 256×256 / 1 | 131.53 / 218.02 | 154.92 / 266.53 | 7.44 / 4.46 | 4,044 / 4,277 | 1,577 / 691 |
| 训练 | 256×256 / 2 | 198.19 / 316.42 | 223.87 / 352.02 | 10.46 / 6.36 | 5,307 / 6,027 | 1,580 / 672 |

正式矩阵的 72 次运行均成功，PyTorch 在 12 组已测配置的 P50 均较低。整卡显存含 Windows/WSL 图形进程等同卡占用，采样间隔约 100 ms。CPU RSS 只计主进程。 [逐配置 CSV](artifacts/benchmark/rtx5060_fp32_20261207/final/benchmark_comparison.csv) · [逐进程 CSV](artifacts/benchmark/rtx5060_fp32_20261207/final/benchmark_summary.csv) · [运行状态](artifacts/benchmark/rtx5060_fp32_20261207/run_status.csv)

| 模型与存储 | PyTorch | Jittor |
| --- | --- | --- |
| 参数数量 | 17,111,907 | 17,111,907 |
| FP32 参数理论字节数 | 68,447,628 | 68,447,628 |
| 权重 checkpoint 字节数 | 68,681,359 | 68,491,581 |
| 训练 checkpoint 字节数 | 206,159,413 | 205,479,114 |

[实际模型文件及哈希](artifacts/benchmark/rtx5060_fp32_20261207/final/model_storage.csv)

| 其他测试 | 状态与结果 |
| --- | --- |
| 256×256 训练批量容量 | 双方均完整验证到 batch=6。batch=7 和 8 分别超过 180 s 和 600 s 上限，硬显存上限未知。 |
| 可选 1080p 整图 | `NOT_RUN` |
| 推荐 10,000 步训练 | `NOT_RUN`，仅优化更新的估算耗时为 PyTorch 0.48 h、Jittor 0.83 h。 |
| 20,000–50,000 步扩展训练及官方 200,000 步规模 | `NOT_RUN` |
| 受控冷缓存、纯 JIT 时间及专属缓存大小 | `N/A`，已有进程准备和首次执行时间，缓存标记为 warm/unknown。 |

[容量补测](artifacts/benchmark/rtx5060_fp32_20261207/capacity_followup.json) · [训练预算与状态](artifacts/alignment/phase6/final/summary.json)

### 图表与验收

| 内容 | 实测图表 |
| --- | --- |
| 训练及验证 | [训练 Loss](artifacts/figures/train_loss.png) · [验证 PSNR](artifacts/figures/val_psnr.png) · [验证 SSIM](artifacts/figures/val_ssim.png) · [学习率](artifacts/figures/learning_rate.png) |
| 数值对齐 | [短程 Loss](artifacts/figures/loss_alignment.png) · [Loss 差值](artifacts/figures/loss_difference.png) · [逐层误差](artifacts/figures/layer_error.png) · [梯度误差](artifacts/figures/gradient_error.png) |
| 时间与吞吐 | [推理延迟](artifacts/figures/inference_time.png) · [训练延迟](artifacts/figures/training_time.png) · [吞吐](artifacts/figures/throughput.png) · [进程准备与首次执行](artifacts/figures/cold_start.png) |
| 资源与存储 | [推理显存](artifacts/figures/inference_gpu_memory.png) · [训练显存](artifacts/figures/training_gpu_memory.png) · [CPU RSS](artifacts/figures/cpu_memory.png) · [模型存储](artifacts/figures/model_storage.png) |
| 恢复样例 | [模糊输入、GT、两框架恢复图及像素差](artifacts/figures/restoration_comparison.png) |

最终验收为 `PASS`，19 项 CUDA 回归测试通过。机器验收复算了两套权重、两组全量整图比较、两框架合计 2,040 步 Smoke 及正式训练记录、72 次 Benchmark 和 17 张图的来源哈希。 [阶段记录](TASKS.md) · [验收 JSON](artifacts/verification/migration_audit.json) · [回归日志](artifacts/verification/unittest.log) · [图表来源与 SHA256](artifacts/figures/figure_manifest.json)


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

测试依赖 NumPy、PyYAML、已有的 Jittor CUDA 环境和迁移工作区中导出的参考 NPZ。将相关参考文件放入仓库根目录的 `artifacts/baseline/` 和 `artifacts/alignment/phase2/`。预期路径见 [test_operator_alignment.py](jittor/tests/test_operator_alignment.py)，验收阈值见 [alignment.yml](configs/alignment.yml)。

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

python jittor/export_reference.py --config configs/gopro_forward_alignment.yml \
  --output "$phase3/repro_forward"

python jittor/evaluate.py --weights "$phase3/pretrained_weights.pkl" \
  --dataset datasets/GoPro/test --manifest artifacts/baseline/dataset_manifest.json \
  --output "$phase3/repro_gopro" --save-images
```

前向验收依赖配置列出的参考 NPZ、权重和清单。准备好对应文件后，`gopro_forward_alignment.yml` 会启用固定 FP32 累加顺序，输出原始张量和逐层 CSV。实测 8 个固定用例的原始输出和 240 个中间张量逐元素一致。 [前向配置](configs/gopro_forward_alignment.yml)

GoPro 评估读取配对的 `input.lmdb` 和 `target.lmdb` 并输出逐图 CSV。正式验收用固定的官方 BasicSR 指标对两边的恢复 PNG 评分，再用 `tools/compare_gopro.py` 按图像 ID 对照。Jittor 常规 FP32 推理在 1,111 张 720×1280 整图上得到平均 PSNR 32.870477 dB 和 SSIM 0.96058157。Jittor 独立评估使用 NumPy/OpenCV 的 3D SSIM，低对比度样本的分数可与官方实现有差异。 [逐图对照脚本](tools/compare_gopro.py)

## Phase 4 GoPro 训练与断点恢复

训练从 GoPro 的 512×512 blur/sharp 子图 LMDB 同步读取样本。样本计划保存每一步的图片 ID、裁剪坐标、增强、microbatch 分组和输入/GT 哈希。读取时将图像转为 RGB FP32 NCHW，并逐样本核验转换后数组的哈希。训练以 PSNRLoss、全局 L2 梯度裁剪和 AdamW 更新模型，自第 2 步起在更新前推进余弦学习率。 [数据流](tools/gopro_data.py) · [训练步骤](jittor/nafnet_jt/training.py)

在仓库根目录和 Jittor 环境中，使用上文的 CUDA 环境变量。训练依赖 `artifacts/baseline/dataset_manifest.json`、`datasets/GoPro/` 和 Phase 3 转换的随机初值 `artifacts/alignment/phase3/initial_weights.pkl`。每次复验选用新的 run ID。

```bash
python -u jittor/train.py --config configs/smoke.yml --run-id phase4_repro --max-steps 2
python -u jittor/train.py --config configs/smoke.yml --run-id phase4_repro \
  --resume artifacts/runs/phase4_repro/checkpoints/training_step_000002.pkl
```

`--max-steps` 是本次停止时的全局更新步数。上述命令保留 4 步的样本计划和余弦配置，续训另建运行段并从第 3 步继续。每段保存解析后的配置、日志、逐步训练 CSV、验证 CSV 和 checkpoint。`weights_step_*.pkl` 用于 `evaluate.py` 或通过 YAML 的 `initial_weights`、`pretrained_weights` 初始化模型。完整续训用 `training_step_*.pkl`，其中保存模型、AdamW 动量及计数、当前 LR、样本游标和随机状态。 [训练入口](jittor/train.py) · [断点实现](jittor/nafnet_jt/checkpoint.py)

可在独立 PyTorch 环境中回放相同的训练样本。以下命令使用对应的 PyTorch 随机初值和相同的 `T_max=4`。需要重复单个固定更新时，可改用 `--fixture artifacts/runs/phase4_repro/first_update.npz`，并去掉两个 LMDB 路径参数。

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u pytorch/migration_tools/train_reference.py \
  --sample-plan artifacts/runs/phase4_repro/sample_plan.json \
  --train-input datasets/GoPro/train/blur_crops.lmdb \
  --train-target datasets/GoPro/train/sharp_crops.lmdb \
  --initial-weights artifacts/baseline/initial_weights.npz \
  --steps 2 --schedule-steps 4 --output artifacts/alignment/phase4/pytorch_repro
```

`configs/smoke.yml` 用于 4 步组件验收。`configs/gopro_single_gpu.yml` 的裁剪尺寸为 256×256，学习率按 1,000 步配置。可传入 `--max-steps 2` 做限步探测，同时保留原调度参数。两份配置均使用 256×256 的 Local 参考尺寸。 [Smoke 配置](configs/smoke.yml) · [单卡配置](configs/gopro_single_gpu.yml)

## Phase 5 反向与短程训练对齐

用两个独立的 CUDA FP32 进程比较 GoPro 训练。先在非零 `beta/gamma` 的 NAFBlock 上比较梯度，再对完整 width32 比较第 1、10 步的原始输出、Loss、裁剪前后梯度、AdamW 动量和实际参数增量。后续实验用固定的 64×64 裁剪重复 100 步，另用 1,000 个真实 128×128 裁剪各训练 1,000 步。真实序列的第 500、1,000 步验证使用清单中的前 20 张 GoPro 测试整图和双方共用的 NumPy/OpenCV 指标。阈值和近零规则见 [alignment.yml](configs/alignment.yml)。

从仓库根目录生成共享样本计划。在已有的两个框架环境中顺序运行，Jittor 使用前文的 CUDA 设置，两套环境均设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。已有实验使用过下列路径。复验时指定新的证据目录，并在 Phase 5 YAML 的 `logging.run_root` 中指定新的运行目录，让两框架的同名运行记录写到同一个新根目录。

```bash
p=artifacts/alignment/phase5
runs=artifacts/runs
mkdir -p "$p"
python tools/prepare_sample_plan.py --config configs/fixed_batch_alignment.yml --fixed-batch --output "$p/fixed_plan.json"
python tools/prepare_sample_plan.py --config configs/gopro_training_alignment.yml --output "$p/gopro_plan.json"

# PyTorch，再切换到 Jittor
python pytorch/migration_tools/align_block.py --output "$p/torch_block"
python jittor/align_block.py --fixture "$p/torch_block/fixture.npz" --output "$p/jittor_block"

# Jittor 固定批次
python -u jittor/train.py --config configs/fixed_batch_alignment.yml --sample-plan "$p/fixed_plan.json" \
  --snapshot-step 1 --snapshot-step 10 --run-id phase5_jittor_fixed

# 切换到 PyTorch
torch_train=(python -u pytorch/migration_tools/train_reference.py
  --train-input datasets/GoPro/train/blur_crops.lmdb
  --train-target datasets/GoPro/train/sharp_crops.lmdb
  --initial-weights artifacts/baseline/initial_weights.npz)
"${torch_train[@]}" --sample-plan "$p/fixed_plan.json" --steps 100 --schedule-steps 100 \
  --snapshot-step 1 --snapshot-step 10 --checkpoint-every 50 --output "$runs/phase5_torch_fixed"
"${torch_train[@]}" --sample-plan "$p/gopro_plan.json" --steps 1000 --schedule-steps 1000 \
  --snapshot-step 0 --checkpoint-every 500 --validation-root datasets/GoPro/test \
  --manifest artifacts/baseline/dataset_manifest.json --validation-every 500 --validation-images 20 \
  --output "$runs/phase5_torch_gopro"

# Jittor 真实序列
python -u jittor/train.py --config configs/gopro_training_alignment.yml --sample-plan "$p/gopro_plan.json" \
  --run-id phase5_jittor_gopro
```

从第 50 步 checkpoint 启动独立进程，比较后续 50 步以及最终参数和优化器状态。Jittor 的续训复验使用 `resume_alignment.yml`，启用无重叠切片和矩阵乘法的训练卷积，以消除原有卷积反向的原子加法引入的累加顺序变化。该配置的第 1、10 步也与 PyTorch 参考逐参数对照。各框架分别运行自己的续训及验收命令。最后用两套环境之一运行公共比较工具，绘图使用含 Matplotlib 的 `nafnet_jittor` 环境。

```bash
# PyTorch
"${torch_train[@]}" --sample-plan "$p/fixed_plan.json" --steps 100 --schedule-steps 100 \
  --checkpoint-every 50 --resume "$runs/phase5_torch_fixed/training_step_000050.pt" \
  --output "$runs/phase5_torch_resume"
python pytorch/migration_tools/check_resume.py --continuous "$runs/phase5_torch_fixed" \
  --resumed "$runs/phase5_torch_resume" --output "$p/torch_resume.json"

# Jittor
python -u jittor/train.py --config configs/resume_alignment.yml --sample-plan "$p/fixed_plan.json" \
  --snapshot-step 1 --snapshot-step 10 --run-id phase5_jittor_stable_fixed
python -u jittor/train.py --config configs/resume_alignment.yml --run-id phase5_jittor_stable_resume \
  --resume "$runs/phase5_jittor_stable_fixed/checkpoints/training_step_000050.pkl"
python jittor/check_resume.py --continuous "$runs/phase5_jittor_stable_fixed" \
  --resumed "$runs/phase5_jittor_stable_resume" --output "$p/jittor_resume_stable.json"

python tools/compare_alignment.py --reference "$p" --runs "$runs" --output "$p/final" \
  --jittor-resume-report "$p/jittor_resume_stable.json" \
  --jittor-resume-snapshots "$runs/phase5_jittor_stable_fixed"
python tools/plot_results.py --artifacts "$p/final"
```

## Phase 6 单卡训练、验证与续训

在 RTX 5060 Laptop GPU 上对完整 width32 做了 64、128、256 裁剪的 FP32 更新探测。每个配置独立运行 25 步，取后 20 步计算更新耗时。使用 `tools/monitor_resources.py` 每约 100 ms 记录整卡显存，包含桌面和其他进程的占用。最终配置为 256×256、batch=1、梯度累积 1，保留 256×256 的 Local 参考尺寸。 [探测原始记录](artifacts/alignment/phase6) · [探测汇总](artifacts/alignment/phase6/probe_summary.csv)

两框架共享随机初值和 GoPro 样本计划。Smoke 为 20 步、6 张固定验证整图，在第 10 步保存并启动新进程续训。主实验为 1,000 步、20 张验证整图，分别在第 0、500、1,000 步验证，在第 500 步从完整 checkpoint 恢复。 [Smoke 配置](configs/single_gpu_smoke_validation.yml) · [主训练配置](configs/single_gpu_gopro_validation.yml)

以下命令从仓库根目录执行。先准备共享计划，然后在 Jittor 和 PyTorch 已有环境中顺序运行各自的两个进程。CUDA 环境设置同前文。在复验时使用新的运行 ID 和输出目录。将变量改为 `case=smoke`、`mid=10`、`total=20`、`images=6` 可复验 Smoke。

```bash
case=gopro
mid=500
total=1000
images=20
p=artifacts/alignment/phase6/repro
mkdir -p "$p"
config="configs/single_gpu_${case}_validation.yml"
python tools/prepare_sample_plan.py --config "$config" --output "$p/${case}_plan.json"
printf -v ckpt '%06d' "$mid"

# Jittor
run="phase6_jittor_${case}_repro"
python tools/monitor_resources.py --output "$p/$run" -- python -u jittor/train.py \
  --config "$config" --sample-plan "$p/${case}_plan.json" --max-steps "$mid" --run-id "$run"
python tools/monitor_resources.py --output "$p/${run}_resume" -- python -u jittor/train.py \
  --config "$config" --resume "artifacts/runs/$run/checkpoints/training_step_$ckpt.pkl" \
  --run-id "${run}_resume"

# PyTorch
run="phase6_torch_${case}_repro"
torch_train=(python -u pytorch/migration_tools/train_reference.py
  --train-input datasets/GoPro/train/blur_crops.lmdb --train-target datasets/GoPro/train/sharp_crops.lmdb
  --initial-weights artifacts/baseline/initial_weights.npz --sample-plan "$p/${case}_plan.json"
  --steps "$total" --schedule-steps "$total" --snapshot-step 0 --checkpoint-every "$mid"
  --validation-root datasets/GoPro/test --manifest artifacts/baseline/dataset_manifest.json
  --validation-every "$mid" --validation-images "$images" --validate-start)
python tools/monitor_resources.py --output "$p/$run" -- "${torch_train[@]}" \
  --max-steps "$mid" --output "artifacts/runs/$run"
python tools/monitor_resources.py --output "$p/${run}_resume" -- "${torch_train[@]}" \
  --resume "artifacts/runs/$run/training_step_$ckpt.pt" --output "artifacts/runs/${run}_resume"
```

最终模型分别使用两框架的评估入口读取权重文件。PyTorch 对照分数启用 `--common-metrics`，与 Jittor 使用相同的 NumPy/OpenCV 口径。两边都可以通过 `--save-image-id` 保存同一个图像 ID 的恢复结果。 [全量评估实际命令](artifacts/alignment/phase6/run_evaluation.sh)

本机 1,000 步最终模型完成了 1,111 张 GoPro 整图评估。PyTorch 平均 PSNR/SSIM 为 25.7132 dB / 0.860994，Jittor 为 25.7152 dB / 0.860987。验收脚本核查训练步数、样本计划、checkpoint 路径、评估权重哈希和逐图分数。 [验收汇总](artifacts/alignment/phase6/final/summary.json)

```bash
python tools/check_single_gpu_training.py --evidence artifacts/alignment/phase6 \
  --output artifacts/alignment/phase6/recheck --include-full-evaluation
```

## GPU Benchmark

`configs/benchmark.yml` 定义 width32 NAFNetLocal 的 FP32 测试矩阵。推理加载已核验的官方权重，训练加载已核验的随机初值。两框架使用相同的固定输入、批量、精确 Local 池化与原始图像尺寸。训练步包括前向、PSNRLoss、反向、全局 L2 裁剪和 AdamW。梯度裁剪在设备上计算，数据读取、传输、指标计算和 checkpoint 写入均在计时窗口之外。学习率固定为 0.001。

每个配置运行三个独立进程。每次先记录进程准备时间和首次模型执行，再执行 20 次预热。推理测 100 次、训练测 50 次，逐次同步延迟和连续提交吞吐使用相同的次数分别测量。Jittor 在每次调用中提交惰性结果，吞吐窗口仅在首尾显式同步设备。工作区已有缓存保留，结果的缓存口径为 `warm_or_unknown`。整卡显存用 `nvidia-smi` 每约 100 ms 采样，包含桌面及其他进程占用。WSL 的 `/proc` 同间隔采样主进程 RSS。

在 WSL 的仓库根目录执行，沿用本机已有 CUDA 路径和前文的 Jittor 设置。换一个输出目录可保留原始实验记录。

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
torch_python="$HOME/miniconda3/envs/nafnet/bin/python"
jt_python="$HOME/miniconda3/envs/nafnet_jittor/bin/python"
output=artifacts/benchmark/rtx5060_fp32_repro

"$torch_python" -u tools/run_benchmark.py --config configs/benchmark.yml \
  --pytorch "$torch_python" --jittor "$jt_python" --output "$output"

python3 tools/summarize_benchmark.py --input "$output" --output "$output/summary" \
  --training-runs artifacts/runs/phase6_torch_gopro{,_resume} artifacts/runs/phase6_jittor_gopro{,_resume}
```

`benchmark_summary.csv` 逐进程记录统计值和采样口径，`benchmark_comparison.csv` 比较同一配置的三次重复，`model_storage.csv` 记录参数量、FP32 理论大小及真实 checkpoint 字节数。相同的 256×256 训练配置另有批量容量探测。可选 1080p 整图可在运行时添加 `--include-optional`。

本机 12 组配置的 72 次正式运行已完成。256×256 训练的最大完整验证批量为 6，批量 7 和 8 的容量测试超时。 [逐配置结果](artifacts/benchmark/rtx5060_fp32_20261207/final/benchmark_comparison.csv) · [原始运行目录](artifacts/benchmark/rtx5060_fp32_20261207) · [容量补测](artifacts/benchmark/rtx5060_fp32_20261207/capacity_followup.json)

## 迁移报告与交付验收

[迁移报告](reports/migration_report.md) 汇总官方权重的精度对齐、从零训练、续训以及同卡性能测试。[图表来源清单](artifacts/figures/figure_manifest.json) 记录 17 张图和输入文件的 SHA256。[验收记录](artifacts/verification/migration_audit.json) 保存完整复核状态。

在仓库根目录使用含 NumPy、PyYAML、Pillow 和 Matplotlib 的现有环境运行。可为重绘产物指定新目录。

```bash
conda activate nafnet_jittor
python tools/plot_results.py --artifacts artifacts --output artifacts/figures_repro
python tools/check_artifacts.py --artifacts artifacts --figures artifacts/figures_repro
```

需要核查已交付图表时，运行 `python tools/check_artifacts.py --artifacts artifacts`。
