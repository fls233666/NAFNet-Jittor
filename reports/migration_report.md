# NAFNet GoPro-width32 · PyTorch → Jittor 迁移报告

验收日期为 2026-12-10。推理、训练和性能数据来自同一台 WSL 单卡工作站。下表的完整 GoPro 指标均按 1,111 张 720×1280 整图逐图评分后取均值。

| 实测项目 | PyTorch | Jittor | 差异或口径 |
| --- | ---: | ---: | --- |
| 参数量 | 17,111,907 | 17,111,907 | 664 个 FP32 张量 |
| 官方权重 全量 PSNR / SSIM | 32.87047732 dB / 0.96058157 | 32.87047724 dB / 0.96058157 | 双方统一由官方 BasicSR 评分 |
| 从零训练更新步 / 样本数 | 1,000 / 1,000 | 1,000 / 1,000 | 256×256，batch=1，累积 1 |
| 从零训练 全量 PSNR / SSIM | 25.713198 dB / 0.86099425 | 25.715250 dB / 0.86098655 | 统一 NumPy/OpenCV 口径 |
| 第 1,000 步训练 Loss | −35.35966 | −35.36755 | 同一个训练裁剪 |
| 1,000 步训练墙钟 | 276.68 s | 493.99 s | 含启动、验证、保存与续训 |
| 720p 推理 P50 / P95 | 340.03 / 390.58 ms | 1,212.92 / 1,341.17 ms | batch=1，FP32 |
| 256×256 训练 P50 / P95 | 131.53 / 154.92 ms | 218.02 / 266.53 ms | batch=1，FP32 |
| 720p 推理吞吐 | 2.95 张/s | 0.86 张/s | 同步窗口，重复间中位数 |
| 256×256 训练吞吐 | 7.44 张/s | 4.46 张/s | 同步窗口，重复间中位数 |
| 720p 推理整卡显存峰值 | 4,913 MiB | 6,700 MiB | 各进程采样峰值的中位数 |
| 256×256 训练整卡显存峰值 | 4,044 MiB | 4,277 MiB | 各进程采样峰值的中位数 |
| 720p 推理主进程 RSS 峰值 | 1,336.69 MiB | 902.15 MiB | 各进程采样峰值的中位数 |

官方公开的 width32 指标为 32.8705 dB 和 0.9606 SSIM。上表的两组本机全量结果分别使用官方预训练权重和本机从随机初值训练得到的权重。共享 NumPy/OpenCV 3D SSIM 与官方实现有可测差异，跨两组数字比较时需保留评分口径。 [官方 GoPro 模型说明](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4#image-deblurring) · [预训练整图对齐](../artifacts/alignment/phase3/final/gopro_alignment/image_metrics_summary.json) · [从零训练复核](../artifacts/alignment/phase6/final/summary.json) · [Benchmark 比较](../artifacts/benchmark/rtx5060_fp32_20261207/final/benchmark_comparison.csv)

## GoPro batch=4、5,000 步复训

PyTorch 与 Jittor 使用相同的 FP32 NAFNetLocal-width32、256×256 裁剪、batch=4、随机初始权重和 GoPro 样本计划。各读取 20,000 个裁剪样本，从第 1,000 步独立续训。此前 1,000 步和独立 Benchmark 表对应各自的实验配置。

| 指标 | PyTorch | Jittor |
| --- | ---: | ---: |
| 第 5,000 步固定 20 张验证 PSNR | 27.1735 dB | 27.1555 dB |
| 1,111 张整图 PSNR | 26.356142 dB | 26.344069 dB |
| 1,111 张整图 SSIM | 0.87117625 | 0.87087223 |
| 训练墙钟 | 60.1 min | 88.9 min |
| 整卡采样峰值 | 7,638 MiB | 7,661 MiB |

[复训验收](../docs/experiments/gopro_batch4/metrics/summary.json) · [Loss 曲线](../docs/experiments/gopro_batch4/figures/train_loss.png) · [验证 PSNR](../docs/experiments/gopro_batch4/figures/val_psnr.png) · [验证 SSIM](../docs/experiments/gopro_batch4/figures/val_ssim.png) · [恢复图](../docs/experiments/gopro_batch4/figures/restoration_comparison.png)

## 环境与迁移范围

GPU 为 NVIDIA GeForce RTX 5060 Laptop GPU，计算能力 12.0，设备报告 8,151 MiB，驱动 621.14。WSL2 使用 Ubuntu 24.04.5 LTS，PyTorch 2.7.1+cu128 与 Jittor 1.3.11.0 分别运行在 `nafnet` 和 `nafnet_jittor`，CUDA Toolkit 为 12.8.93。官方 PyTorch checkout 固定在 `2b4af71ebe098a92a75910c233a3965a3e93ede4`，独立参考入口位于 `pytorch/migration_tools/`。Jittor 入口在 `jittor/`，数据、绘图和核查脚本位于 `tools/`。 [环境记录](../artifacts/environment/environment.json) · [本机 Benchmark 元数据](../artifacts/benchmark/rtx5060_fp32_20261207/environment.json)

本项目移植 GoPro 去模糊使用的 NAFNetLocal width32。编码块数为 `[1, 1, 1, 28]`，中间块数为 1，解码块数为 `[1, 1, 1, 1]`。网络将 RGB FP32 输入补至 16 的倍数，经编码器、跳连及 PixelShuffle 解码后裁回原图。256×256 的参考训练尺寸确定精确 Local 池化窗口。以下路径适合按张量流阅读。 [官方 NAFNet](../pytorch/basicsr/models/archs/NAFNet_arch.py)

| 阅读位置 | 与 PyTorch 基线的对应关系 |
| --- | --- |
| [算子](../jittor/nafnet_jt/models/ops.py) | 通道归一化、SimpleGate 和卷积，Jittor CUDA 训练使用矩阵乘法实现标准卷积 |
| [网络](../jittor/nafnet_jt/models/nafnet.py) | NAFBlock 的门控、通道注意力、两条残差与 NAFNetLocal 的跳连 |
| [局部池化](../jittor/nafnet_jt/models/local_arch.py) | 与官方 LocalAvgPool 的窗口和边界规则对应 |
| [数据](../tools/gopro_data.py) | 共享 LMDB、同步裁剪和数据增强、输入与目标哈希检查 |
| [训练](../jittor/nafnet_jt/training.py) | PSNRLoss、Jittor 原生 AdamW、全局裁剪和余弦学习率 |
| [断点](../jittor/nafnet_jt/checkpoint.py) | 模型、AdamW 状态、步数、样本游标与随机状态 |

## 数据、权重与精度验收

GoPro 含 2,103 对训练原图、16,824 对 512×512 训练子图和 1,111 对测试整图。训练从成对的 blur/sharp LMDB 同步裁剪，读取记录的图像 ID、坐标和几何变换。固定计划保存转换后 RGB FP32 数组的哈希。官方 checkpoint 和种子 42 的随机初值分别由 PyTorch 导出 NPZ，再在 Jittor 中逐键转换为 PKL。两套各 664 项，名称、shape、dtype 和回读字节一致。 [数据清单](../artifacts/baseline/dataset_manifest.json) · [权重转换证据](../artifacts/alignment/phase3/weight_alignment.log)

基础算子验收覆盖 108 项。常规 GPU 前向在部分合成压力样本中因卷积和归约舍入顺序产生超差。固定 FP32 运算顺序的复验中，8 个原始输出和 240 个中间张量的 MAE 与 MaxAbs 均为 0。官方权重的全量 GoPro 评估走常规推理路径，Jittor 无损输出由相同的 BasicSR 代码重评分。两框架的平均 PSNR 差为 8.23e−8 dB，逐图最大差为 1.72e−5 dB，SSIM 逐图最大差为 1.79e−7。普通评分实现曾在低对比校准样例出现约 0.00106 的 SSIM 差异。 [算子记录](../artifacts/alignment/phase2/operator_alignment.csv) · [常规前向初测](../artifacts/alignment/phase3/forward_alignment.log) · [固定顺序结果](../artifacts/alignment/phase3/final/forward_ordered/layer_alignment.csv) · [指标校准](../artifacts/alignment/phase3/metric_calibration.json)

反向和参数更新从非零残差 NAFBlock 开始，再核对完整 width32。16,200 项比较通过，完整网络第 1、10 步的 Loss 最大绝对差为 7.63e−6，参数增量最大绝对差为 1.19e−7。100 步固定裁剪的 Loss 平均绝对差为 0.030185。1,000 步共享 GoPro 计划的末 100 步平均绝对差为 0.023715，最终 20 张固定验证图的平均 PSNR 差为 0.008789 dB。 [逐步与续训对齐](../artifacts/alignment/phase5/final/summary.json) · [梯度误差](../artifacts/figures/gradient_error.png) · [逐层误差](../artifacts/figures/layer_error.png)

## 单卡从零训练和恢复

20 步 Smoke 从第 10 步恢复，6 张固定验证图的最终均值均约 25.1772 dB。正式 1,000 步训练在第 500 步保存完整状态，双方从断点启动独立进程继续训练。更新步、样本游标和 LR 连续，第 1,000 步的 20 张固定验证子集分别得到 26.5045 和 26.5074 dB。末 100 步 Loss 平均绝对差为 0.009521。全量训练后评估的逐图 PSNR 差 P95 为 0.01601 dB，最大差为 0.07308 dB。 [训练曲线](../artifacts/figures/train_loss.png) · [验证 PSNR](../artifacts/figures/val_psnr.png) · [验证 SSIM](../artifacts/figures/val_ssim.png) · [逐图完整评估](../artifacts/alignment/phase6/final/image_metrics_comparison.csv)

第 50 步断点到第 100 步的专门续训对齐中，PyTorch 的 Loss、参数及动量逐元素一致。Jittor 常规卷积反向的原子累加可改变运算顺序，两个进程从同一断点恢复时也观测到一阶动量差。启用无重叠切片和矩阵乘法后，一阶动量最大差降为 6.02e−8，通过原 1e−7 阈值。正式 256×256 训练使用常规卷积路径并验收步数连续性及状态内容。 [首次超差](../artifacts/alignment/phase5/jittor_resume.json) · [指定卷积路径复验](../artifacts/alignment/phase5/jittor_resume_stable.json) · [正式训练状态检查](../artifacts/alignment/phase6/jittor_checkpoint_check.json)

## 时间、空间与适用条件

12 组必测配置各有三个独立进程重复。两框架使用相同的设备端输入、初值、架构和 FP32 设置，关闭 AMP 与 TF32。先记录进程准备和第一次执行，再预热 20 次。推理每个测量窗口 100 次，训练每个窗口 50 次。逐次延迟在每次调用后同步 GPU，吞吐窗口在首尾同步。训练窗口包含前向、PSNRLoss、反向、全局梯度裁剪和 AdamW，保存 checkpoint、数据读取和传输放在窗外。 [测试配置](../configs/benchmark.yml) · [逐进程及原始路径](../artifacts/benchmark/rtx5060_fp32_20261207/final/benchmark_summary.csv)

本机设置下，PyTorch 在 12 组配置的 P50 均更低。两框架 P50 比值在 720p 推理约为 3.57，在 256×256、batch=1 的训练约为 1.66，分子为 Jittor 延迟。Jittor 的主进程采样 RSS 在这 12 组中较低。多数配置的整卡峰值中位数由 PyTorch 占用更少。桌面进程等背景占用在采样中波动，显存曲线同时展示起始基线，图中的整卡 MiB 无法直接归因于框架分配器。 [推理延迟](../artifacts/figures/inference_time.png) · [训练延迟](../artifacts/figures/training_time.png) · [吞吐](../artifacts/figures/throughput.png) · [推理显存](../artifacts/figures/inference_gpu_memory.png) · [训练显存](../artifacts/figures/training_gpu_memory.png) · [CPU RSS](../artifacts/figures/cpu_memory.png)

参数理论大小均为 68,447,628 字节。PyTorch 权重文件与完整训练状态分别为 68,681,359 和 206,159,413 字节，Jittor 分别为 68,491,581 和 205,479,114 字节，取自同一 1,000 步实验的最终 checkpoint。WSL 整卡显存和主进程 RSS 约每 100 ms 采样，短瞬态峰值可能漏采。性能图以三次进程结果的均值和样本标准差画柱及误差条。首页延迟来自合并后的原始 P50/P95，首页吞吐和资源取独立重复间中位数。 [模型存储](../artifacts/figures/model_storage.png) · [正式训练的墙钟、数据与计算时间](../artifacts/benchmark/rtx5060_fp32_20261207/final/training_run_times.csv)

| 未完成或有条件的测试 | 状态与记录 |
| --- | --- |
| 10,000 步推荐训练 | `NOT_RUN`。仅优化更新预计两框架合计约 1.31 小时，另计评估和保存。 |
| 20,000–50,000 步扩展和官方 200,000 步规模 | `NOT_RUN`。本机报告以单卡 1,000 步为训练口径。 |
| 可选 1080p 整图 | `NOT_RUN`。每框架三条未运行记录保留在矩阵。 |
| 256×256 训练的最大批量 | 双方 batch=6 完整通过。batch=7 和 8 分别在 180 秒和 600 秒上限超时。硬显存上限仍未知，正式矩阵无 OOM。 |
| 受控冷缓存、纯 JIT 时间和专属 JIT 缓存大小 | `N/A`。保留 warm/unknown 缓存的进程准备和首次运行数据。 |

[容量补测](../artifacts/benchmark/rtx5060_fp32_20261207/capacity_followup.json) · [进程准备和首次执行](../artifacts/figures/cold_start.png) · [Benchmark 原始状态](../artifacts/benchmark/rtx5060_fp32_20261207/run_status.csv)

固定样例取测试清单的首图 `GOPR0384_11_00-000001`。图中误差为两份恢复 PNG 每像素三通道绝对差的最大值，色标单位是 8-bit 像素级。1,000 步的两个恢复结果仍保留明显运动模糊，训练预算和指标见首页。 [输入、GT 与恢复 PNG](../artifacts/alignment/phase6/restoration/GOPR0384_11_00-000001) · [恢复对照](../artifacts/figures/restoration_comparison.png) · [误差数组](../artifacts/figures/restoration_error.npy)

## 复现和文件核查

数据准备使用官方目录结构及本机保存的 GoPro 作者归档，权重 SHA256 和准备命令见工作区说明。已有 LMDB 和转换权重可以直接用于下列复核。两个框架的完整启动参数和 CUDA 环境变量见 README，历史路径按 Run ID 保留。 [数据准备](../README.workspace.md#gopro-数据) · [训练与性能命令](../README.md) · [阶段进度](../TASKS.md)

```bash
# 在 WSL 的 NAFNet 根目录，使用已有的含 NumPy、PyYAML、Pillow、Matplotlib 的环境
conda activate nafnet_jittor
python tools/check_artifacts.py --artifacts artifacts
python tools/plot_results.py --artifacts artifacts --output artifacts/figures_repro
python tools/check_artifacts.py --artifacts artifacts --figures artifacts/figures_repro
```

图表清单记录每张 PNG 的 SHA256 和输入文件 SHA256。验收脚本会复算数字、核对表头和实际更新步、读出冻结样本的权重与配置哈希，并验证两份 GoPro 全量比较的 1,111 个样本。主训练曲线保留原始单步 Loss，短程对齐图保留固定裁剪和共享计划两组。 [图表来源清单](../artifacts/figures/figure_manifest.json) · [短程 Loss](../artifacts/figures/loss_alignment.png) · [Loss 差值](../artifacts/figures/loss_difference.png) · [学习率](../artifacts/figures/learning_rate.png)

## 参考资料

- Chen 等，*Simple Baselines for Image Restoration*，ECCV 2022。 [论文](https://arxiv.org/abs/2204.04676)
- Kassis、Agarwal、He、Patel 与 Brueckner，*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*，arXiv:2609.00065，绘图工作流参考。 [预印本](https://doi.org/10.48550/arXiv.2609.00065)

## GoPro 完整训练 · batch=4、30,000 步

两框架各完成 30,000 次更新，均完成 1,111 张 GoPro 整图评估。 [训练验收](../docs/experiments/gopro_batch4_30000/metrics/summary.json) · [逐图比较](../docs/experiments/gopro_batch4_30000/metrics/image_metrics_comparison.csv) · [图表来源](../docs/experiments/gopro_batch4_30000/figures/figure_manifest.json)
