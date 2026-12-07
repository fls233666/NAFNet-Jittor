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
python tools/phase5_data.py --config configs/phase5_fixed.yml --fixed-batch --output "$p/fixed_plan.json"
python tools/phase5_data.py --config configs/phase5_gopro.yml --output "$p/gopro_plan.json"

# PyTorch，再切换到 Jittor
python pytorch/migration_tools/align_block.py --output "$p/torch_block"
python jittor/align_block.py --fixture "$p/torch_block/fixture.npz" --output "$p/jittor_block"

# Jittor 固定批次
python -u jittor/train.py --config configs/phase5_fixed.yml --sample-plan "$p/fixed_plan.json" \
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
python -u jittor/train.py --config configs/phase5_gopro.yml --sample-plan "$p/gopro_plan.json" \
  --run-id phase5_jittor_gopro
```

从第 50 步 checkpoint 启动独立进程，比较后续 50 步以及最终参数和优化器状态。Jittor 的续训复验使用 `phase5_resume.yml`，启用无重叠切片和矩阵乘法的训练卷积，以消除原有卷积反向的原子加法引入的累加顺序变化。该配置的第 1、10 步也与 PyTorch 参考逐参数对照。各框架分别运行自己的续训及验收命令。最后用两套环境之一运行公共比较工具，绘图使用含 Matplotlib 的 `nafnet_jittor` 环境。

```bash
# PyTorch
"${torch_train[@]}" --sample-plan "$p/fixed_plan.json" --steps 100 --schedule-steps 100 \
  --checkpoint-every 50 --resume "$runs/phase5_torch_fixed/training_step_000050.pt" \
  --output "$runs/phase5_torch_resume"
python pytorch/migration_tools/check_resume.py --continuous "$runs/phase5_torch_fixed" \
  --resumed "$runs/phase5_torch_resume" --output "$p/torch_resume.json"

# Jittor
python -u jittor/train.py --config configs/phase5_resume.yml --sample-plan "$p/fixed_plan.json" \
  --snapshot-step 1 --snapshot-step 10 --run-id phase5_jittor_stable_fixed
python -u jittor/train.py --config configs/phase5_resume.yml --run-id phase5_jittor_stable_resume \
  --resume "$runs/phase5_jittor_stable_fixed/checkpoints/training_step_000050.pkl"
python jittor/check_resume.py --continuous "$runs/phase5_jittor_stable_fixed" \
  --resumed "$runs/phase5_jittor_stable_resume" --output "$p/jittor_resume_stable.json"

python tools/compare_alignment.py --reference "$p" --runs "$runs" --output "$p/final" \
  --jittor-resume-report "$p/jittor_resume_stable.json" \
  --jittor-resume-snapshots "$runs/phase5_jittor_stable_fixed"
python tools/plot_results.py --artifacts "$p/final"
```
