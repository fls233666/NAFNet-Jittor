#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/usr/local/cuda/bin:$PATH" nvcc_path=/usr/local/cuda/bin/nvcc
export cache_name=nafnet_phase2_sm120 cuda_arch=120 conv_opt=1 NAFNET_JITTOR_CUDA_ARCH=120
export use_cutt=0 use_cutlass=0 FIX_TORCH_ERROR=0 NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
torch_python=${PYTORCH_PYTHON:-"$HOME/miniconda3/envs/nafnet/bin/python"}
jt_python=${JITTOR_PYTHON:-"$HOME/miniconda3/envs/nafnet_jittor/bin/python"}
proof=${GOPRO_EXPERIMENT_DIR:-artifacts/alignment/gopro_batch4_repro}
runs=${GOPRO_RUNS_DIR:-artifacts/runs/gopro_batch4_repro}
mkdir -p "$proof" "$runs"
config=configs/single_gpu_gopro_batch4.yml
plan="$proof/sample_plan.json"
manifest=artifacts/baseline/dataset_manifest.json
sample=GOPR0384_11_00-000001
midpoint=1000
# Jittor 的输出根目录从 YAML 读取，使新运行与已有 checkpoint 隔离。
if [[ ! -f "$proof/config_resolved.yml" ]]; then
    "$torch_python" - "$config" "$runs" "$proof/config_resolved.yml" <<'CONFIG'
from pathlib import Path
import sys
import yaml
original, runs, output = (Path(value).resolve() for value in sys.argv[1:])
data = yaml.safe_load(original.read_text())
for section, key in (("data", "root"), ("data", "manifest"), ("train", "initial_weights")):
    data[section][key] = str((original.parent / data[section][key]).resolve())
data["logging"]["run_root"] = str(runs)
with output.open("x", encoding="utf-8") as stream:
    yaml.safe_dump(data, stream, sort_keys=False)
CONFIG
fi
config="$proof/config_resolved.yml"
common=(--sample-plan "$plan" --train-input datasets/GoPro/train/blur_crops.lmdb
        --train-target datasets/GoPro/train/sharp_crops.lmdb
        --initial-weights artifacts/baseline/initial_weights.npz
        --steps 5000 --schedule-steps 5000 --snapshot-step 0 --checkpoint-every 500
        --validation-root datasets/GoPro/test --manifest "$manifest"
        --validation-images 20 --validation-every 500 --validate-start)
run() {
    local name="$1" code=0
    shift
    printf '[%s] START %s\n' "$(date -Is)" "$name"
    python3 tools/monitor_resources.py --sample-rss --output "$proof/$name" -- "$@" || code=$?
    printf '%s %s\n' "$name" "$code" | tee -a "$proof/exit_codes.log"
    if (( code != 0 )); then tail -25 "$proof/$name/train.log"; fi
    return "$code"
}
prepare() {
    printf '[%s] START sample plan\n' "$(date -Is)"
    local code=0
    timeout 1200s "$torch_python" -u tools/prepare_sample_plan.py --config "$config" --output "$plan" > "$proof/prepare_samples.log" 2>&1 || code=$?
    printf 'prepare_samples %s\n' "$code" | tee -a "$proof/exit_codes.log"
    (( code == 0 )) || return "$code"
    sha256sum "$config" "$plan" > "$proof/training_inputs.sha256"
}
if (( $# == 0 )); then
    set -- prepare torch_start jt_start torch_resume jt_resume torch_eval jt_eval
fi
for stage in "$@"; do
    case "$stage" in
        prepare) prepare ;;
        torch_start) run "$stage" "$torch_python" -u tools/pytorch_reference/train_reference.py "${common[@]}" \
            --max-steps "$midpoint" --output "$runs/gopro_batch4_pytorch" ;;
        torch_resume) run "$stage" "$torch_python" -u tools/pytorch_reference/train_reference.py "${common[@]}" \
            --resume "$runs/gopro_batch4_pytorch/training_step_001000.pt" --output "$runs/gopro_batch4_pytorch_resume" ;;
        jt_start) run "$stage" "$jt_python" -u jittor/train.py --config "$config" --sample-plan "$plan" \
            --max-steps "$midpoint" --run-id gopro_batch4_jittor ;;
        jt_resume) run "$stage" "$jt_python" -u jittor/train.py --config "$config" \
            --resume "$runs/gopro_batch4_jittor/checkpoints/training_step_001000.pkl" --run-id gopro_batch4_jittor_resume ;;
        torch_eval) run "$stage" "$torch_python" -u tools/pytorch_reference/evaluate.py \
            --checkpoint "$runs/gopro_batch4_pytorch_resume/weights_step_005000.pth" \
            --input-dir datasets/GoPro/test/input.lmdb --target-dir datasets/GoPro/test/target.lmdb \
            --backend lmdb --scope gopro_full --common-metrics --save-image-id "$sample" --output "$proof/pytorch_evaluation" ;;
        jt_eval) run "$stage" "$jt_python" -u jittor/evaluate.py \
            --weights "$runs/gopro_batch4_jittor_resume/checkpoints/weights_step_005000.pkl" \
            --dataset datasets/GoPro/test --manifest "$manifest" --save-image-id "$sample" --output "$proof/jittor_evaluation" ;;
        *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
    esac
done
printf '[%s] COMPLETE\n' "$(date -Is)"
