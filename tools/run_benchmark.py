"""顺序执行独立进程的 PyTorch/Jittor Benchmark，并保存失败及原始数据。"""

import argparse
import csv
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.artifact_io import write_json
from tools.benchmark_core import load_config
from tools.monitor_resources import monitor

ENTRIES = {"pytorch": "pytorch/migration_tools/benchmark.py", "jittor": "jittor/benchmark.py"}
OOM = re.compile(r"out of memory|CUDNN_STATUS_ALLOC_FAILED|CUBLAS_STATUS_ALLOC_FAILED|"
                 r"CUDA_ERROR_OUT_OF_MEMORY|(?:unable|failed) to alloc(?:ate)? (?:cuda|gpu|device|memory)", re.I)


def schedule(config, include_optional):
    """先测共同默认配置，再扩展到其他 batch 和可选分辨率。"""
    priority_inference = config["inference_cases"][:4]
    main_training = config["training_cases"][:1]
    for mode, cases in (("inference", priority_inference), ("training", main_training),
                        ("inference", config["inference_cases"][4:]),
                        ("training", config["training_cases"][1:])):
        for case in cases:
            yield mode, case, True
    for case in config["optional_inference_cases"]:
        yield "inference", case, include_optional


def run_experiment(args, config):
    """按配置启动独立进程，记录容量探测边界及每项退出码。"""
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output / "config_original.yml")
    write_json(output / "config_resolved.json", config)
    env_keys = ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "NAFNET_JITTOR_CUDA_ARCH",
                "cache_name", "cuda_arch", "conv_opt", "use_cutt", "use_cutlass", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "nvcc_path")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader", "--id=0"], text=True).strip()
    git_heads = {scope: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
                 for scope, path in (("workspace", "."), ("official_pytorch", "pytorch"))}
    write_json(output / "environment.json", dict(gpu=gpu, kernel=platform.platform(), cwd=str(Path.cwd()),
               git_heads=git_heads, variables={key: os.environ.get(key) for key in env_keys}))

    with ((output / "run_status.csv").open("x", newline="", encoding="utf-8") as stream,
          (output / "benchmark_pytorch.log").open("x", encoding="utf-8") as torch_log,
          (output / "benchmark_jittor.log").open("x", encoding="utf-8") as jt_log):
        logs = dict(pytorch=torch_log, jittor=jt_log)
        writer = csv.writer(stream)
        writer.writerow(("kind", "framework", "mode", "input_h", "input_w", "batch_size", "repeat",
                         "status", "exit_code", "run_dir", "notes"))
        stream.flush()

        def run(framework, mode, case, repeat, *, enabled=True, capacity=False):
            height, width, batch = case
            kind = "capacity" if capacity else "matrix"
            label = f"{kind}/{mode}_{height}x{width}_b{batch}/{framework}/repeat_{repeat}"
            if not enabled:
                writer.writerow((kind, framework, mode, *case, repeat, "NOT_RUN", "", "", "optional 1080p"))
                stream.flush()
                return "NOT_RUN"
            folder = output / label
            command = [str(getattr(args, framework)), "-u", ENTRIES[framework], "--config", str(args.config),
                       "--mode", mode, "--shape", *map(str, case), "--repeat", str(repeat), "--output", str(folder)]
            if capacity:
                command.append("--capacity-probe")
            print(f"[RUN] {label}", flush=True)
            code = monitor(folder, command, config["sample_interval_ms"], sample_rss=True,
                           log_name="benchmark.log", timeout_s=config["timeout_s"])
            log = (folder / "benchmark.log").read_text(encoding="utf-8", errors="replace")
            if code == 0 and (folder / "timing.json").is_file():
                status, notes = "SUCCESS", ""
            elif OOM.search(log):
                status, notes = "OOM", "allocator error in child log"
            else:
                status, notes = "FAIL", "timeout" if code == 124 else "see child log"
            print(f"[{status}] {label} exit={code}", flush=True)
            print(f"\n[{status}] {label} exit={code}\n{log}", file=logs[framework], flush=True)
            writer.writerow((kind, framework, mode, *case, repeat, status, code, label, notes))
            stream.flush()
            return status

        for mode, case, enabled in schedule(config, args.include_optional):
            for repeat in range(1, config["repeats"] + 1):
                # 交替先跑哪个框架，减弱温度和桌面负载变化带来的顺序偏差。
                order = tuple(ENTRIES) if repeat % 2 else tuple(reversed(ENTRIES))
                for framework in order:
                    run(framework, mode, case, repeat, enabled=enabled)

        capacity = {}
        for framework in ENTRIES:
            low, high = 0, None
            probe_results = {}
            for batch in (1, 2, 4, 8, 16):
                if batch > config["capacity_probe"]["max_batch"]:
                    break
                status = run(framework, "training", (256, 256, batch), 1, capacity=True)
                probe_results[batch] = status
                if status == "SUCCESS":
                    low = batch
                else:
                    if status == "OOM":
                        high = batch
                    break
            while high is not None and high - low > 1:
                batch = (high + low) // 2
                status = run(framework, "training", (256, 256, batch), 1, capacity=True)
                probe_results[batch] = status
                if status == "SUCCESS":
                    low = batch
                elif status == "OOM":
                    high = batch
                else:
                    break
            capacity[framework] = dict(largest_tested_success=low or None, lowest_tested_oom=high,
                                       tested=probe_results)
    write_json(output / "capacity_summary.json", capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pytorch", type=Path, required=True, help="已有 PyTorch Python")
    parser.add_argument("--jittor", type=Path, required=True, help="已有 Jittor Python")
    parser.add_argument("--include-optional", action="store_true", help="加测 1080p")
    args = parser.parse_args()
    run_experiment(args, load_config(args.config))


if __name__ == "__main__":
    main()
