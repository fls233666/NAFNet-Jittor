"""测量单个配置的启动、逐步延迟和连续吞吐，不依赖深度学习框架。"""

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from tools.artifact_io import read_json, sha256, write_json
from tools.gopro_data import array_sha256


def load_config(path):
    """读取 FP32 Benchmark 的配置及相对路径。"""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (config["precision"] != "fp32" or config["warmup"] < 1
            or min(config["training_steps"], config["inference_steps"]) < 2):
        raise ValueError(f"{path}: 需要 FP32、至少一次预热和两次测量")
    for group in ("weights", "storage"):
        for paths in config[group].values():
            for key, value in paths.items():
                paths[key] = str((path.resolve().parent / value).resolve())
    return config


def run_case(framework, prepare, startup):
    """准备好真实 GPU 输入后，分开测量同步延迟和连续提交吞吐。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("inference", "training"), required=True)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("H", "W", "BATCH"), required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity-probe", action="store_true", help="仅用于 256 裁剪最大训练批量探测")
    args = parser.parse_args()
    config = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("latency.csv", "timing.json")):
        parser.error(f"{args.output}: 已有 Benchmark 结果，请指定新的输出目录")
    height, width, batch = args.shape
    if min(height, width, batch, args.repeat) < 1:
        parser.error("shape 和 repeat 须为正数")
    if args.capacity_probe and args.mode != "training":
        parser.error("--capacity-probe 仅支持训练")
    settings = config["weights"][args.mode]
    path = Path(settings[framework])
    weight_hash = sha256(path)
    manifest = read_json(Path(settings["manifest"]))
    key = {"pytorch": "npz_sha256", "jittor": "pkl_sha256"}[framework]
    if manifest["status"] != "PASS" or manifest[key] != weight_hash:
        raise ValueError(f"{path}: 权重哈希和转换清单不一致")

    shape = (batch, 3, height, width)
    rng = np.random.default_rng(config["seed"])
    image = rng.random(shape, dtype=np.float32)
    target = rng.random(shape, dtype=np.float32) if args.mode == "training" else None
    input_hash = array_sha256(image)
    target_hash = array_sha256(target) if target is not None else None
    operation, synchronize, validate, runtime = prepare(args.mode, image, target, path, config)
    synchronize()
    startup_s = time.perf_counter() - startup
    print(f"[READY] {framework} {args.mode} {shape}, startup={startup_s:.3f}s", flush=True)
    first_started = time.perf_counter()
    result = operation()
    synchronize()
    first_s = time.perf_counter() - first_started
    validate(result)
    del result
    print(f"[FIRST] {first_s:.6f}s", flush=True)

    warmup = config["capacity_probe"]["warmup"] if args.capacity_probe else config["warmup"]
    steps = config["capacity_probe"]["steps"] if args.capacity_probe else config[f"{args.mode}_steps"]
    for _ in range(warmup):
        operation()
        synchronize()
    print(f"[WARMUP] {warmup} iterations", flush=True)
    losses = []
    with (args.output / "latency.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("repeat", "iteration", "latency_ms"))
        for iteration in range(1, steps + 1):
            started = time.perf_counter()
            result = operation()
            synchronize()
            elapsed = time.perf_counter() - started
            if args.mode == "training":
                losses.append(result)
            writer.writerow((args.repeat, iteration, elapsed * 1000))
            stream.flush()
        validate(result)
        del result

    # operation 会提交 Jittor 的惰性工作，只有窗口首尾执行显式设备同步。
    # 保留最后一个输出供窗口结束后校验，避免连续保留全部大图。
    synchronize()
    started = time.perf_counter()
    for _ in range(steps):
        result = operation()
        if args.mode == "training":
            losses.append(result)
    synchronize()
    throughput_s = time.perf_counter() - started
    validate(result)
    for loss in losses:
        validate(loss)
    write_json(args.output / "timing.json", dict(
        framework=framework, mode=args.mode, model_width=32, local_train_size=[1, 3, 256, 256],
        input_h=height, input_w=width, batch_size=batch, precision="fp32", repeat=args.repeat,
        warmup_steps=warmup, measured_steps=steps, throughput_steps=steps,
        throughput_s=throughput_s, startup_s=startup_s, first_execution_s=first_s,
        input_sha256=input_hash, target_sha256=target_hash, weight_sha256=weight_hash,
        weight_source_sha256=manifest["npz_sha256"], config_sha256=sha256(args.config),
        executable=sys.executable, cache_state="warm_or_unknown", runtime=runtime))
    print(f"[DONE] {steps} latency steps and {steps} throughput steps; "
          f"{steps * batch / throughput_s:.3f} images/s", flush=True)
