"""使用 Jittor 进行限步单卡 GoPro 训练，可保存和恢复更新状态。"""

import argparse
import csv
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import mkdtemp
import time

import cv2
import jittor as jt
import numpy as np
import yaml

# 共享工具位于仓库根目录，入口也可在 jittor/ 目录直接执行。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import score_pair
from nafnet_jt.checkpoint import load_weights, restore_training_checkpoint, save_training_checkpoint
from nafnet_jt.data import (make_plan, read_microbatches, save_fixture, test_dataset,
                            train_dataset, validate_plan)
from nafnet_jt.losses import PSNRLoss
from nafnet_jt.models import NAFNetLocal
from nafnet_jt.models.ops import Conv2d
from nafnet_jt.runtime import configure_cuda
from nafnet_jt.training import AdamW, CosineSchedule, train_update
from tools.artifact_io import read_json, sha256, write_json


def load_config(args):
    """解析训练配置，路径相对于 YAML 所在目录。"""
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    experiment, model, data, train, logs = (config[key] for key in ("experiment", "model", "data", "train", "logging"))
    if args.seed is not None:
        experiment["seed"] = args.seed
    if experiment["precision"] != "fp32" or not 0 <= experiment["seed"] < 2**31:
        raise ValueError(f"{args.config}: 要求 FP32 与 [0, 2^31) 范围内的 seed")
    if model.get("ordered", False):
        raise ValueError("固定归约顺序的模型仅支持推理，训练请使用常规 Jittor 算子")
    if data["num_workers"] != 0:
        raise ValueError("当前支持同步样本读取，num_workers 应为 0")
    if min(data["patch_size"], data["batch_size"], train["total_steps"], train["accumulation_steps"]) < 1:
        raise ValueError("patch、batch、累积次数和训练步数须为正数")
    if train["t_max"] < train["total_steps"] or not 0 <= train["eta_min"] <= train["learning_rate"]:
        raise ValueError("余弦配置要求 T_max >= total_steps 且 0 <= eta_min <= learning_rate")
    if logs.get("validate_start") and (not data["validation_images"] or not logs["validation_every"]):
        raise ValueError("validate_start 需要验证图像和验证间隔")
    if min(logs["validation_every"], logs["checkpoint_every"], data["validation_images"]) < 0:
        raise ValueError("日志间隔和验证图像数须非负")
    for section, keys in [(data, ("root", "manifest")), (train, ("initial_weights", "pretrained_weights")),
                          (logs, ("run_root",))]:
        for key in keys:
            if section.get(key) is not None:
                section[key] = str((args.config.resolve().parent / section[key]).resolve())
    if train.get("pretrained_weights") and train.get("initial_weights"):
        raise ValueError("initial_weights 和 pretrained_weights 只能选择一项")
    if data.get("sample_plan"):
        data["sample_plan"] = str((args.config.resolve().parent / data["sample_plan"]).resolve())
    if args.sample_plan:
        data["sample_plan"] = str(args.sample_plan.resolve())
    return config


def validation(model, root, ids):
    """在同一模型上运行整图验证，并恢复原来的训练模式。"""
    was_training = model.training
    model.eval()
    scores = []
    try:
        with test_dataset(root) as dataset:
            for image_id in ids:
                _, psnr, ssim = score_pair(model, *dataset.read(image_id), image_id)
                scores.append((psnr, ssim))
    finally:
        if was_training:
            model.train()
    return tuple(sum(values) / len(values) for values in zip(*scores))


def write_metadata(run, args, config, runtime, start, validation_ids):
    """写入新运行段的配置、设备、来源和实际执行命令。"""
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False)
    metadata = dict(runtime, framework="jittor", precision="fp32", cwd=str(Path.cwd()),
                    executable=sys.executable, git_commit=commit.stdout.strip() or None,
                    target_step=config["train"]["total_steps"],
                    end_step=args.max_steps if args.max_steps is not None else config["train"]["total_steps"],
                    gpu=gpu.stdout.strip() or None, start_step=start, validation_ids=validation_ids,
                    validation_metric="NumPy/OpenCV uint8 RGB 3D SSIM and PSNR",
                    resume=str(args.resume.resolve()) if args.resume else None)
    write_json(run / "metadata.json", metadata)
    with (run / "config_resolved.yml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    with (run / "command.txt").open("x", encoding="utf-8") as stream:
        stream.write(shlex.join([sys.executable, *sys.argv]) + "\n")


def run_training(args):
    """先准备共享样本计划，随后按 optimizer step 执行训练、验证与保存。"""
    config = load_config(args)
    experiment, data, train, logs = (config[k] for k in ("experiment", "data", "train", "logging"))
    root = Path(data["root"])
    manifest = read_json(Path(data["manifest"]))["splits"]
    training_ids = manifest["train_512_lmdb"]["pairs"]
    test_ids = manifest["test_full_lmdb"]["pairs"]
    if set(training_ids) & set(test_ids) or data["validation_images"] > len(test_ids):
        raise ValueError("验证样本数超出测试清单，或训练与测试 ID 发生重叠")
    validation_ids = test_ids[:data["validation_images"]]
    data["manifest_sha256"] = sha256(Path(data["manifest"]))
    plan_path = Path(data.pop("sample_plan")) if data.get("sample_plan") else None
    if args.resume and plan_path is None:
        # 标准 checkpoint 位于运行段的 checkpoints/，对应计划保存在同一运行段。
        plan_path = args.resume.resolve().parents[1] / "sample_plan.json"

    run_root = Path(logs["run_root"]) / args.run_id
    if args.resume and run_root.exists():
        run = Path(mkdtemp(prefix="resume-", dir=run_root))
    else:
        run_root.mkdir(parents=True, exist_ok=False)
        run = run_root

    schedule = CosineSchedule(train["learning_rate"], train["t_max"], train["eta_min"])
    end = train["total_steps"] if args.max_steps is None else args.max_steps
    if not 1 <= end <= train["total_steps"]:
        raise ValueError(f"--max-steps 必须在 [1, {train['total_steps']}]")
    runtime = configure_cuda(args.cuda_arch)
    if "torch" in sys.modules:
        raise RuntimeError("Jittor 训练进程加载了 PyTorch")
    cv2.setNumThreads(1)
    seed = experiment["seed"]
    jt.set_global_seed(seed)
    model = NAFNetLocal(**config["model"]).train()
    if train.get("deterministic_conv", False):
        for layer in model.modules():
            if isinstance(layer, Conv2d):
                layer.deterministic_backward = True
    parameters = dict(model.named_parameters())
    optimizer = AdamW(parameters.values(), lr=schedule.base_lr, betas=train["betas"],
                      eps=train["epsilon"], weight_decay=train["weight_decay"])
    criterion = PSNRLoss()

    with train_dataset(root) as dataset:
        plan = read_json(plan_path) if plan_path else make_plan(
            dataset, training_ids, patch_size=data["patch_size"], batch_size=data["batch_size"],
            accumulation_steps=train["accumulation_steps"], steps=train["total_steps"], seed=seed,
            use_flip=data["use_flip"], use_rot=data["use_rot"])
        validate_plan(plan, data, train, training_ids)
        write_json(run / "sample_plan.json", plan)
        data["sample_plan_sha256"] = sha256(run / "sample_plan.json")
        start, cursor = 0, 0
        if args.resume:
            start, cursor = restore_training_checkpoint(args.resume, model, optimizer, schedule, config)
        else:
            initial = train.get("initial_weights") or train.get("pretrained_weights")
            if initial:
                load_weights(model, Path(initial))
                runtime["initial_model_sha256"] = sha256(Path(initial))
        if end <= start:
            raise ValueError(f"结束步数 {end} 必须大于断点步数 {start}")
        if any(not start < step <= end for step in args.snapshot_step):
            raise ValueError(f"--snapshot-step 必须在 ({start}, {end}]")
        jt.sync_all(True)
        write_metadata(run, args, config, runtime, start, validation_ids)
        train_steps(run, args.run_id, config, model, optimizer, criterion, schedule,
                    dataset, plan, validation_ids, start, cursor, end, args.snapshot_step)


def train_steps(run, run_id, config, model, optimizer, criterion, schedule,
                dataset, plan, validation_ids, start, cursor, end, snapshot_steps):
    """逐步落盘训练指标，在 update 边界保存权重与训练状态。"""
    train, data, logs = (config[k] for k in ("train", "data", "logging"))
    training_fields = ("run_id", "framework", "step", "epoch", "samples_seen", "loss", "lr",
                       "grad_norm_before", "grad_norm_after", "data_time_s", "step_time_s",
                       "elapsed_s", "gpu_memory_mib")
    validation_fields = ("run_id", "framework", "step", "split", "subset_id", "images",
                         "psnr_db", "ssim", "eval_time_s", "status")
    log = logging.getLogger("nafnet.train")
    handler = logging.FileHandler(run / "train.log", mode="x", encoding="utf-8")
    log.addHandler(handler)
    started = time.perf_counter()
    try:
        with ((run / "train_metrics.csv").open("x", encoding="utf-8", newline="") as metrics,
              (run / "val_metrics.csv").open("x", encoding="utf-8", newline="") as val_metrics):
            writer = csv.DictWriter(metrics, training_fields)
            val_writer = csv.DictWriter(val_metrics, validation_fields)
            writer.writeheader()
            val_writer.writeheader()
            metrics.flush()
            val_metrics.flush()
            log.info("[START] run=%s segment=%s steps=%s..%s", run_id, run, start + 1, end)
            def record_validation(step):
                val_started = time.perf_counter()
                psnr, ssim = validation(model, Path(data["root"]), validation_ids)
                val_writer.writerow(dict(run_id=run_id, framework="jittor", step=step, split="test",
                                         subset_id=f"first_{len(validation_ids)}", images=len(validation_ids),
                                         psnr_db=psnr, ssim=ssim, eval_time_s=time.perf_counter() - val_started,
                                         status="SUCCESS"))
                val_metrics.flush()
                log.info("[VAL] step=%s images=%s PSNR=%.6f SSIM=%.8f", step, len(validation_ids), psnr, ssim)

            if start == 0 and logs.get("validate_start"):
                record_validation(0)
            samples_per_step = data["batch_size"] * train["accumulation_steps"]
            for step in range(start + 1, end + 1):
                update = plan["updates"][cursor]
                data_started = time.perf_counter()
                batches = read_microbatches(dataset, update, data["patch_size"])
                data_time = time.perf_counter() - data_started
                if cursor == 0:
                    save_fixture(run / "first_update.npz", batches)
                snapshot = {} if step in snapshot_steps else None
                result = train_update(model, optimizer, criterion, batches, schedule.lr_at(step),
                                      train["grad_clip_norm"], config["experiment"]["seed"], step,
                                      snapshot=snapshot)
                if snapshot is not None:
                    with (run / f"update_{step:04d}.npz").open("xb") as stream:
                        np.savez(stream, **snapshot)
                cursor += 1
                row = dict(run_id=run_id, framework="jittor", step=step, epoch=update["microbatches"][-1][-1]["epoch"],
                           samples_seen=cursor * samples_per_step, data_time_s=data_time,
                           elapsed_s=time.perf_counter() - started, gpu_memory_mib="", **result)
                writer.writerow(row)
                metrics.flush()
                log.info("[TRAIN] step=%s loss=%.8f lr=%.9g grad=%.6g->%.6g time=%.3fs",
                         step, row["loss"], row["lr"], row["grad_norm_before"], row["grad_norm_after"], row["step_time_s"])

                if validation_ids and logs["validation_every"] and step % logs["validation_every"] == 0:
                    record_validation(step)

                if step == end or (logs["checkpoint_every"] and step % logs["checkpoint_every"] == 0):
                    checkpoint = save_training_checkpoint(
                        run / "checkpoints", model, optimizer, schedule, step, cursor, config)
                    log.info("[SAVE] %s", checkpoint)
            reason = "configured_steps" if end == train["total_steps"] else "segment_stop"
            log.info("[END] status=SUCCESS reason=%s step=%s wall_time_s=%.3f",
                     reason, end, time.perf_counter() - started)
    except BaseException:
        log.exception("[END] status=FAIL")
        raise
    finally:
        log.removeHandler(handler)
        handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", type=Path, help="已有的 training_step_*.pkl")
    parser.add_argument("--sample-plan", type=Path)
    parser.add_argument("--snapshot-step", type=int, action="append", default=[],
                        help="导出该步的输出、梯度、更新量和动量，可重复指定")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int, help="本次运行停止时的全局 optimizer step")
    parser.add_argument("--cuda-arch", type=int, default=os.environ.get("NAFNET_JITTOR_CUDA_ARCH"))
    args = parser.parse_args()
    if args.run_id in ("", ".", "..") or Path(args.run_id).name != args.run_id:
        parser.error("--run-id 必须为单个目录名")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_training(args)


if __name__ == "__main__":
    main()
