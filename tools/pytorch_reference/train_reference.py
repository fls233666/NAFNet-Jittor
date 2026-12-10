"""运行限步的单卡训练基线，导出一次逐参数梯度及实际更新量。"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import csv
import shlex
from pathlib import Path
import sys
import time

from common import TRAIN_CONFIG, TORCH_ROOT, build_model, configure_pytorch, load_npz_state, sha256

import cv2
import numpy as np
import torch
import yaml

from basicsr.data.paired_image_dataset import PairedImageDataset
from basicsr.models.losses.losses import PSNRLoss
from basicsr.utils.options import parse

# 与 Jittor 入口复用框架无关的样本计划，仅在 PyTorch 基线进程中转为 Tensor。
sys.path.insert(0, str(TORCH_ROOT.parent))
from tools.artifact_io import read_json, write_json
from tools.gopro_data import PairedLMDB, array_sha256, load_fixture, planned_batch
from training_state import restore_checkpoint, save_checkpoint, validate
from training_update import reference_update, save_snapshot


def batches(args, config, device, start, end):
    """回放共享计划、固定 fixture 或官方数据集产生的训练裁剪。"""
    if args.sample_plan:
        plan = read_json(args.sample_plan)
        if plan["version"] != 1 or end > len(plan["updates"]):
            raise ValueError(f"{args.sample_plan}: 计划版本或步数无效")
        with PairedLMDB(args.train_input, args.train_target) as dataset:
            for step, update in enumerate(plan["updates"][start:end], start=start + 1):
                if update["step"] != step or not update["microbatches"]:
                    raise ValueError(f"{args.sample_plan}: 第 {step} 步的分组无效")
                microbatches = []
                for samples in update["microbatches"]:
                    blurred, target = planned_batch(dataset, samples, plan["patch_size"])
                    microbatches.append((torch.from_numpy(blurred).to(device), torch.from_numpy(target).to(device)))
                sample_ids = [sample["image_id"] for samples in update["microbatches"] for sample in samples]
                yield microbatches, ",".join(sample_ids)
        return

    if args.fixture:
        microbatches = [
            (torch.from_numpy(blurred).to(device), torch.from_numpy(target).to(device))
            for blurred, target in load_fixture(args.fixture)
        ]
        for _ in range(start, end):
            yield microbatches, args.fixture.name
        return

    spec = deepcopy(config["datasets"]["train"])
    for key, override in [("dataroot_lq", args.train_input), ("dataroot_gt", args.train_target)]:
        spec[key] = str((override or TORCH_ROOT / spec[key]).resolve())
    if args.patch_size:
        spec["gt_size"] = args.patch_size
    dataset = PairedImageDataset(spec)
    if not len(dataset):
        raise ValueError(f"训练集为空 {spec['dataroot_lq']}")
    for _ in range(start, end):
        index = int(np.random.randint(len(dataset)))
        pair = dataset[index]
        yield [(pair["lq"].unsqueeze(0).to(device), pair["gt"].unsqueeze(0).to(device))], pair["lq_path"]


def train(args):
    """从共享初值开始运行官方 PSNRLoss、裁剪、AdamW 及余弦调度。"""
    config = parse(str(args.config), is_train=True)
    seed = config["manual_seed"] if args.seed is None else args.seed
    configure_pytorch(seed)
    model = build_model(args.config)
    load_npz_state(model, args.initial_weights)
    device = torch.device("cuda")
    model.to(device).train()
    parameters = dict(model.named_parameters())
    settings = config["train"]
    optimizer_options = dict(settings["optim_g"])
    loss_options = dict(settings["pixel_opt"])
    scheduler_options = dict(settings["scheduler"])
    if (optimizer_options.pop("type") != "AdamW" or loss_options.pop("type") != "PSNRLoss"
            or scheduler_options.pop("type") != "TrueCosineAnnealingLR"):
        raise ValueError(f"{args.config}: 预期官方 GoPro AdamW、PSNRLoss 和余弦退火配置")
    optimizer_options.setdefault("eps", 1e-8)
    if args.schedule_steps:
        scheduler_options["T_max"] = args.schedule_steps
    if args.steps > scheduler_options["T_max"]:
        raise ValueError("训练步数超过当前余弦调度的 T_max")
    criterion = PSNRLoss(**loss_options)
    optimizer = torch.optim.AdamW(parameters.values(), **optimizer_options)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **scheduler_options)

    train_spec = config["datasets"]["train"]
    train_input = args.train_input or TORCH_ROOT / train_spec["dataroot_lq"]
    train_target = args.train_target or TORCH_ROOT / train_spec["dataroot_gt"]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")
    plan = read_json(args.sample_plan) if args.sample_plan else None
    updates = plan["updates"] if plan else None
    metadata = dict(
        cwd=str(Path.cwd()), executable=sys.executable, config=str(args.config.resolve()),
        framework="pytorch", torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        precision="fp32", torch_cuda=torch.version.cuda,
        deterministic=torch.are_deterministic_algorithms_enabled(), tf32=torch.backends.cudnn.allow_tf32,
        restore_from=str(args.resume.resolve()) if args.resume else None,
        argv=sys.argv, dtype="float32", batch_size=None if (args.sample_plan or args.fixture) else 1, seed=seed, steps=args.steps,
        optimizer=optimizer_options, scheduler=scheduler_options,
        initial_weights=str(args.initial_weights.resolve()),
        initial_weights_sha256=sha256(args.initial_weights),
        fixture=str(args.fixture.resolve()) if args.fixture else None,
        fixture_sha256=sha256(args.fixture) if args.fixture else None,
        sample_plan=str(args.sample_plan.resolve()) if args.sample_plan else None,
        sample_plan_sha256=sha256(args.sample_plan) if args.sample_plan else None,
        grad_clip_norm=0.01 if settings.get("use_grad_clip", True) else None,
        training_input=str(train_input.resolve()) if not args.fixture else None,
        training_target=str(train_target.resolve()) if not args.fixture else None,
    )
    validation_ids = []
    if args.validation_every:
        test_ids = read_json(args.manifest)["splits"]["test_full_lmdb"]["pairs"]
        validation_ids = test_ids[:args.validation_images]
        if len(validation_ids) != args.validation_images or len(set(validation_ids)) != len(validation_ids):
            raise ValueError(f"{args.manifest}: 验证样本数量不足或存在重复 ID")
    metadata["validation_ids"] = validation_ids
    metadata["validation_root"] = str(args.validation_root.resolve()) if args.validation_root else None
    metadata["manifest_sha256"] = sha256(args.manifest) if args.manifest else None
    signature_keys = ("config", "seed", "steps", "optimizer", "scheduler", "initial_weights_sha256",
                      "fixture_sha256", "sample_plan_sha256", "grad_clip_norm", "training_input",
                      "training_target", "validation_ids", "validation_root", "manifest_sha256")
    signature = {key: metadata[key] for key in signature_keys}
    start = restore_checkpoint(args.resume, model, optimizer, scheduler, signature) if args.resume else 0
    end = args.max_steps or args.steps
    if end <= start or any(not start < step <= end for step in args.snapshot_step):
        raise ValueError(f"请求的结束步数或快照步数超出 ({start}, {end}]")
    metadata["start_step"], metadata["end_step"] = start, end
    validation_dataset = (
        PairedLMDB(args.validation_root / "input.lmdb", args.validation_root / "target.lmdb")
        if validation_ids else nullcontext()
    )
    resolved = dict(experiment=dict(seed=seed, precision="fp32"), model=dict(config["network_g"]),
                    data=dict(train_input=metadata["training_input"], train_target=metadata["training_target"],
                              validation_ids=validation_ids, validation_root=metadata["validation_root"],
                              sample_plan=metadata["sample_plan"], sample_plan_sha256=metadata["sample_plan_sha256"]),
                    train=dict(parameters=optimizer_options, loss=loss_options, scheduler=scheduler_options,
                               initial_weights=metadata["initial_weights"], total_steps=args.steps,
                               start_step=start, end_step=end, grad_clip_norm=metadata["grad_clip_norm"]),
                    logging=dict(validation_every=args.validation_every, checkpoint_every=args.checkpoint_every,
                                 validate_start=args.validate_start))
    with (args.output / "config_resolved.yml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(resolved, stream, sort_keys=False)
    cv2.setNumThreads(1)
    run_started = time.perf_counter()
    with (validation_dataset as dataset,
          (args.output / "train_metrics.csv").open("x", encoding="utf-8", newline="") as csv_file,
          (args.output / "val_metrics.csv").open("x", encoding="utf-8", newline="") as val_file):
        writer = csv.DictWriter(csv_file, fieldnames=[
            "run_id", "framework", "step", "epoch", "samples_seen", "sample_id", "loss", "lr",
            "grad_norm_before", "grad_norm_after", "data_time_s", "step_time_s", "elapsed_s", "gpu_memory_mib"])
        val_writer = csv.DictWriter(val_file, fieldnames=[
            "run_id", "framework", "step", "split", "subset_id", "images", "psnr_db", "ssim",
            "eval_time_s", "status"])
        writer.writeheader()
        val_writer.writeheader()
        def record_validation(step):
            scores = validate(model, dataset, validation_ids, step)
            val_writer.writerow(dict(run_id=args.output.name, framework="pytorch", **scores))
            val_file.flush()
            print(scores, flush=True)

        if start == 0 and args.validate_start:
            record_validation(0)
        iterator = iter(batches(args, config, device, start, end))
        for step in range(start + 1, end + 1):
            data_started = time.perf_counter()
            microbatches, sample_id = next(iterator)
            torch.cuda.synchronize()
            data_time = time.perf_counter() - data_started
            # 官方从第 2 个 iteration 才在参数更新前推进调度器。
            if step > 1:
                scheduler.step()
            if step == start + 1:
                metadata["batch_size"] = microbatches[0][0].shape[0]
                metadata["accumulation_steps"] = len(microbatches)
                metadata["patch_size"] = microbatches[0][0].shape[-1]
            torch.cuda.synchronize()
            started = time.perf_counter()
            metrics, snapshot = reference_update(model, parameters, optimizer, criterion, microbatches,
                                                 metadata["grad_clip_norm"], capture=step in args.snapshot_step)
            samples_per_step = sum(images.shape[0] for images, _ in microbatches)
            epoch = updates[step - 1]["microbatches"][-1][-1]["epoch"] if updates else ""
            row = dict(run_id=args.output.name, framework="pytorch", step=step, epoch=epoch,
                       samples_seen=step * samples_per_step, sample_id=sample_id, data_time_s=data_time,
                       step_time_s=time.perf_counter() - started, elapsed_s=time.perf_counter() - run_started,
                       gpu_memory_mib="", **metrics)
            writer.writerow(row)
            csv_file.flush()
            print(row, flush=True)
            if snapshot:
                save_snapshot(args.output, step, snapshot)
                if args.sample_plan or args.fixture:
                    for key in ("input", "target"):
                        metadata[f"snapshot_{key}_sha256"] = array_sha256(snapshot[key])
            if validation_ids and (step % args.validation_every == 0 or step == end):
                record_validation(step)
            if args.checkpoint_every and (step % args.checkpoint_every == 0 or step == end):
                path = args.output / f"training_step_{step:06d}.pt"
                save_checkpoint(path, model, optimizer, scheduler, signature, step)
                if end == step:
                    with (args.output / f"weights_step_{step:06d}.pth").open("xb") as stream:
                        torch.save({"params": model.state_dict()}, stream)
    metadata["stop_reason"] = "configured_steps" if end == args.steps else "segment_stop"
    metadata["training_wall_s"] = time.perf_counter() - run_started
    write_json(args.output / "metadata.json", metadata)
    write_json(args.output / "training_summary.json", dict(
        status="SUCCESS", start_step=start, end_step=end, reason=metadata["stop_reason"],
        wall_time_s=metadata["training_wall_s"]))
    print(f"[END] status=SUCCESS reason={metadata['stop_reason']} step={end}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG, type=Path)
    parser.add_argument("--initial-weights", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fixture", type=Path)
    source.add_argument("--sample-plan", type=Path)
    parser.add_argument("--train-input", type=Path, help="裁剪后的 blur LMDB")
    parser.add_argument("--train-target", type=Path, help="裁剪后的 sharp LMDB")
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--schedule-steps", type=int, help="覆盖官方配置中的 T_max")
    parser.add_argument("--snapshot-step", type=int, action="append",
                        help="导出指定步，可重复指定。默认首步，传 0 禁用")
    parser.add_argument("--max-steps", type=int, help="本次运行停止时的全局更新步")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--validation-every", type=int, default=0)
    parser.add_argument("--validation-images", type=int, default=0)
    parser.add_argument("--validate-start", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.snapshot_step is None:
        args.snapshot_step = [] if args.resume else [1]
    elif args.snapshot_step == [0]:
        args.snapshot_step = []
    if args.steps < 1 or (args.max_steps is not None and not 1 <= args.max_steps <= args.steps):
        parser.error("需要正的 --steps 和 [1, steps] 内的 --max-steps")
    if args.resume and not (args.sample_plan or args.fixture):
        parser.error("续训需要可精确回放的 --sample-plan 或 --fixture")
    if min(args.checkpoint_every, args.validation_every, args.validation_images) < 0:
        parser.error("保存间隔、验证间隔和图像数量必须为非负数")
    if args.validate_start and not args.validation_every:
        parser.error("--validate-start 需要设置验证间隔")
    if args.validation_every and not (args.validation_images and args.validation_root and args.manifest):
        parser.error("验证需要 --validation-images、--validation-root 和 --manifest")
    if args.schedule_steps is not None and args.schedule_steps < args.steps:
        parser.error("--schedule-steps 必须大于或等于 --steps")
    if args.patch_size is not None and args.patch_size < 1:
        parser.error("--patch-size 必须为正数")
    if (args.train_input is None) != (args.train_target is None):
        parser.error("--train-input 和 --train-target 必须一同设置")
    if args.fixture and (args.train_input or args.patch_size):
        parser.error("--fixture 使用已有输入尺寸和样本，不支持 LMDB 或 patch 配置")
    if args.sample_plan and (not args.train_input or args.patch_size):
        parser.error("--sample-plan 需要显式 LMDB 路径，patch 由计划指定")
    train(args)


if __name__ == "__main__":
    main()
