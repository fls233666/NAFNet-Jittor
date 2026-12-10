"""在单卡上逐张整图评估 GoPro，沿用官方读图、量化和指标函数。"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

from common import TEST_CONFIG, TORCH_ROOT, build_model, configure_pytorch, load_checkpoint, sha256

import cv2
import numpy as np
import torch

from basicsr import metrics
from basicsr.data.paired_image_dataset import PairedImageDataset
from basicsr.utils import tensor2img
from basicsr.utils.options import parse

sys.path.insert(0, str(TORCH_ROOT.parent))
from tools.metrics import psnr, ssim


def evaluate(args):
    """以 batch=1 和 RGB FP32 输入运行官方模型，写逐图 CSV 及平均指标。"""
    config = parse(str(args.config), is_train=False)
    spec = config["datasets"]["test"]
    if args.input_dir:
        spec["dataroot_lq"] = str(args.input_dir.resolve())
        spec["dataroot_gt"] = str(args.target_dir.resolve())
        spec["io_backend"] = {"type": args.backend}
    else:
        for key in ("dataroot_lq", "dataroot_gt"):
            spec[key] = str((TORCH_ROOT / spec[key]).resolve())

    backend = spec["io_backend"]["type"]
    dataset = PairedImageDataset(spec)
    dataset.paths.sort(key=lambda pair: pair["lq_path"])
    if args.scope == "gopro_full" and len(dataset) != 1111:
        raise ValueError(f"完整 GoPro 测试应有 1111 对，实际 {len(dataset)}")
    if not len(dataset):
        raise ValueError("GoPro 测试样本为空")
    if args.restored_dir:
        rendered = {path.stem for path in args.restored_dir.glob("*.png")}
        expected = {_image_id(pair["lq_path"], backend) for pair in dataset.paths}
        if rendered != expected:
            raise ValueError(f"{args.restored_dir}: 缺失 {len(expected - rendered)} 图，额外 {len(rendered - expected)} 图")
        source = dict(restored_dir=str(args.restored_dir.resolve()), source_kind="stored_png")
    else:
        model = build_model(args.config)
        checkpoint = load_checkpoint(model, args.checkpoint)
        model.cuda().eval()
        source = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint),
                      dtype="float32", checkpoint_layout=checkpoint)
    metric_functions = {}
    for name, options in config["val"]["metrics"].items():
        parameters = dict(options)
        metric_functions[name] = (getattr(metrics, parameters.pop("type")), parameters)

    selected = set(args.save_image_id)
    if selected:
        available = {_image_id(pair["lq_path"], backend) for pair in dataset.paths}
        if not selected <= available:
            raise ValueError(f"要求保存的图像不在范围内 {sorted(selected - available)}")
    args.output.mkdir(parents=True, exist_ok=True)
    if selected:
        (args.output / "restored").mkdir()
    totals = {name: [] for name in metric_functions}
    csv_path = args.output / "pytorch_image_metrics.csv"
    summary = dict(scope=args.scope, images=len(dataset), inference_mode="whole_image",
                   dataset_input=spec["dataroot_lq"], dataset_target=spec["dataroot_gt"],
                   config=str(args.config.resolve()), cwd=str(Path.cwd()), executable=sys.executable,
                   batch_size=1, backend=backend,
                   scoring="shared_numpy_opencv" if args.common_metrics else "official_basicsr",
                   saved_image_ids=sorted(selected), **source)
    started = time.perf_counter()
    with csv_path.open("x", encoding="utf-8", newline="") as csv_file, torch.no_grad():
        writer = csv.DictWriter(csv_file, fieldnames=[
            "image_id", "height", "width", "inference_mode", *metric_functions])
        writer.writeheader()
        for index in range(len(dataset)):
            pair = dataset[index]
            if pair["lq"].shape != pair["gt"].shape:
                raise ValueError(f"成对图像尺寸不同 {pair['lq_path']} / {pair['gt_path']}")
            image_id = _image_id(pair["lq_path"], backend)
            target = tensor2img(pair["gt"])
            if args.restored_dir:
                path = args.restored_dir / f"{image_id}.png"
                restored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if restored is None or restored.shape != target.shape or restored.dtype != np.uint8:
                    raise ValueError(f"{path}: 预期与 GT 相同尺寸的 BGR uint8 PNG")
            else:
                prediction = model(pair["lq"].unsqueeze(0).cuda())
                if not torch.isfinite(prediction).all().item():
                    raise ValueError(f"模型输出含 NaN 或 Inf {pair['lq_path']}")
                restored = tensor2img(prediction)
            if image_id in selected:
                path = args.output / "restored" / f"{image_id}.png"
                if not cv2.imwrite(str(path), restored, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"无法保存 {path}")
            height, width = restored.shape[:2]
            row = dict(image_id=image_id, height=height, width=width, inference_mode="whole_image")
            for name, (calculate, parameters) in metric_functions.items():
                if args.common_metrics:
                    shared_metric = {"psnr": psnr, "ssim": ssim}[name]
                    score = shared_metric(restored, target)
                else:
                    score = float(calculate(restored, target, **parameters))
                if np.isnan(score) or score == -np.inf:
                    raise ValueError(f"{image_id} 的 {name} 非法 {score}")
                row[name] = score
                totals[name].append(score)
            writer.writerow(row)
            csv_file.flush()
            print(f"[{index + 1}/{len(dataset)}] {row}", flush=True)
    # 完全相同的图像可能得到 +inf PSNR，用字符串保持 JSON 合法。
    summary["mean_metrics"] = {
        name: "inf" if np.isposinf(values).any() else float(np.mean(values))
        for name, values in totals.items()
    }
    summary["evaluation_seconds"] = time.perf_counter() - started
    with (args.output / "pytorch_test_summary.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def _image_id(path, backend):
    return path if backend == "lmdb" else Path(path).stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TEST_CONFIG)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--restored-dir", type=Path, help="用官方指标独立复核已有 PNG 恢复结果")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--backend", choices=["disk", "lmdb"], default="disk")
    parser.add_argument("--scope", choices=["gopro_subset", "gopro_full"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--common-metrics", action="store_true", help="GoPro 整图采用双方共用的 NumPy/OpenCV 指标")
    parser.add_argument("--save-image-id", action="append", default=[], help="保存指定 ID 的恢复 PNG")
    args = parser.parse_args()
    if (args.input_dir is None) != (args.target_dir is None):
        parser.error("--input-dir 和 --target-dir 必须一同设置")
    if args.scope == "gopro_subset" and not args.input_dir:
        parser.error("子集必须通过 --input-dir 和 --target-dir 明确指定")
    config = parse(str(args.config), is_train=False)
    if args.common_metrics:
        spec = config["val"]["metrics"]
        if set(spec) != {"psnr", "ssim"} or any(
                metric.get("crop_border", 0) or metric.get("test_y_channel", False)
                or metric.get("input_order", "HWC") != "HWC"
                or not metric.get("ssim3d", True) for metric in spec.values()):
            parser.error("--common-metrics 需要 GoPro 的整图 RGB PSNR/3D SSIM 配置")
    configure_pytorch(config["manual_seed"])
    cv2.setNumThreads(1)
    evaluate(args)


if __name__ == "__main__":
    main()
