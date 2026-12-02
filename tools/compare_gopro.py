"""按图像 ID 比较两框架在官方 GoPro 口径下的评价结果。"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from artifact_io import read_json, sha256, write_json


def read_scores(path, expected):
    """读取完整的 720×1280 整图指标，检查每个 ID 恰好出现一次。"""
    result = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            image_id = row["image_id"]
            if image_id in result:
                raise ValueError(f"{path}: 重复图像 ID {image_id}")
            if (row["height"], row["width"], row["inference_mode"]) != ("720", "1280", "whole_image"):
                raise ValueError(f"{path}/{image_id}: 预期 720×1280 整图")
            scores = tuple(float(row[key]) for key in ("psnr", "ssim"))
            if not np.isfinite(scores).all():
                raise ValueError(f"{path}/{image_id}: 指标非有限 {scores}")
            result[image_id] = scores
    if result.keys() != set(expected):
        raise ValueError(f"{path}: 缺失 {len(set(expected) - result.keys())}，额外 {len(result.keys() - set(expected))}")
    return np.array([result[name] for name in expected], dtype=np.float64)


def compare(args):
    """输出逐图有符号及绝对差，汇总均值、分位数和超差样本。"""
    ids = read_json(args.manifest)["splits"]["test_full_lmdb"]["pairs"]
    if len(ids) != 1111 or len(set(ids)) != len(ids):
        raise ValueError("需要完整且无重复的 GoPro 清单")
    limits = yaml.safe_load(args.config.read_text(encoding="utf-8"))["gopro"]
    pytorch = read_scores(args.pytorch, ids)
    jittor = read_scores(args.jittor_official_scoring, ids)
    shared = read_scores(args.jittor_shared_scoring, ids)
    delta = jittor - pytorch
    summary = {"images": len(ids), "inference_mode": "whole_image", "metrics": {}}
    thresholds = np.array([limits["psnr_abs"], limits["ssim_abs"]])
    args.output.mkdir(parents=True, exist_ok=False)
    fields = ["image_id", "height", "width", "inference_mode"]
    for name in ("psnr", "ssim"):
        fields.extend(f"{name}_{suffix}" for suffix in
                      ("pytorch", "jittor", "delta", "abs_delta", "outside_threshold", "jittor_shared"))
    with (args.output / "image_metrics_alignment.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, image_id in enumerate(ids):
            row = dict(image_id=image_id, height=720, width=1280, inference_mode="whole_image")
            for column, name in enumerate(("psnr", "ssim")):
                diff = float(delta[index, column])
                row.update({f"{name}_pytorch": pytorch[index, column], f"{name}_jittor": jittor[index, column],
                            f"{name}_delta": diff, f"{name}_abs_delta": abs(diff),
                            f"{name}_outside_threshold": abs(diff) > thresholds[column],
                            f"{name}_jittor_shared": shared[index, column]})
            writer.writerow(row)
    for column, name in enumerate(("psnr", "ssim")):
        absolute = np.abs(delta[:, column])
        ps50, ps95, ps99 = np.quantile(absolute, [0.5, 0.95, 0.99])
        shared_error = np.abs(shared[:, column] - jittor[:, column])
        largest = int(absolute.argmax())
        summary["metrics"][name] = dict(
            threshold=float(thresholds[column]), pytorch_mean=float(pytorch[:, column].mean()),
            jittor_mean=float(jittor[:, column].mean()), mean_delta=float(delta[:, column].mean()),
            abs_mean_delta=abs(float(delta[:, column].mean())), mean_abs_delta=float(absolute.mean()),
            p50_abs_delta=float(ps50), p95_abs_delta=float(ps95), p99_abs_delta=float(ps99),
            max_abs_delta=float(absolute[largest]), max_abs_image_id=ids[largest],
            outside_threshold=[ids[i] for i in np.flatnonzero(absolute > thresholds[column])],
            shared_abs_mean_error=abs(float((shared[:, column] - jittor[:, column]).mean())),
            shared_max_abs_error=float(shared_error.max()),
        )
    passed = all(item["abs_mean_delta"] <= item["threshold"] for item in summary["metrics"].values())
    summary["status"] = "PASS" if passed else "FAIL"
    summary["sources"] = {}
    for key in ("manifest", "config", "pytorch", "jittor_official_scoring", "jittor_shared_scoring"):
        path = getattr(args, key)
        summary["sources"][key] = dict(path=str(path.resolve()), sha256=sha256(path))
    write_json(args.output / "image_metrics_summary.json", summary)
    for name, stats in summary["metrics"].items():
        print(f"{name}: PyTorch={stats['pytorch_mean']:.10f} Jittor={stats['jittor_mean']:.10f} "
              f"均值差={stats['mean_delta']:+.6g} 逐图最大差={stats['max_abs_delta']:.6g} "
              f"逐图超差={len(stats['outside_threshold'])}")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--pytorch", required=True, type=Path)
    parser.add_argument("--jittor-official-scoring", required=True, type=Path)
    parser.add_argument("--jittor-shared-scoring", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    if not compare(parser.parse_args()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
