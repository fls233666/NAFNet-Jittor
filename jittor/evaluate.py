"""使用 Jittor + NumPy/OpenCV 逐张评估 GoPro 测试集。"""

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nafnet_jt.inference import predict, restoration_model
from nafnet_jt.runtime import configure_cuda

from tools.artifact_io import read_json, sha256, write_json
from tools.gopro_data import PairedLMDB, image_to_model
from tools.metrics import psnr, ssim, tensor2img


def score_pair(model, blurry, target, image_id):
    """以 eval/no-grad 整图推理，返回 BGR uint8 恢复图和两项公共指标。"""
    if blurry.shape != (720, 1280, 3) or target.shape != blurry.shape:
        raise ValueError(f"{image_id}: 预期 720×1280 整图，实际 {blurry.shape} / {target.shape}")
    restored = tensor2img(predict(model, image_to_model(blurry)))
    image_psnr, image_ssim = psnr(restored, target), ssim(restored, target)
    if not (np.isfinite(image_ssim) and (np.isfinite(image_psnr) or image_psnr == np.inf)):
        raise ValueError(f"{image_id}: 指标非有限 {image_psnr} / {image_ssim}")
    return restored, image_psnr, image_ssim


def evaluate(args):
    """按已核验的 GoPro LMDB 清单读图，生成逐图指标和均值。"""
    ids = read_json(args.manifest)["splits"]["test_full_lmdb"]["pairs"]
    if len(ids) != 1111 or len(set(ids)) != len(ids):
        raise ValueError(f"{args.manifest}: 预期 1111 对唯一的测试图")
    if args.limit is not None:
        ids = ids[:args.limit]
    selected = set(ids if args.save_images else args.save_image_id)
    if not selected <= set(ids):
        raise ValueError(f"要求保存的图像不在范围内 {sorted(selected - set(ids))}")
    runtime = configure_cuda(args.cuda_arch)
    cv2.setNumThreads(1)
    model = restoration_model(args.weights)
    input_path = args.dataset / "input.lmdb"
    target_path = args.dataset / "target.lmdb"
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "metadata.json", dict(runtime, weights=str(args.weights.resolve()),
               weight_sha256=sha256(args.weights), dataset=str(args.dataset.resolve()),
               manifest_sha256=sha256(args.manifest), executable=sys.executable, cwd=str(Path.cwd()),
               batch_size=1, precision="FP32", images=len(ids), inference_mode="whole_image",
               scope="gopro_full" if args.limit is None else "gopro_subset",
               scoring="shared_numpy_opencv", saved_image_ids=sorted(selected)))
    print(f"GoPro {len(ids)} 张整图，权重 {args.weights}", flush=True)
    if selected:
        (args.output / "restored").mkdir()
    scores = []
    started = time.perf_counter()
    with (PairedLMDB(input_path, target_path) as dataset,
          (args.output / "jittor_image_metrics.csv").open("x", newline="", encoding="utf-8") as stream):
        writer = csv.DictWriter(stream, fieldnames=["image_id", "height", "width", "inference_mode", "psnr", "ssim"])
        writer.writeheader()
        for index, image_id in enumerate(ids, start=1):
            restored, image_psnr, image_ssim = score_pair(model, *dataset.read(image_id), image_id)
            if image_id in selected:
                path = args.output / "restored" / f"{image_id}.png"
                if not cv2.imwrite(str(path), restored, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"无法保存 {path}")
            scores.append((image_psnr, image_ssim))
            writer.writerow(dict(image_id=image_id, height=720, width=1280, inference_mode="whole_image",
                                 psnr=image_psnr, ssim=image_ssim))
            stream.flush()
            print(f"[{index}/{len(ids)}] {image_id} PSNR={image_psnr:.8f} SSIM={image_ssim:.8f}", flush=True)
    average = np.mean(scores, axis=0)
    elapsed = time.perf_counter() - started
    write_json(args.output / "summary.json", dict(images=len(ids), inference_mode="whole_image",
               mean_psnr=float(average[0]), mean_ssim=float(average[1]), elapsed_seconds=elapsed))
    print(f"完成 {len(ids)} 张，PSNR={average[0]:.10f} SSIM={average[1]:.10f}，耗时 {elapsed:.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 1111), metavar="1..1110")
    images = parser.add_mutually_exclusive_group()
    images.add_argument("--save-images", action="store_true", help="保存所有逐图 uint8 PNG，供独立指标复核")
    images.add_argument("--save-image-id", action="append", default=[], help="保存指定 ID 的恢复 PNG")
    parser.add_argument("--cuda-arch", type=int, default=os.environ.get("NAFNET_JITTOR_CUDA_ARCH"))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
