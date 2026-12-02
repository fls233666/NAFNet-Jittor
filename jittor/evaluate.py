"""使用 Jittor + NumPy/OpenCV 逐张评估 GoPro 测试集。"""

import argparse
from contextlib import closing
import csv
import os
from pathlib import Path
import sys
import time

import cv2
import lmdb
import numpy as np

from nafnet_jt.inference import decode_image, image_to_model, predict, restoration_model
from nafnet_jt.runtime import configure_cuda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.artifact_io import read_json, sha256, write_json
from tools.metrics import psnr, ssim, tensor2img


def evaluate(args):
    """按已核验的 GoPro LMDB 清单读图，生成逐图指标和均值。"""
    ids = read_json(args.manifest)["splits"]["test_full_lmdb"]["pairs"]
    if len(ids) != 1111 or len(set(ids)) != len(ids):
        raise ValueError(f"{args.manifest}: 预期 1111 对唯一的测试图")
    if args.limit is not None:
        ids = ids[:args.limit]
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
               scope="gopro_full" if args.limit is None else "gopro_subset"))
    print(f"GoPro {len(ids)} 张整图，权重 {args.weights}", flush=True)
    if args.save_images:
        (args.output / "restored").mkdir()
    options = dict(readonly=True, lock=False, readahead=False)
    scores = []
    started = time.perf_counter()
    with (closing(lmdb.open(str(input_path), **options)) as input_db,
          closing(lmdb.open(str(target_path), **options)) as target_db,
          input_db.begin() as input_txn, target_db.begin() as target_txn,
          (args.output / "jittor_image_metrics.csv").open("x", newline="", encoding="utf-8") as stream):
        writer = csv.DictWriter(stream, fieldnames=["image_id", "height", "width", "inference_mode", "psnr", "ssim"])
        writer.writeheader()
        for index, image_id in enumerate(ids, start=1):
            image_key = image_id.encode("ascii")
            blurry, sharp = input_txn.get(image_key), target_txn.get(image_key)
            if blurry is None or sharp is None:
                raise ValueError(f"{image_id}: GoPro LMDB 缺少图像对")
            image = image_to_model(decode_image(blurry, image_id))
            target = decode_image(sharp, image_id)
            if image.shape[-2:] != (720, 1280) or target.shape != (720, 1280, 3):
                raise ValueError(f"{image_id}: 预期 720×1280 整图，实际 {image.shape} / {target.shape}")
            restored = tensor2img(predict(model, image))
            if args.save_images:
                path = args.output / "restored" / f"{image_id}.png"
                if not cv2.imwrite(str(path), restored, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"无法保存 {path}")
            image_psnr, image_ssim = psnr(restored, target), ssim(restored, target)
            if not np.isfinite([image_psnr, image_ssim]).all():
                raise ValueError(f"{image_id}: 指标非有限 {image_psnr} / {image_ssim}")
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
    parser.add_argument("--save-images", action="store_true", help="保存逐图 uint8 PNG，供独立指标复核")
    parser.add_argument("--cuda-arch", type=int, default=os.environ.get("NAFNET_JITTOR_CUDA_ARCH"))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
