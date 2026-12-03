"""使用转换后的权重恢复一张图像。"""

import argparse
import os
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nafnet_jt.inference import decode_image, image_to_model, predict, restoration_model
from nafnet_jt.runtime import configure_cuda

from tools.metrics import tensor2img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cuda-arch", type=int, default=os.environ.get("NAFNET_JITTOR_CUDA_ARCH"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output 须为无损 .png")
    if not args.cpu:
        configure_cuda(args.cuda_arch)
    image = image_to_model(decode_image(args.input.read_bytes(), args.input))
    restored = tensor2img(predict(restoration_model(args.weights), image))
    ok, encoded = cv2.imencode(".png", restored)
    if not ok:
        raise OSError(f"{args.output}: PNG 编码失败")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(encoded)
    print(f"{args.input} -> {args.output}，{restored.shape[0]}×{restored.shape[1]}")


if __name__ == "__main__":
    main()
