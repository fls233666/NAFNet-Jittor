"""从固定参考重放前向，对照 Jittor .pkl 的逐层输出。"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import cv2
import jittor as jt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nafnet_jt.inference import predict, restoration_model
from nafnet_jt.runtime import configure_cuda

from tools.artifact_io import read_json, sha256, write_json
from tools.metrics import tensor2img


FIELDS = ["test_id", "stage", "case_id", "step", "tensor_name", "shape", "dtype",
          "mae", "max_abs", "relative_l2", "cosine", "threshold", "status", "notes"]


def tensor_errors(actual, expected):
    """比较相同 shape 的有限 FP32 张量，用 float64 统计误差。"""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"预期 {expected.shape} {expected.dtype}，实际 {actual.shape} {actual.dtype}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("前向张量含 NaN 或 Inf")
    a = actual.astype(np.float64).ravel()
    b = expected.astype(np.float64).ravel()
    difference = a - b
    absolute = np.abs(difference)
    a_norm, b_norm = np.linalg.norm(a), np.linalg.norm(b)
    cosine = float(np.dot(a, b) / (a_norm * b_norm)) if a_norm and b_norm else "N/A"
    return dict(mae=float(absolute.mean()), max_abs=float(absolute.max()),
                relative_l2=float(np.linalg.norm(difference) / max(b_norm, 1e-12)), cosine=cosine)


def record_tensor(writer, case_id, name, actual, expected, limit, stage):
    """记录一项比较，保留失败而继续检查后续层。"""
    errors = tensor_errors(actual, expected)
    if stage == "output":
        passed = errors["mae"] <= limit["mae"] and errors["max_abs"] <= limit["max_abs"]
    else:
        passed = np.allclose(actual, expected, **limit)
    status = "PASS" if passed else "FAIL"
    writer.writerow(dict(test_id=f"{case_id}/{name}", stage=stage, case_id=case_id, step="",
                         tensor_name=name, shape="x".join(map(str, actual.shape)), dtype=str(actual.dtype),
                         threshold=json.dumps(limit), status=status, **errors))
    return status, errors


def compare_layers(model, fixture, image, writer, case_id, limits, output):
    """用官方同名层输出逐层对比，保留 Jittor 原始数组。"""
    layers = set(fixture.files) - {"input", "target", "output"}
    remaining = set(layers)
    visited = set()
    failures = []
    handles = []

    def capture(name):
        def hook(_module, _inputs, value):
            key = f"{name}.second" if name in visited else name
            visited.add(name)
            if key not in remaining:
                raise ValueError(f"{case_id}: 未预期的 hook {key}")
            remaining.remove(key)
            array = value.numpy()
            status, _ = record_tensor(writer, case_id, key, array, fixture[key], limits["operator"], "layer")
            if status == "FAIL":
                failures.append(key)
            np.save(output / f"{key}.npy", array, allow_pickle=False)
        return hook

    if layers:
        for name, module in model.named_modules():
            if name in layers:
                module.register_forward_hook(capture(name))
                handles.append(module)
        try:
            predict(model, image)
        finally:
            for module in handles:
                module.remove_forward_hook()
        if remaining:
            raise ValueError(f"{case_id}: 缺少特征输出 {sorted(remaining)}")
    return failures


def save_images(output, image_id, fixture, candidate):
    """生成固定图像的输入、GT、双方恢复结果、误差图和原始误差数组。"""
    directory = output / "restorations" / image_id
    directory.mkdir(parents=True)
    reference = fixture["output"]
    difference = candidate - reference
    np.save(directory / "jittor_minus_pytorch.npy", difference, allow_pickle=False)
    images = {
        "input": tensor2img(fixture["input"]),
        "gt": tensor2img(fixture["target"]),
        "pytorch": tensor2img(reference),
        "jittor": tensor2img(candidate),
    }
    per_pixel = np.abs(difference[0]).max(axis=0)
    scale = float(per_pixel.max())
    scaled = np.rint(per_pixel * (255 / scale)).astype(np.uint8) if scale else np.zeros_like(per_pixel, dtype=np.uint8)
    images["error"] = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    for label, array in images.items():
        path = directory / f"{label}.png"
        if not cv2.imwrite(str(path), array):
            raise OSError(f"无法保存 {path}")
    write_json(directory / "image.json", dict(image_id=image_id, mode="whole_image",
               error="max absolute FP32 difference across RGB", error_range=[0, scale],
               shape=list(candidate.shape), dtype=str(candidate.dtype)))


def run(args):
    """重放 YAML 中定义的全部前向用例，输出日志、原始数组和比较 CSV。"""
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.config.resolve().parent
    limits = yaml.safe_load((root / config["thresholds"]).read_text(encoding="utf-8"))
    runtime = configure_cuda(args.cuda_arch)
    ordered = config.get("ordered_fp32", False)
    if not isinstance(ordered, bool):
        raise ValueError(f"{args.config}: ordered_fp32 必须为布尔值")
    if args.ordered_fp32 is not None:
        ordered = args.ordered_fp32
    runtime["ordered_fp32"] = ordered
    if "torch" in sys.modules:
        raise RuntimeError("Jittor 进程意外加载了 PyTorch")
    args.output.mkdir(parents=True, exist_ok=False)
    print(json.dumps(runtime, ensure_ascii=False), flush=True)
    cases = {}
    models = {}
    with (args.output / "layer_alignment.csv").open("x", newline="", encoding="utf-8", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for case_id, spec in config["cases"].items():
            path = (root / spec["fixture"]).resolve()
            weights = (root / spec.get("weights", config["pretrained_weights"])).resolve()
            fixture_info = read_json(path.with_suffix(".manifest.json"))
            weights_info = read_json(weights.with_suffix(".manifest.json"))
            if sha256(path) != fixture_info["npz_sha256"] or sha256(weights) != weights_info["pkl_sha256"]:
                raise ValueError(f"{case_id}: 权重或参考数组哈希不一致")
            source_sha = weights_info["checkpoint_sha256"] or weights_info["npz_sha256"]
            if source_sha != fixture_info["weights_sha256"]:
                raise ValueError(f"{case_id}: 权重来源 SHA256 与参考数组不一致")
            if weights not in models:
                models[weights] = restoration_model(weights, ordered=ordered)
            model = models[weights]
            directory = args.output / "arrays" / case_id
            directory.mkdir(parents=True)
            with np.load(path, allow_pickle=False) as fixture:
                image = fixture["input"]
                candidate = predict(model, image)
                status, errors = record_tensor(writer, case_id, "output", candidate, fixture["output"],
                                               limits["network_output"], "output")
                np.save(directory / "output.npy", candidate, allow_pickle=False)
                if "image_id" in spec:
                    save_images(args.output, spec["image_id"], fixture, candidate)
                failures = compare_layers(model, fixture, image, writer, case_id, limits, directory)
                cases[case_id] = dict(status=status, **errors, shape=list(candidate.shape), fixture=str(path),
                                      fixture_sha256=fixture_info["npz_sha256"], weights=str(weights),
                                      pkl_sha256=weights_info["pkl_sha256"],
                                      first_layer_outside_allclose=failures[0] if failures else None,
                                      layers_outside_allclose=failures,
                                      layer_count=len(fixture.files) - 2 - int("target" in fixture))
                print(f"{status} {case_id} MAE={errors['mae']:.8g} MaxAbs={errors['max_abs']:.8g} "
                      f"首个超差层 {cases[case_id]['first_layer_outside_allclose']}", flush=True)
    passed = all(case["status"] == "PASS" for case in cases.values())
    write_json(args.output / "forward_summary.json", dict(status="PASS" if passed else "FAIL",
               runtime=runtime, cwd=str(Path.cwd()), executable=sys.executable,
               config=str(args.config.resolve()), config_sha256=sha256(args.config),
               thresholds_sha256=sha256(root / config["thresholds"]), cases=cases))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ordered-fp32", action=argparse.BooleanOptionalAction,
                        help="覆盖配置中的固定 FP32 累加顺序选项")
    parser.add_argument("--cuda-arch", type=int, default=os.environ.get("NAFNET_JITTOR_CUDA_ARCH"))
    if not run(parser.parse_args()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
