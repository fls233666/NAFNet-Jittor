"""在独立 Jittor 进程重放官方 GPU 算子和网络参考数据。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

import jittor as jt
from jittor import nn
import numpy as np
import yaml

from nafnet_jt.models import LayerNorm2d, LocalAvgPool2d, NAFBlock, NAFNet, NAFNetLocal, SimpleGate
from nafnet_jt.runtime import configure_cuda


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "artifacts/baseline"
PHASE2 = ROOT / "artifacts/alignment/phase2"
REFERENCE = PHASE2 / "operator_reference_v2"
CONFIG = ROOT / "configs/alignment.yml"
REPORT = None
OUTPUT = None
FIELDS = (
    "test_id", "stage", "case_id", "step", "tensor_name", "shape", "dtype", "mae",
    "max_abs", "p95_abs", "p99_abs", "relative_l2", "cosine", "threshold", "status", "notes",
)


def assign_parameters(module, arrays, verify_values=False):
    """将参考数组复制到已注册的 FP32 Jittor Var，用于测试。"""
    parameters = dict(module.named_parameters())
    if parameters.keys() != arrays.keys():
        raise AssertionError(f"参数映射不一致，缺少 {arrays.keys() - parameters.keys()}，"
                             f"额外 {parameters.keys() - arrays.keys()}")
    for name, param in parameters.items():
        value = arrays[name]
        if tuple(param.shape) != value.shape or str(param.dtype) != str(value.dtype):
            raise AssertionError(f"{name}: 预期 {param.shape} {param.dtype}，实际 {value.shape} {value.dtype}")
        param.assign(jt.array(value))
    if verify_values:
        for name, param in parameters.items():
            np.testing.assert_array_equal(param.numpy(), arrays[name], err_msg=name)


def operator(case):
    """从 fixture 的选项构造对应的 Jittor 算子，返回前向及参数模块。"""
    name = case["operator"]
    options = case["options"]
    if name == "padding":
        return lambda x: nn.pad(x, **options), None
    if name == "sca":
        sca = NAFBlock(**options).sca
        return lambda x: x * sca(x), sca
    if name == "pixel_shuffle":
        module = nn.PixelShuffle(options["scale"])
    else:
        constructor = {
            "conv2d": nn.Conv2d, "layer_norm": LayerNorm2d, "simple_gate": SimpleGate,
            "local_pool": LocalAvgPool2d, "nafblock": NAFBlock,
        }[name]
        module = constructor(**options)
    return module, module


class Phase2Tests(unittest.TestCase):
    """使用同一份输入、参数和上游梯度逐项比较 CUDA 结果。"""

    @classmethod
    def setUpClass(cls):
        cls.thresholds = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        cls.manifest = json.loads((REFERENCE / "manifest.json").read_text(encoding="utf-8"))
        arch = os.environ.get("NAFNET_JITTOR_CUDA_ARCH")
        runtime = configure_cuda(int(arch) if arch else None)
        jt.set_global_seed(cls.manifest["seed"])
        print(json.dumps(dict(runtime, cwd=str(Path.cwd()), executable=sys.executable,
                              reference=str(REFERENCE), config=str(CONFIG)), ensure_ascii=False), flush=True)
        if "torch" in sys.modules:
            raise RuntimeError("Jittor 测试进程加载了 PyTorch")

    def compare(self, case_id, name, actual, expected, kind="operator", notes=""):
        """记录 float64 误差统计和 FP32 验收判定。"""
        threshold = self.thresholds[kind]
        row = dict(
            test_id=f"{case_id}/{name}", stage=kind, case_id=case_id, step="",
            tensor_name=name, shape="x".join(map(str, actual.shape)), dtype=str(actual.dtype),
            threshold=json.dumps(threshold, sort_keys=True), notes=notes, status="FAIL",
        )
        comparable = (
            actual.shape == expected.shape and actual.dtype == expected.dtype
            and np.isfinite(actual).all() and np.isfinite(expected).all()
        )
        if comparable:
            ref = expected.astype(np.float64).reshape(-1)
            candidate = actual.astype(np.float64).reshape(-1)
            error = candidate - ref
            absolute = np.abs(error)
            ref_norm = np.linalg.norm(ref)
            candidate_norm = np.linalg.norm(candidate)
            cosine = np.dot(ref, candidate) / (ref_norm * candidate_norm) if ref_norm and candidate_norm else None
            p95, p99 = np.quantile(absolute, (0.95, 0.99))
            row.update(mae=absolute.mean(), max_abs=absolute.max(), p95_abs=p95, p99_abs=p99,
                       relative_l2=np.linalg.norm(error) / max(ref_norm, 1e-12),
                       cosine="N/A" if cosine is None else cosine)
            if kind == "operator":
                passed = np.allclose(candidate, ref, **threshold)
                row["notes"] += f" | allclose 超差点 {np.count_nonzero(absolute > threshold['atol'] + threshold['rtol'] * np.abs(ref))}"
            elif kind == "network_output":
                passed = row["mae"] <= threshold["mae"] and row["max_abs"] <= threshold["max_abs"]
            else:
                near_zero = np.max(np.abs(ref)) <= threshold["near_zero_reference_max_abs"]
                passed = (row["max_abs"] <= threshold["near_zero_error_max_abs"] if near_zero
                          else row["relative_l2"] <= threshold["relative_l2"]
                          and cosine is not None and cosine >= threshold["cosine"])
                row["notes"] += f" | 参考梯度最大绝对值 {np.max(np.abs(ref)):.5g}"
            row["status"] = "PASS" if passed else "FAIL"
        else:
            row["notes"] += f" | 预期 {expected.shape} {expected.dtype} 且全部有限"
        if REPORT is not None:
            REPORT.writerow(row)
        self.assertEqual(row["status"], "PASS", str(row))

    def test_operator_references(self):
        for case in self.manifest["cases"]:
            case_id = case["id"]
            with self.subTest(case=case_id):
                fixture = REFERENCE / case["file"]
                self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(), case["sha256"])
                with np.load(fixture, allow_pickle=False) as arrays:
                    self.check_operator(case, arrays)

    def check_operator(self, case, arrays):
        """一次读取并验证前向、输入梯度和全部参数梯度。"""
        case_id = case["id"]
        forward, module = operator(case)
        if module is not None:
            values = {key.removeprefix("parameter."): arrays[key] for key in arrays.files
                      if key.startswith("parameter.")}
            assign_parameters(module, values)
            parameters = dict(module.named_parameters())
        else:
            parameters = {}

        x = jt.array(arrays["input"]).start_grad()
        y = forward(x)
        upstream = jt.array(arrays["target_gradient"]).stop_grad()
        output = y.numpy()
        self.compare(case_id, "output", output, arrays["output"])
        if case["operator"] == "pixel_shuffle":
            np.testing.assert_array_equal(output, arrays["output"])
        if case["operator"] == "local_pool" and case["options"]["auto_pad"] and output.shape == tuple(x.shape):
            # 单独统计复制边缘的误差，避免被大面积内部像素稀释。
            def border(image):
                return np.concatenate([image[..., 0, :].ravel(), image[..., -1, :].ravel(),
                                       image[..., 1:-1, 0].ravel(), image[..., 1:-1, -1].ravel()])

            self.compare(case_id, "output_border", border(output), border(arrays["output"]))

        gradients = jt.grad((y * upstream).sum(), [x, *parameters.values()])
        jt.sync_all(True)
        for name, gradient in zip(["input", *parameters], gradients):
            with self.subTest(case=case_id, gradient=name):
                self.compare(case_id, f"gradient.{name}", gradient.numpy(),
                             arrays[f"gradient.{name}"], "gradient")
        print(f"已比较 {case_id}: {output.shape}，{len(gradients)} 项梯度", flush=True)

    def test_structure_and_trainability(self):
        expected = self.manifest["structure"]
        model = NAFNetLocal()
        params = dict(model.named_parameters())
        self.assertEqual(model.padder_size, expected["padder_size"])
        self.assertEqual([len(stage) for stage in model.encoders], expected["encoder_blocks"])
        self.assertEqual(len(model.middle_blks), expected["middle_blocks"])
        self.assertEqual([len(stage) for stage in model.decoders], expected["decoder_blocks"])
        self.assertEqual({name: list(param.shape) for name, param in params.items()}, expected["parameters"])
        self.assertEqual(params.keys(), model.state_dict().keys())
        self.assertEqual({id(param) for param in params.values()}, {id(param) for param in model.parameters()})
        self.assertTrue(all(not param.is_stop_grad() for param in params.values()))
        windows = {name: list(module.kernel_size) for name, module in model.named_modules()
                   if isinstance(module, LocalAvgPool2d)}
        self.assertEqual(windows, expected["local_windows"])
        self.assertEqual(model.base_size, (384, 384))
        self.assertEqual(model.train_size, (1, 3, 256, 256))
        self.assertTrue(all(up[0].bias is None for up in model.ups))
        self.assertEqual([stage[0].beta.shape[1] for stage in model.encoders], [32, 64, 128, 256])
        self.assertEqual(model.middle_blks[0].beta.shape[1], 512)
        self.assertEqual([stage[0].beta.shape[1] for stage in model.decoders], [256, 128, 64, 32])
        scalars = sum(param.numel() for param in params.values())
        print(f"width32: {len(params)} 个参数张量，{scalars} 个标量，{len(windows)} 个局部池化窗口",
              flush=True)
        if REPORT is not None:
            with (OUTPUT.parent / "network_structure.json").open("x", encoding="utf-8") as stream:
                json.dump(dict(expected, parameter_tensors=len(params), parameter_scalars=scalars,
                               parameter_bytes_fp32=scalars * 4, local_base_size=model.base_size,
                               local_train_size=model.train_size, dtype="float32",
                               encoder_channels=[32, 64, 128, 256], middle_channels=512,
                               decoder_channels=[256, 128, 64, 32]), stream, indent=2)
                stream.write("\n")

        block = NAFBlock(8)
        np.testing.assert_array_equal(block.beta.numpy(), np.zeros((1, 8, 1, 1), np.float32))
        np.testing.assert_array_equal(block.gamma.numpy(), np.zeros((1, 8, 1, 1), np.float32))
        block.eval().train()
        x = jt.array(np.linspace(-1, 1, 8 * 3 * 5, dtype=np.float32).reshape(1, 8, 3, 5))
        before = block(x)
        np.testing.assert_array_equal(before.numpy(), x.numpy())
        optimizer = jt.optim.SGD(block.parameters(), lr=0.01)
        optimizer.step((before * before).mean())
        jt.sync_all(True)
        self.assertTrue(np.any(block.beta.numpy() != 0))
        self.assertTrue(np.any(block.gamma.numpy() != 0))

    def test_edge_shapes(self):
        with self.assertRaisesRegex(ValueError, "偶数通道"):
            SimpleGate()(jt.zeros((1, 3, 2, 4)))
        with self.assertRaisesRegex(ValueError, "NCHW"):
            LayerNorm2d(4)(jt.zeros((1, 3, 2, 4)))
        model = NAFNet(width=4, enc_blk_nums=(1,), dec_blk_nums=(1,)).eval()
        with jt.no_grad():
            image = jt.ones((1, 3, 1, 3))
            padded = model.check_image_size(image)
            expected = np.pad(image.numpy(), ((0, 0), (0, 0), (0, 1), (0, 1)))
            self.compare("nafnet_1x3", "padded_input", padded.numpy(), expected)
            actual = model(image).numpy()
            self.assertEqual(actual.shape, (1, 3, 1, 3))
            self.assertTrue(np.isfinite(actual).all())
        pool = LocalAvgPool2d((6, 8))
        for shape, output_shape in [((1, 2, 3, 5), (1, 2, 1, 1)), ((1, 2, 7, 9), (1, 2, 7, 9))]:
            self.assertEqual(tuple(pool(jt.ones(shape)).shape), output_shape)
            self.assertEqual(pool.kernel_size, (6, 8))

    def check_network(self, case_id, weights, reference_dir=BASELINE / "reference_inputs"):
        """用固定输入/输出验证完整 width32 的原始 FP32 输出。"""
        model = NAFNetLocal()
        weight_path = BASELINE / f"{weights}_weights.npz"
        with np.load(weight_path, allow_pickle=False) as state:
            assign_parameters(model, state, verify_values=True)
        model.eval()
        path = reference_dir / f"{case_id}.npz"
        with np.load(path, allow_pickle=False) as fixture, jt.no_grad():
            image = jt.array(fixture["input"])
            output = model(image)
            jt.sync_all(True)
            actual = output.numpy()
            self.compare(case_id, "output", actual, fixture["output"], "network_output",
                         notes=f"fixture={path.name}, weights={weight_path.name}, FP32 整图")
        print(f"已比较 width32 {case_id}: {actual.shape}，整图原始浮点输出", flush=True)

    def test_network_initial(self):
        self.check_network("initial_64x64", "initial")

    def test_network_odd_size(self):
        self.check_network("pretrained_gopro_crop_79x113", "pretrained", PHASE2 / "reference_inputs")

    def check_synthetic_stress(self):
        """复验 Phase 1 中会放大 FP32 归约差的固定合成输入。"""
        self.check_network("pretrained_79x113", "pretrained")

    def test_network_local_512(self):
        self.check_network("pretrained_512x512", "pretrained")

    def test_network_local_720p(self):
        self.check_network("pretrained_gopro_GOPR0384_11_00-000001", "pretrained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args, unittest_args = parser.parse_known_args()
    REFERENCE = args.reference.resolve()
    CONFIG = args.config.resolve()
    if args.output:
        OUTPUT = args.output
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("x", newline="", encoding="utf-8", buffering=1) as stream:
            REPORT = csv.DictWriter(stream, fieldnames=FIELDS)
            REPORT.writeheader()
            result = unittest.main(argv=[sys.argv[0], *unittest_args], exit=False).result
        sys.exit(0 if result.wasSuccessful() else 1)
    else:
        unittest.main(argv=[sys.argv[0], *unittest_args])
