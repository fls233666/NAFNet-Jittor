"""将 PyTorch 导出的 FP32 NPZ 严格转换为 Jittor 权重。"""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import jittor as jt
import numpy as np

from nafnet_jt.checkpoint import assign_parameters, load_weights
from nafnet_jt.models import NAFNetLocal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.artifact_io import read_json, sha256, write_json


def verify_values(model, arrays):
    """逐参数以原始字节对照，保留正负零等 FP32 位模式。"""
    for name, parameter in model.named_parameters():
        actual, expected = parameter.numpy(), arrays[name]
        if actual.dtype != expected.dtype or actual.tobytes() != expected.tobytes():
            raise ValueError(f"{name}: Jittor 参数与源 FP32 数组的字节不一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".pkl":
        parser.error("--output 须为 .pkl")
    source = read_json(args.manifest or args.input.with_suffix(".manifest.json"))
    if sha256(args.input) != source["npz_sha256"]:
        raise ValueError(f"{args.input}: NPZ SHA256 与清单不一致")
    destination = args.output.with_suffix(".manifest.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or destination.exists():
        raise FileExistsError(f"{args.output} 或 {destination} 已存在")
    jt.flags.use_cuda = 0
    with np.load(args.input, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    shapes = {name: {"shape": list(array.shape), "dtype": str(array.dtype)}
              for name, array in arrays.items()}
    count = sum(value.size for value in arrays.values())
    if shapes != source["tensors"] or len(arrays) != source["tensor_count"] or count != source["parameters"]:
        raise ValueError(f"{args.input}: 参数名称、shape、dtype 或数量与清单不一致")
    model = NAFNetLocal()
    assign_parameters(model, arrays, args.input)
    verify_values(model, arrays)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        candidate = Path(temporary) / "validated.pkl"
        jt.save(model.state_dict(to="numpy"), str(candidate))
        restored = load_weights(NAFNetLocal(), candidate)
        verify_values(restored, arrays)
        args.output.hardlink_to(candidate)
    summary = dict(status="PASS", kind=source["kind"], npz=str(args.input.resolve()),
                   npz_sha256=source["npz_sha256"], checkpoint_sha256=source.get("source_sha256"),
                   seed=source.get("seed"), pkl_sha256=sha256(args.output), tensors=shapes,
                   tensor_count=len(arrays), parameters=count, missing_keys=[], extra_keys=[],
                   mae=0, max_abs=0, bitwise_equal=True, executable=sys.executable,
                   cwd=str(Path.cwd()), jittor=jt.__version__)
    write_json(destination, summary)
    print(f"PASS {args.output}: {len(arrays)} 个张量，{count} 个参数，.pkl 回读逐字节一致")


if __name__ == "__main__":
    main()
