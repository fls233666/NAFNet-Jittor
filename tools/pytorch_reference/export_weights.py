"""导出随机初始权重或官方格式 params 到无损 NumPy NPZ。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from common import TEST_CONFIG, build_model, configure_pytorch, load_checkpoint, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TEST_CONFIG)
    parser.add_argument("--checkpoint", type=Path, help="省略时导出指定种子的随机初值")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    configure_pytorch(args.seed)
    model = build_model(args.config)
    metadata = dict(config=str(args.config.resolve()), cwd=str(Path.cwd()),
                    executable=sys.executable)
    if args.checkpoint:
        metadata.update(load_checkpoint(model, args.checkpoint))
        metadata.update(kind="pretrained_checkpoint", source=str(args.checkpoint.resolve()),
                        source_sha256=sha256(args.checkpoint))
    else:
        metadata.update(kind="random_initialization", seed=args.seed)
    arrays = {name: value.detach().numpy() for name, value in model.state_dict().items()}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("权重含有 NaN 或 Inf")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_suffix(".manifest.json")
    if manifest.exists():
        raise FileExistsError(manifest)
    with args.output.open("xb") as output:
        np.savez(output, **arrays)
    with np.load(args.output, allow_pickle=False) as archive:
        if set(archive.files) != set(arrays):
            raise ValueError(f"{args.output}: 回读参数名不一致")
        for name, array in arrays.items():
            restored = archive[name]
            if restored.dtype != array.dtype or not np.array_equal(restored, array):
                raise ValueError(f"{args.output}: {name} 回读值或 dtype 不一致")
    metadata.update(
        tensor_count=len(arrays), parameters=sum(a.size for a in arrays.values()),
        npz_sha256=sha256(args.output),
        tensors={name: {"shape": list(a.shape), "dtype": str(a.dtype)}
                 for name, a in arrays.items()},
    )
    with manifest.open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2)
        output.write("\n")
    print(f"{args.output}: {len(arrays)} 个张量，{metadata['parameters']} 个参数，回读一致")
    print(f"SHA256 {metadata['npz_sha256']}")


if __name__ == "__main__":
    main()
