"""以 PyTorch 导出的固定块参数和输入核对 Jittor NAFBlock 的 GPU 训练。"""

import argparse
import os
from pathlib import Path

import jittor as jt
import numpy as np

from nafnet_jt.checkpoint import assign_parameters
from nafnet_jt.losses import PSNRLoss
from nafnet_jt.models import NAFBlock
from nafnet_jt.runtime import configure_cuda
from nafnet_jt.training import AdamW, CosineSchedule, train_update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-arch", type=int, default=os.environ.get("NAFNET_JITTOR_CUDA_ARCH"))
    args = parser.parse_args()
    print(configure_cuda(args.cuda_arch), flush=True)
    jt.set_global_seed(42)
    with np.load(args.fixture, allow_pickle=False) as source:
        batches = [(source["input"], source["target"])]
        weights = {key.removeprefix("weight."): source[key] for key in source.files if key.startswith("weight.")}
    model = NAFBlock(batches[0][0].shape[1]).train()
    assign_parameters(model, weights, args.fixture)
    optimizer = AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.9), eps=1e-8, weight_decay=1e-3)
    criterion = PSNRLoss()
    schedule = CosineSchedule(1e-3, 10, 1e-7)
    args.output.mkdir(parents=True, exist_ok=False)
    for step in range(1, 11):
        snapshot = {} if step in (1, 10) else None
        row = train_update(model, optimizer, criterion, batches, schedule.lr_at(step), 0.01, 42, step,
                           snapshot=snapshot)
        print(step, row, flush=True)
        if snapshot is not None:
            with (args.output / f"update_{step:04d}.npz").open("xb") as stream:
                np.savez(stream, **snapshot)


if __name__ == "__main__":
    main()
