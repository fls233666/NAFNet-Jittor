"""从两个 Jittor 训练段读取 step 100 checkpoint 并验收续训。"""

import argparse
from pathlib import Path
import sys

import jittor as jt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from artifact_io import write_json
from compare_alignment import compare_resume


def state(run):
    """将本地可信断点转换为 NumPy 对照所用字段。"""
    source = jt.load(str(run / "checkpoints/training_step_000100.pkl"))
    moments = source["optimizer"]["moments"]
    rng = dict(source["random"])
    rng["numpy"] = [entry.tolist() if isinstance(entry, np.ndarray) else entry for entry in rng["numpy"]]
    return dict(parameters=source["model"], m={name: value["m"] for name, value in moments.items()},
                v={name: value["v"] for name, value in moments.items()}, step=source["step"],
                parameter_steps={name: value["step"] for name, value in moments.items()},
                cursor=source["cursor"], schedule=source["scheduler"], random=rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--resumed", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/alignment.yml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    summary = compare_resume("jittor", args.continuous, args.resumed,
                             state(args.continuous), state(args.resumed), config)
    write_json(args.output, summary)
    print(summary, flush=True)
    raise SystemExit(0 if summary["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
