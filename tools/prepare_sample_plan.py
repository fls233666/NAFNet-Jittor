"""生成 Phase 5 固定批和真实 GoPro 计划。"""

import argparse
from pathlib import Path

import cv2
import yaml

from artifact_io import read_json, write_json
from gopro_data import PairedLMDB, make_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-batch", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    data, train, experiment = (config[key] for key in ("data", "train", "experiment"))
    base = args.config.resolve().parent
    root = base / data["root"]
    ids = read_json(base / data["manifest"])["splits"]["train_512_lmdb"]["pairs"]
    cv2.setNumThreads(1)
    with PairedLMDB(root / "train/blur_crops.lmdb", root / "train/sharp_crops.lmdb") as dataset:
        plan = make_plan(dataset, ids, patch_size=data["patch_size"], batch_size=data["batch_size"],
                         accumulation_steps=train["accumulation_steps"], seed=experiment["seed"],
                         steps=1 if args.fixed_batch else train["total_steps"], use_flip=data["use_flip"],
                         use_rot=data["use_rot"])
    if args.fixed_batch:
        batch = plan["updates"][0]["microbatches"]
        plan["updates"] = [dict(step=step, microbatches=batch) for step in range(1, train["total_steps"] + 1)]
    write_json(args.output, plan)


if __name__ == "__main__":
    main()
