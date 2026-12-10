"""核查 GoPro 训练/测试配对并记录模型文件的来源与 SHA256。"""

import argparse
import hashlib
import json
from pathlib import Path
import re


def get_ids(folder, backend):
    """列出普通图像目录的文件名，或检查 LMDB 的元数据与真实键。"""
    if backend == "disk":
        return {path.name for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}}

    import lmdb

    metadata = (folder / "meta_info.txt").read_text(encoding="utf-8").splitlines()
    keys = [row.split(".")[0] for row in metadata]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{folder}: LMDB 元数据包含重复键")
    database = lmdb.open(str(folder), readonly=True, lock=False, readahead=False)
    try:
        with database.begin() as txn:
            actual = {key.decode("ascii") for key in txn.cursor().iternext(values=False)}
    finally:
        database.close()
    if actual != set(keys):
        raise ValueError(f"{folder}: LMDB 实际键与元数据不同，"
                         f"缺少 {len(set(keys) - actual)}，额外 {len(actual - set(keys))}")
    return actual


def inspect_pairs(input_dir, target_dir, backend):
    """严格配对 blur/sharp，报告实际数量或缺少的路径。"""
    entry = dict(input=str(input_dir), target=str(target_dir), backend=backend)
    missing = [str(path) for path in (input_dir, target_dir) if not path.is_dir()]
    if missing:
        return dict(entry, status="BLOCKED", missing=missing, count=None, pairs=[])
    input_ids = get_ids(input_dir, backend)
    target_ids = get_ids(target_dir, backend)
    if not input_ids or input_ids != target_ids:
        raise ValueError(f"{input_dir} / {target_dir}: 空数据集或配对有误，"
                         f"缺清晰 {len(input_ids - target_ids)}，缺模糊 {len(target_ids - input_ids)}")
    return dict(entry, status="PASS", count=len(input_ids), pairs=sorted(input_ids))


def original_id(name):
    """去掉图像扩展名和官方 512 裁剪脚本附加的子图编号。"""
    name = re.sub(r"(?i)\.(png|jpg|jpeg)$", "", name)
    return re.sub(r"_s\d{3}$", "", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--subset", type=Path)
    parser.add_argument("--prepared-subset", type=Path, help="独立的训练/测试 LMDB 子集")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-source")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    train = root / "train"
    test = root / "test"
    source = "https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/docs/GoPro.md"
    splits = {
        "train_raw": inspect_pairs(train / "input", train / "target", "disk"),
        "train_512_lmdb": inspect_pairs(train / "blur_crops.lmdb", train / "sharp_crops.lmdb", "lmdb"),
        "test_full_lmdb": inspect_pairs(test / "input.lmdb", test / "target.lmdb", "lmdb"),
    }
    preparation_path = root / "preparation.json"
    if preparation_path.is_file():
        provenance = json.loads(preparation_path.read_text(encoding="utf-8"))
        for info in splits.values():
            info["source"] = provenance
    if splits["test_full_lmdb"]["count"] not in (None, 1111):
        raise ValueError(f"{test}: 完整 GoPro 测试应有 1111 对，"
                         f"实际 {splits['test_full_lmdb']['count']}")
    if args.subset:
        subset = args.subset.resolve()
        splits["test_subset"] = inspect_pairs(subset / "input", subset / "target", "disk")
        provenance = subset / "source.json"
        if provenance.is_file():
            splits["test_subset"]["source"] = json.loads(provenance.read_text(encoding="utf-8"))
    if args.prepared_subset:
        subset = args.prepared_subset.resolve()
        train_subset = subset / "train"
        test_subset = subset / "test"
        splits["train_raw_subset"] = inspect_pairs(train_subset / "input", train_subset / "target", "disk")
        splits["train_512_lmdb_subset"] = inspect_pairs(
            train_subset / "blur_crops.lmdb", train_subset / "sharp_crops.lmdb", "lmdb")
        splits["test_lmdb_subset"] = inspect_pairs(
            test_subset / "input.lmdb", test_subset / "target.lmdb", "lmdb")
        provenance = subset / "preparation.json"
        if provenance.is_file():
            preparation_metadata = json.loads(provenance.read_text(encoding="utf-8"))
            splits["train_512_lmdb_subset"]["source"] = preparation_metadata
            splits["test_lmdb_subset"]["source"] = preparation_metadata
        train_source = train_subset / "source.json"
        if train_source.is_file():
            splits["train_raw_subset"]["source"] = json.loads(train_source.read_text(encoding="utf-8"))
    train_ids = {original_id(pair) for key in splits if key.startswith("train_")
                 for pair in splits[key]["pairs"]}
    test_ids = {original_id(pair) for key in splits if key.startswith("test_")
                for pair in splits[key]["pairs"]}
    if train_ids & test_ids:
        raise ValueError(f"训练和测试 ID 重叠 {sorted(train_ids & test_ids)}")

    weight = dict(status="BLOCKED", path=None)
    if args.checkpoint and args.checkpoint.is_file():
        digest = hashlib.sha256()
        with args.checkpoint.open("rb") as source_file:
            for block in iter(lambda: source_file.read(1024**2), b""):
                digest.update(block)
        weight = dict(status="PASS", path=str(args.checkpoint.resolve()),
                      url=args.checkpoint_source, size=args.checkpoint.stat().st_size,
                      sha256=digest.hexdigest())
    preparation = dict(crop_size=512, stride=256, source_script="pytorch/scripts/data_preparation/gopro.py")
    evidence = dict(official_dataset_guide=source, dataset_root=str(root), splits=splits,
                    checkpoint=weight, training_preprocess=preparation,
                    overlap_check="PASS" if train_ids and test_ids else "BLOCKED")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2, ensure_ascii=False)
        output.write("\n")
    print({key: (value["status"], value["count"]) for key, value in splits.items()})


if __name__ == "__main__":
    main()
