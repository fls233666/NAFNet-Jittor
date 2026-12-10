"""将 GoPro 作者 ZIP 或已核实的独立子集整理为官方 NAFNet LMDB 布局。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import zipfile

import cv2
import lmdb

from common import TORCH_ROOT, sha256
from basicsr.utils.create_lmdb import prepare_keys
from scripts.data_preparation.gopro import worker as crop_image


def extract_original(archive_path, output):
    """按原始 train/test 和 blur/sharp 选择 PNG，保留序列和帧 ID。"""
    with zipfile.ZipFile(archive_path) as archive:
        pairs = {}
        for member in archive.namelist():
            path = PurePosixPath(member)
            if len(path.parts) < 4 or path.suffix != ".png":
                continue
            split, sequence, role, filename = path.parts[-4:]
            if split not in ("train", "test") or not sequence.startswith("GOPR"):
                continue
            if role not in ("blur", "sharp"):
                continue
            key = (split, f"{sequence}-{filename}")
            pair = pairs.setdefault(key, {})
            if role in pair:
                raise ValueError(f"{archive_path}: ZIP 中的图像 ID 重复 {member}")
            pair[role] = member
        counts = {split: sum(key[0] == split for key in pairs) for split in ("train", "test")}
        if counts != {"train": 2103, "test": 1111} or any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError(f"{archive_path}: GoPro 配对不完整，实际样本数 {counts}")
        for (split, filename), pair in sorted(pairs.items()):
            for role, folder in (("blur", "input"), ("sharp", "target")):
                destination = output / split / folder / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(pair[role]) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
    return counts


def split_keys(root):
    """读取配对目录中的 PNG 文件名，验证 blur/sharp 一对一对应。"""
    inputs, _ = prepare_keys(str(root / "input"))
    targets, _ = prepare_keys(str(root / "target"))
    if not inputs or inputs != targets:
        raise ValueError(f"{root}: 输入和目标须有相同的非空 PNG 配对清单")
    return inputs


def write_png_lmdb(folder, database_path, names, expected_size, compression):
    """写入已有 RGB PNG 字节和 BasicSR meta_info，像素无需再次编码。"""
    files = [folder / name for name in names]
    map_size = 2 * sum(path.stat().st_size + 8192 for path in files)
    database_path.mkdir()
    database = lmdb.open(str(database_path), map_size=map_size)
    try:
        with (database_path / "meta_info.txt").open("x", encoding="utf-8") as metadata:
            for start in range(0, len(files), 512):
                with database.begin(write=True) as transaction:
                    for path in files[start:start + 512]:
                        png = path.read_bytes()
                        if len(png) < 26 or png[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
                            raise ValueError(f"{path}: 缺少 PNG 文件头")
                        width, height, depth, color = struct.unpack(">IIBB", png[16:26])
                        if (height, width) != expected_size or (depth, color) != (8, 2):
                            raise ValueError(f"{path}: 预期 RGB uint8 {expected_size}，"
                                             f"实际 {(height, width)} 位深 {depth} 颜色类型 {color}")
                        if not transaction.put(path.stem.encode("ascii"), png, overwrite=False):
                            raise ValueError(f"{database_path}: 重复键 {path.stem}")
                        metadata.write(f"{path.name} ({height},{width},3) {compression}\n")
    finally:
        database.close()
    print(f"{database_path}: 已写入 {len(files)} 张 {expected_size} PNG", flush=True)


def prepare_train(train, workers):
    """调用官方裁剪逻辑生成 512×512 子图，再写入成对的训练 LMDB。"""
    images = split_keys(train)
    crop_keys = []
    for source, name in (("input", "blur_crops"), ("target", "sharp_crops")):
        crops = train / name
        crops.mkdir()
        options = dict(save_folder=str(crops), crop_size=512, step=256,
                       thresh_size=0, compression_level=3)
        paths = [str(train / source / image) for image in images]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for _ in executor.map(partial(crop_image, opt=options), paths):
                pass
        # GoPro 原图为 720×1280，官方滑窗规则每张应产生 8 个 512 patch。
        filenames, keys = prepare_keys(str(crops))
        expected = [f"{Path(image).stem}_s{index:03d}" for image in images for index in range(1, 9)]
        if keys != sorted(expected):
            raise ValueError(f"{crops}: 预期每张 8 个裁剪，实际共 {len(keys)} 个键")
        write_png_lmdb(crops, train / f"{name}.lmdb", filenames, (512, 512), 3)
        crop_keys.append(keys)
    if crop_keys[0] != crop_keys[1]:
        raise ValueError(f"{train}: 裁剪后的配对键不一致")
    return len(crop_keys[0])


def prepare_test(test):
    """把配对整图写入 LMDB，保持原始像素、RGB 通道含义及尺寸。"""
    images = split_keys(test)
    for folder in ("input", "target"):
        # -1 表示沿用原 PNG，压缩等级未知。BasicSR 只用文件名匹配 LMDB 键。
        write_png_lmdb(test / folder, test / f"{folder}.lmdb", images, (720, 1280), -1)
    with (test / "paired_images.json").open("x", encoding="utf-8") as output:
        json.dump({"count": len(images), "pairs": images}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="GoPro 作者发布的完整 GOPRO_Large.zip")
    source.add_argument("--train-subset", type=Path, help="仅用于验证预处理的 train 图像对")
    parser.add_argument("--test-subset", type=Path, help="仅用于验证预处理的 test 图像对")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--archive-sha256", help="如有发布的 SHA256，在提取前核验")
    args = parser.parse_args()
    if args.workers < 1 or (args.archive and args.test_subset):
        parser.error("workers 须为正数，完整归档不能与测试子集混用")
    if args.archive_sha256 and not args.archive:
        parser.error("--archive-sha256 需要 --archive")
    if args.archive:
        digest = sha256(args.archive)
        if args.archive_sha256 and digest != args.archive_sha256.lower():
            raise ValueError(f"{args.archive}: SHA256 实际为 {digest}，预期 {args.archive_sha256}")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.archive:
        counts = extract_original(args.archive, args.output)
        provenance = dict(archive=str(args.archive.resolve()), archive_sha256=digest,
                          scope="GOPRO_Large", source="https://seungjunnah.github.io/Datasets/gopro.html")
    else:
        counts = {}
        provenance = dict(scope="subset")
        for split, path in (("train", args.train_subset), ("test", args.test_subset)):
            if path:
                metadata = json.loads((path / "source.json").read_text(encoding="utf-8"))
                images = split_keys(path)
                expected_ids = {Path(image).stem for image in images}
                if {pair["image_id"] for pair in metadata["pairs"]} != expected_ids:
                    raise ValueError(f"{path}: source.json 与图像清单不一致")
                for pair in metadata["pairs"]:
                    for role in ("input", "target"):
                        item = pair[role]
                        source_split = PurePosixPath(item["member"]).parts[-4]
                        image = path / role / f"{pair['image_id']}.png"
                        if source_split != split or sha256(image) != item["sha256"]:
                            raise ValueError(f"{image}: 原始 split 或 SHA256 与预期不同")
                counts[split] = len(images)
                provenance[split] = str(path.resolve())
                shutil.copytree(path, args.output / split)
    if "test" in counts:
        train_names = set(split_keys(args.output / "train"))
        test_names = set(split_keys(args.output / "test"))
        if train_names & test_names:
            raise ValueError("训练与测试子集包含重复的图像 ID")
    if "test" in counts:
        prepare_test(args.output / "test")
    counts["train_512_crops"] = prepare_train(args.output / "train", args.workers)
    provenance.update(counts=counts, crop_size=512, crop_stride=256,
                      source_script=str(TORCH_ROOT / "scripts/data_preparation/gopro.py"))
    with (args.output / "preparation.json").open("x", encoding="utf-8") as output:
        json.dump(provenance, output, indent=2)
        output.write("\n")
    print(provenance)


if __name__ == "__main__":
    main()
