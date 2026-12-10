"""复算迁移验收结果，核对日志、配置、训练步、图表及来源完整性。"""

import argparse
import ast
import csv
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from artifact_io import read_json, sha256, write_json
from report_sources import ALIGNMENT, BENCHMARK, BENCHMARK_RUN, FIGURE_SOURCES, FORWARD, TRAINING

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FIELDS = "run_id framework step epoch samples_seen loss lr grad_norm_before grad_norm_after data_time_s step_time_s elapsed_s gpu_memory_mib"
VAL_FIELDS = "run_id framework step split subset_id images psnr_db ssim eval_time_s status"
IMAGE_FIELDS = "run_id framework image_id height width inference_mode psnr_db ssim status"
TENSOR_FIELDS = "test_id stage case_id step tensor_name shape dtype mae max_abs relative_l2 cosine threshold status notes"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(path):
    require(path.is_file() and path.stat().st_size > 0, f"缺失或空文件 {path}")
    return path


def table(path, required, numeric=(), *, allow_psnr_inf=False):
    """验证 CSV 表头、行长度和数值字段。"""
    with nonempty(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        require(len(fields) == len(set(fields)) and set(required.split()) <= set(fields),
                f"{path}: CSV 表头重复或缺少字段")
        rows = list(reader)
    require(bool(rows), f"{path}: CSV 无记录")
    for line, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), f"{path}:{line}: CSV 行列数不匹配")
        for key in numeric:
            value = float(row[key])
            allowed = allow_psnr_inf and key == "psnr_db" and value == math.inf
            require(math.isfinite(value) or allowed, f"{path}:{line}: {key} 非有限")
    return rows


def command(script, *args):
    """在当前解释器复用公共验收入口。"""
    subprocess.run([sys.executable, str(ROOT / "tools" / script), *map(str, args)], cwd=ROOT, check=True)


def compare_files(expected, actual, filenames):
    for name in filenames:
        require(sha256(nonempty(expected / name)) == sha256(nonempty(actual / name)),
                f"{expected / name}: 归档文件与重新计算的结果不同")


def check_environment(artifacts):
    report = read_json(nonempty(artifacts / "environment/environment.json"))
    require(report["status"] == "PASS" and "RTX 5060" in report["gpu"]["name"], "环境验收记录不符")
    for name in ("pytorch_gpu_check.log", "jittor_gpu_check_verified.log"):
        nonempty(artifacts / "environment" / name)
    for directory in (ROOT / "pytorch/basicsr", ROOT / "jittor/nafnet_jt"):
        require(directory.is_dir(), f"缺少源码 {directory}")
    for path in (ROOT / "jittor/nafnet_jt").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            imports = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
            require(all(name.split(".")[0] != "torch" for name in imports), f"{path}: 存在 torch 运行依赖")
    return dict(gpu=report["gpu"]["name"], status="PASS")


def check_weights_and_forward(artifacts, scratch):
    converted = artifacts / "alignment/phase3"
    baseline = artifacts / "baseline"
    for name in ("initial_weights", "pretrained_weights"):
        record = read_json(nonempty(converted / f"{name}.manifest.json"))
        source = nonempty(baseline / f"{name}.npz")
        require(record["status"] == "PASS" and len(record["tensors"]) == 664, f"{name}: 转换张量数错误")
        require(sha256(source) == record["npz_sha256"] and
                sha256(nonempty(converted / f"{name}.pkl")) == record["pkl_sha256"], f"{name}: 权重哈希不一致")
        with np.load(source, allow_pickle=False) as archive:
            require(set(archive.files) == set(record["tensors"]), f"{name}: 权重键与转换清单不一致")
            count = 0
            for key, metadata in record["tensors"].items():
                array = archive[key]
                require(list(array.shape) == metadata["shape"] and str(array.dtype) == metadata["dtype"] == "float32"
                        and np.isfinite(array).all(), f"{name}/{key}: shape、dtype 或数值无效")
                count += array.size
            require(count == 17111907, f"{name}: 参数数目错误")
    nonempty(converted / "weight_alignment.log")
    criterion = ("mae", "max_abs", "relative_l2")
    op_rows = table(artifacts / "alignment/phase2/operator_alignment.csv", TENSOR_FIELDS, criterion)
    forward_rows = table(artifacts / FORWARD / "layer_alignment.csv", TENSOR_FIELDS, criterion)
    require(len(op_rows) == 108 and all(row["status"] == "PASS" for row in op_rows), "算子记录未全部通过")
    forward = read_json(nonempty(artifacts / FORWARD / "forward_summary.json"))
    require(sha256(ROOT / "configs/gopro_forward_alignment.yml") == forward["config_sha256"],
            "固定顺序前向配置哈希不一致")
    require(forward["status"] == "PASS" and len(forward_rows) == 248 and len(forward["cases"]) == 8
            and all(row["status"] == "PASS" and float(row["max_abs"]) == 0 for row in forward_rows),
            "固定顺序前向记录不完整或出现误差")
    for case in forward["cases"].values():
        for value_key, digest_key in (("fixture", "fixture_sha256"), ("weights", "pkl_sha256")):
            recorded = Path(case[value_key])
            current = artifacts.joinpath(*recorded.parts[recorded.parts.index("artifacts") + 1:])
            require(sha256(nonempty(current)) == case[digest_key], f"固定顺序前向来源哈希错误 {current}")

    accepted = converted / "final/gopro_alignment"
    saved = read_json(nonempty(accepted / "image_metrics_summary.json"))
    command("compare_gopro.py", "--manifest", baseline / "dataset_manifest.json",
            "--config", ROOT / "configs/alignment.yml", "--pytorch", baseline / "gopro_full/pytorch_image_metrics.csv",
            "--jittor-official-scoring", converted / "official_scoring/pytorch_image_metrics.csv",
            "--jittor-shared-scoring", converted / "gopro_full_bmm/jittor_image_metrics.csv",
            "--output", scratch / "pretrained")
    compare_files(accepted, scratch / "pretrained", ("image_metrics_alignment.csv",))
    fresh = read_json(scratch / "pretrained/image_metrics_summary.json")
    require(fresh["status"] == saved["status"] == "PASS" and fresh["images"] == saved["images"] == 1111
            and fresh["metrics"] == saved["metrics"], "预训练整图评估均值或逐图统计不一致")
    for key, source in saved["sources"].items():
        if key != "config":
            require(source["sha256"] == fresh["sources"][key]["sha256"], f"整图评估 {key} 来源哈希不一致")
    return dict(weights=2, operator_rows=len(op_rows), forward_rows=len(forward_rows), pretrained_images=1111)


def check_training(artifacts, scratch):
    runs = artifacts / "runs"
    aligned, training = artifacts / ALIGNMENT.parent, artifacts / TRAINING.parent
    result = read_json(nonempty(aligned / "final/summary.json"))
    require(result["status"] == "PASS" and result["scheduler_pass"]
            and all(item["status"] == "PASS" for item in result["resume"].values()), "短程训练对齐或续训未通过")
    command("compare_alignment.py", "--reference", aligned, "--runs", runs,
            "--initial-manifest", artifacts / "alignment/phase3/initial_weights.manifest.json",
            "--jittor-resume-report", aligned / "jittor_resume_stable.json",
            "--jittor-resume-snapshots", runs / "phase5_jittor_stable_fixed",
            "--output", scratch / "alignment")
    compare_files(aligned / "final", scratch / "alignment",
                  ("summary.json", "gradient_alignment.csv", "optimizer_alignment.csv",
                   "forward_loss_alignment.csv", "loss_alignment.csv", "scheduler_alignment.csv"))
    command("check_single_gpu_training.py", "--evidence", training, "--runs", runs,
            "--manifest", artifacts / "baseline/dataset_manifest.json",
            "--initial", artifacts / "alignment/phase3/initial_weights.manifest.json",
            "--include-full-evaluation", "--output", scratch / "training")
    compare_files(training / "final", scratch / "training",
                  ("train_comparison.csv", "validation_comparison.csv", "image_metrics_comparison.csv"))
    fresh = read_json(scratch / "training/summary.json")
    saved = read_json(training / "final/summary.json")
    require(fresh["required_training_status"] == saved["required_training_status"] == "PASS"
            and fresh["full_evaluation"] == saved["full_evaluation"], "正式全量训练评估统计不一致")

    total = 0
    for framework, prefix in (("pytorch", "torch"), ("jittor", "jittor")):
        for case, updates, midpoint in (("smoke", 20, 10), ("gopro", 1000, 500)):
            steps = []
            for suffix in ("", "_resume"):
                folder = runs / f"phase6_{prefix}_{case}{suffix}"
                for name in ("config_resolved.yml", "metadata.json", "command.txt", "train.log",
                             "resource_samples.csv"):
                    nonempty(folder / name)
                rows = table(folder / "train_metrics.csv", TRAIN_FIELDS,
                             ("step", "epoch", "samples_seen", "loss", "lr", "grad_norm_before",
                              "grad_norm_after", "data_time_s", "step_time_s", "elapsed_s"))
                require(all(row["run_id"] == folder.name and row["framework"] == framework for row in rows),
                        f"{folder}: 训练 CSV 来源不符")
                expected = range(midpoint + 1, updates + 1) if suffix else range(1, midpoint + 1)
                require([int(row["step"]) for row in rows] == list(expected), f"{folder}: 分段步数不符")
                steps.extend(int(row["step"]) for row in rows)
                table(folder / "val_metrics.csv", VAL_FIELDS, ("step", "images", "psnr_db", "ssim", "eval_time_s"),
                      allow_psnr_inf=True)
                if case == "gopro" and suffix:
                    images = table(folder / "image_metrics.csv", IMAGE_FIELDS, ("psnr_db", "ssim"),
                                   allow_psnr_inf=True)
                    compare = table(training / "final/image_metrics_comparison.csv", "image_id")
                    scores = {row["image_id"]: (float(row[f"{framework}_psnr"]), float(row[f"{framework}_ssim"]))
                              for row in compare}
                    require(len(images) == len({row["image_id"] for row in images}) == len(scores) == 1111
                            and all(row["run_id"] == folder.name and row["framework"] == framework
                                    and row["status"] == "SUCCESS" and row["inference_mode"] == "whole_image"
                                    and scores.get(row["image_id"]) == (float(row["psnr_db"]), float(row["ssim"]))
                                    for row in images), f"{folder}: 逐图运行记录不一致")
            require(steps == list(range(1, updates + 1)), f"{case}/{framework}: 更新步数不连续")
            total += updates
    return dict(formal_updates=total, full_images_per_framework=1111,
                reduced_training=fresh["reduced_training"]["status"])


def check_benchmark(artifacts, scratch):
    benchmark = artifacts / BENCHMARK_RUN
    for name in ("benchmark_pytorch.log", "benchmark_jittor.log", "run_status.csv", "environment.json"):
        nonempty(benchmark / name)
    runs = artifacts / "runs"
    training_runs = [runs / f"phase6_{framework}_gopro{suffix}" for framework in ("torch", "jittor")
                     for suffix in ("", "_resume")]
    command("summarize_benchmark.py", "--input", benchmark, "--output", scratch / "benchmark",
            "--training-runs", *training_runs)
    compare_files(artifacts / BENCHMARK, scratch / "benchmark", ("model_storage.csv", "summary.json"))
    # Python 版本的 statistics.stdev 可产生末位舍入差，原始记录已由汇总脚本逐项复读。
    for metric_file in ("benchmark_summary.csv", "benchmark_comparison.csv"):
        archived = table(artifacts / BENCHMARK / metric_file, "mode status" if metric_file == "benchmark_summary.csv" else "mode")
        fresh = table(scratch / "benchmark" / metric_file, "mode")
        for before, after in zip(archived, fresh, strict=True):
            require(before.keys() == after.keys(), f"{metric_file}: 汇总列不一致")
            for key, expected in before.items():
                actual = after[key]
                if key.endswith(("_std_ms", "std_ms", "_sd")) and expected and actual:
                    require(math.isclose(float(expected), float(actual), rel_tol=1e-12),
                            f"{metric_file}: {key} 无法复算")
                else:
                    require(expected == actual, f"{metric_file}: {key} 无法复算")
    # 行顺序由调用者提供，按运行 ID 比较正式训练时间表。
    name = "training_run_times.csv"
    key = "run_dir"
    archived = table(artifacts / BENCHMARK / name, key)
    fresh = table(scratch / "benchmark" / name, key)
    require(len(archived) == len(fresh) == 4, "正式训练时间表缺少分段")
    for before, after in zip(sorted(archived, key=lambda row: row[key]),
                             sorted(fresh, key=lambda row: row[key]), strict=True):
        before[key] = str((ROOT / before[key]).resolve())
        after[key] = str((ROOT / after[key]).resolve())
        require(before == after, "正式训练时间无法复算")
    report = read_json(scratch / "benchmark/summary.json")
    require(report["priority_cases_pass"] and report["matrix_runs"]["SUCCESS"] == 72
            and report["matrix_runs"]["FAIL"] == 0, "正式 Benchmark 不完整")
    return dict(matrix=report["matrix_runs"], capacity=report["capacity_followup"])


def check_figures(artifacts, figures):
    index = read_json(nonempty(figures / "figure_manifest.json"))
    entries = index["figures"]
    require(set(entries) == set(FIGURE_SOURCES) and not index["missing"],
            f"缺少图表或来源 {index['missing']}")
    for name, paths in FIGURE_SOURCES.items():
        entry = entries[name]
        require(set(entry["sources"]) == set(map(str, paths)), f"{name}: 图表来源清单不一致")
        for source, digest in entry["sources"].items():
            require(sha256(nonempty(artifacts / source)) == digest, f"{name}: 来源哈希错误 {source}")
        path = nonempty(figures / name)
        require(sha256(path) == entry["sha256"], f"{name}: 导出图表哈希错误")
        with Image.open(path) as image:
            require(image.format == "PNG" and min(image.size) >= 400 and
                    all(abs(x - index["dpi"]) < 0.1 for x in image.info.get("dpi", (0, 0))), f"{path}: PNG 或 DPI 无效")
            image.verify()
    restored = []
    for path in FIGURE_SOURCES["restoration_comparison.png"][2:]:
        with Image.open(artifacts / path) as image:
            restored.append(np.asarray(image.convert("RGB"), dtype=np.int16))
    expected = np.abs(restored[0] - restored[1]).max(axis=2)
    actual = np.load(nonempty(figures / "restoration_error.npy"), allow_pickle=False)
    require(actual.shape == (720, 1280) and actual.dtype == np.uint8
            and np.array_equal(actual, expected), "恢复图误差数组与两份 PNG 不一致")
    return dict(count=len(entries), missing=index["missing"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--figures", type=Path, help="图表目录，默认 artifacts/figures")
    parser.add_argument("--output", type=Path, help="保存新 JSON 复核结果")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    figures = args.figures.resolve() if args.figures else artifacts / "figures"
    for name in ("README.md", "TASKS.md", "reports/migration_report.md", "configs/benchmark.yml"):
        nonempty(ROOT / name)
    with TemporaryDirectory(prefix="nafnet-artifact-audit-") as temp:
        scratch = Path(temp)
        report = dict(environment=check_environment(artifacts),
                      inference=check_weights_and_forward(artifacts, scratch),
                      training=check_training(artifacts, scratch),
                      benchmark=check_benchmark(artifacts, scratch),
                      figures=check_figures(artifacts, figures), status="PASS")
    if args.output:
        write_json(args.output, report)
    print("[PASS] 精度及训练汇总、Benchmark 原始数据和图表来源均已复核", flush=True)


if __name__ == "__main__":
    main()
