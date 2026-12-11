"""从实测 CSV、配置和恢复图像生成迁移报告图表。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from artifact_io import read_json, sha256, write_json
from compare_alignment import read_csv
from report_sources import FIGURE_SOURCES
from plot_benchmark import benchmark_figure, storage_figure
from plot_gopro_training import TRAINING_FIGURES, training_figure, training_sources

STYLES = (("pytorch", "PyTorch", "#2166AC", "-"), ("jittor", "Jittor", "#C34A13", "--"))


def step_curves(axis, rows, metric):
    """在共有更新步上画出两个框架的原始曲线。"""
    steps = [int(row["step"]) for row in rows]
    if not steps or steps != sorted(set(steps)):
        raise ValueError("曲线步数为空、重复或无序")
    for key, label, color, linestyle in STYLES:
        values = np.array([float(row[f"{key}_{metric}"]) for row in rows])
        if not np.isfinite(values).all():
            raise ValueError(f"{key}/{metric}: 非有限数值")
        axis.plot(steps, values, color=color, linestyle=linestyle, label=label,
                  marker="o" if len(steps) <= 3 else None, linewidth=1.15)
    axis.legend(ncols=2)
    axis.set_xlabel("Optimizer update")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axis.grid(alpha=0.22)


def alignment_curves(source, difference):
    """画出固定裁剪和真实序列的短程 Loss 或绝对差。"""
    rows = read_csv(source)
    figure, axes = plt.subplots(2, 1, figsize=(8.1, 6.4), layout="constrained")
    cases = (("fixed", "Fixed GoPro patch", 100), ("gopro", "GoPro sample plan", 1000))
    for axis, (case, title, count) in zip(axes, cases, strict=True):
        group = [row for row in rows if row["case_id"] == case]
        if [int(row["step"]) for row in group] != list(range(1, count + 1)):
            raise ValueError(f"{case}: 更新步不完整")
        axis.set_title(f"{title} · {count:,} updates", loc="left")
        if difference:
            axis.plot(range(1, count + 1), [float(row["abs_error"]) for row in group],
                      color="#6A3991", linewidth=0.9)
            axis.set_yscale("symlog", linthresh=1e-6)
            axis.set_ylabel("Absolute PSNR loss difference")
            axis.set_xlabel("Optimizer update")
            axis.grid(alpha=0.22)
        else:
            step_curves(axis, group, "loss")
            axis.set_ylabel("PSNR loss")
    return figure


def training_curve(filename, sources):
    """画独立训练的原始 Loss、验证曲线和学习率。"""
    rows = [row for row in read_csv(sources[0]) if row["case"] == "gopro"]
    figure, axis = plt.subplots(figsize=(8.1, 3.6), layout="constrained")
    metric, title, unit = {
        "train_loss.png": ("loss", "GoPro training · 256×256, batch 1", "PSNR loss"),
        "val_psnr.png": ("psnr_db", "Validation PSNR · fixed subset of 20 GoPro images", "PSNR (dB)"),
        "val_ssim.png": ("ssim", "Validation SSIM · fixed subset of 20 GoPro images", "SSIM"),
        "learning_rate.png": ("lr", "Cosine learning rate · 1,000-update GoPro training", "Learning rate"),
    }[filename]
    if filename == "learning_rate.png":
        aligned = [row for row in read_csv(sources[1]) if row["case_id"] == "gopro"]
        steps = [int(row["step"]) for row in rows]
        if steps != [int(row["step"]) for row in aligned]:
            raise ValueError("训练与对齐实验 LR 步序不一致")
        for key, *_ in STYLES:
            name = f"{key}_lr"
            np.testing.assert_allclose([float(row[name]) for row in rows],
                                       [float(row[name]) for row in aligned], atol=1e-9, rtol=0)
    step_curves(axis, rows, metric)
    axis.set_title(title, loc="left")
    axis.set_ylabel(unit)
    return figure


def layer_errors(source, summary):
    """按网络顺序显示 8 个固定样例各层最大绝对误差的包络。"""
    rows = read_csv(source)
    runs = read_json(summary)
    names = list(dict.fromkeys(row["tensor_name"] for row in rows if row["stage"] == "layer"))
    error = [max(float(row["max_abs"]) for row in rows if row["tensor_name"] == name and row["stage"] == "layer")
             for name in names]
    tested = {json.loads(row["threshold"])["atol"] for row in rows if row["stage"] == "layer"}
    tolerance, = tested
    if runs["status"] != "PASS":
        raise ValueError(f"{summary}: 完整逐层结果需要已验收的固定顺序前向")
    figure, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
    axis.plot(names, error, color="#6A3991", marker="o", markersize=3, linewidth=0.9)
    axis.axhline(tolerance, color="#5C6670", linestyle="--", label=f"Layer allclose atol = {tolerance:g}")
    axis.set_ylim(-tolerance * 0.06, max(tolerance, max(error)) * 1.17)
    axis.tick_params(axis="x", labelrotation=60, labelsize=7)
    axis.set_title("Ordered FP32 forward · maximum across eight inputs", loc="left")
    axis.set_ylabel("Maximum absolute error")
    axis.legend()
    axis.grid(axis="y", alpha=0.22)
    return figure


def gradient_errors(source):
    """按裁剪前后和近零规则显示完整 width32 的逐参数梯度误差。"""
    rows = [row for row in read_csv(source)
            if row["case_id"] == "width32" and row["stage"] in ("grad_before", "grad_after")]
    names = list(dict.fromkeys(row["tensor_name"] for row in rows))
    index = {name: position for position, name in enumerate(names, 1)}
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.3), layout="constrained", sharex=True)
    for column, stage in enumerate(("grad_before", "grad_after")):
        for row_index, (metric, threshold, unit) in enumerate((
                ("relative_l2", 1e-3, "Relative L2 · non-near-zero"),
                ("max_abs", 1e-6, "Max absolute error · near-zero"))):
            axis = axes[row_index, column]
            for step, color, marker in (("1", "#426875", "o"), ("10", "#813D78", "^")):
                group = [row for row in rows if row["step"] == step and row["stage"] == stage
                         and (float(row["reference_max_abs"]) <= 1e-6) == (row_index == 1)]
                axis.scatter([index[row["tensor_name"]] for row in group], [float(row[metric]) for row in group],
                             s=7, color=color, marker=marker, alpha=0.65, label=f"Update {step}")
            axis.axhline(threshold, color="#5C6670", linestyle="--", label=f"Threshold {threshold:g}")
            axis.set_yscale("symlog", linthresh=threshold / 1e4)
            axis.set_ylabel(unit)
            axis.grid(axis="y", alpha=0.22)
            if row_index == 0:
                axis.set_title("Before clipping" if column == 0 else "After clipping")
            else:
                axis.set_xlabel("Parameter index in reference order")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    figure.suptitle("Width32 gradient alignment")
    return figure


def restoration(sources, output, *, updates=1000):
    """显示同一整图的两份恢复结果和逐像素框架差异。"""
    images = [plt.imread(path)[..., :3] for path in sources]
    if len({image.shape for image in images}) != 1 or images[0].shape != (720, 1280, 3):
        raise ValueError("恢复样例的整图尺寸不一致")
    # PNG 以 8-bit 编码。使用整数像素差，色标与可保存的数组采用相同单位。
    integer = [np.rint(image * 255).astype(np.int16) for image in images]
    diff = np.abs(integer[2] - integer[3]).max(axis=2).astype(np.uint8)
    vmax = max(int(diff.max()), 1)
    figure, axes = plt.subplots(2, 3, figsize=(11, 5), layout="constrained")
    for axis, image, label in zip(list(axes.flat)[:4], images, ("Blur", "Ground truth", "PyTorch", "Jittor"), strict=True):
        axis.imshow(image)
        axis.set_title(label)
        axis.set_axis_off()
    error = axes.flat[4].imshow(diff, cmap="magma", vmin=0, vmax=vmax)
    axes.flat[4].set_title("Max absolute RGB difference")
    axes.flat[4].set_axis_off()
    axes.flat[5].set_axis_off()
    figure.colorbar(error, ax=axes.flat[4], fraction=0.046, label="8-bit pixel levels")
    figure.suptitle(f"GoPro · GOPR0384_11_00-000001 · {updates:,} training updates")
    with (output / "restoration_error.npy").open("xb") as stream:
        np.save(stream, diff, allow_pickle=False)
    return figure


def plot_figure(filename, sources, output):
    """从清单给出的来源分派到对应绘图函数。"""
    if filename in ("loss_alignment.png", "loss_difference.png"):
        return alignment_curves(sources[0], filename == "loss_difference.png")
    if filename in ("train_loss.png", "val_psnr.png", "val_ssim.png", "learning_rate.png"):
        return training_curve(filename, sources)
    if filename == "layer_error.png":
        return layer_errors(*sources)
    if filename == "gradient_error.png":
        return gradient_errors(*sources)
    if filename == "restoration_comparison.png":
        return restoration(sources, output)
    if filename == "model_storage.png":
        return storage_figure(read_csv(sources[0]))
    return benchmark_figure(filename, read_csv(sources[0]), read_json(sources[1]))


def render(artifacts, output, *, alignment_only=False, training_results=None):
    """生成 PNG 与来源哈希清单，缺少来源时明确记录。"""
    if not alignment_only:
        output.mkdir(parents=True, exist_ok=False)
    sources_by_figure = FIGURE_SOURCES
    if training_results is not None:
        sources_by_figure = {**FIGURE_SOURCES, **training_sources(training_results)}
    if alignment_only:
        sources_by_figure = {name: [Path("loss_alignment.csv")] for name in
                             ("loss_alignment.png", "loss_difference.png")}
    manifest, missing = {}, []
    for name, relative_paths in sources_by_figure.items():
        paths = [artifacts / path for path in relative_paths]
        absent = [str(path) for path in paths if not path.is_file() or not path.stat().st_size]
        if absent:
            missing.append(dict(figure=name, sources=absent))
            continue
        if training_results is not None and name in TRAINING_FIGURES:
            figure = training_figure(name, paths, output, STYLES, restoration)
        else:
            figure = plot_figure(name, paths, output)
        try:
            target = output / name
            with target.open("xb") as stream:
                figure.savefig(stream, format="png", dpi=300, facecolor="white")
        finally:
            plt.close(figure)
        manifest[name] = dict(sha256=sha256(target), sources={str(path): sha256(artifacts / path)
                                                            for path in relative_paths})
        print(f"[FIGURE] {target}", flush=True)
    if not alignment_only:
        write_json(output / "figure_manifest.json", dict(matplotlib=matplotlib.__version__, dpi=300,
                   figures=manifest, missing=missing))
    for entry in missing:
        print(f"[MISSING] {entry['figure']}: {entry['sources']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"),
                        help="实验产物根目录或仅含 loss_alignment.csv 的目录")
    parser.add_argument("--output", type=Path, help="新图表目录，默认 artifacts/figures")
    parser.add_argument("--training-results", type=Path,
                        help="相对于 artifacts 的新 GoPro 训练汇总目录")
    args = parser.parse_args()
    legacy = (args.artifacts / "loss_alignment.csv").is_file()
    if args.training_results is not None and (legacy or args.training_results.is_absolute()):
        parser.error("--training-results 须为相对于完整 artifacts 根目录的路径")
    output = args.output or (args.artifacts if legacy else args.artifacts / "figures")
    if legacy and args.output:
        output.mkdir(parents=True, exist_ok=False)
    render(args.artifacts, output, alignment_only=legacy, training_results=args.training_results)


if __name__ == "__main__":
    main()
